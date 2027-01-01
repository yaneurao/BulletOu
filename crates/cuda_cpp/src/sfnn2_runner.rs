//! SFNN2 CUDA runner used by the supported training and reference paths.
//! Training uses Stockfish-style fake quantization; quantized validation uses
//! the separate, exact engine-integer path.
use super::*;
use std::cell::{Cell, RefCell};

unsafe extern "C" {
    pub(super) fn bulletou_sfnn2_float_cache_fits(ctx: *mut ffi::BulletOuCudaCppContext, cache_bytes: usize) -> i32;
    fn bulletou_sfnn2_loss_sum(ctx: *mut ffi::BulletOuCudaCppContext,
        samples: *mut ffi::BulletOuCudaCppF32Buffer, sum: *mut ffi::BulletOuCudaCppF32Buffer,
        mean: *mut ffi::BulletOuCudaCppF32Buffer, batch: usize) -> i32;
    fn bulletou_sfnn2_saturation_counts(ctx: *mut ffi::BulletOuCudaCppContext,
        ft: *mut ffi::BulletOuCudaCppF32Buffer, dense: *mut ffi::BulletOuCudaCppF32Buffer,
        out: *mut ffi::BulletOuCudaCppF32Buffer, positions: usize, width: usize, h2: usize) -> i32;
}

pub struct InitialWeights<'a> {
    pub ft: &'a [f32],
    pub ft_bias: &'a [f32],
    pub l1: &'a [f32],
    pub l1_bias: &'a [f32],
    pub l2: &'a [f32],
    pub l2_bias: &'a [f32],
    pub output: &'a [f32],
    pub output_bias: &'a [f32],
}

pub struct Batch<'a> {
    pub stm: &'a [i32],
    pub nstm: &'a [i32],
    pub buckets: &'a [i32],
    pub targets: &'a [f32],
    pub entry_weights: &'a [f32],
}

// The transfer stream can populate these slots while the compute stream
// still reads the previous batch. The normal buffers remain compute-only.
struct StagedMetadata {
    loss_ready: crate::Event,
    pending: bool,
    buckets: I32Buffer,
    targets: F32Buffer,
    entry: F32Buffer,
}

impl StagedMetadata {
    fn new(ctx: &Context, batch: usize) -> Result<Self> {
        Ok(Self {
            loss_ready: crate::Event::new(ctx)?,
            pending: false,
            buckets: I32Buffer::new(ctx, batch)?,
            targets: F32Buffer::new(ctx, batch)?,
            entry: F32Buffer::new(ctx, batch)?,
        })
    }

    fn upload(&self, transfer: &Context, batch: &Batch<'_>) -> Result<()> {
        let copies = self.buckets.upload(transfer, batch.buckets)
            .and_then(|_| self.targets.upload(transfer, batch.targets))
            .and_then(|_| self.entry.upload(transfer, batch.entry_weights));
        // Release borrowed host slices only after all submitted DMA, even
        // when a later upload failed.
        copies.and(transfer.synchronize())
    }
}

/// Owned, immutable validation inputs. Reuse only with the same feature and
/// bucket bounds. Model outputs are always recomputed with current weights.
pub struct ValidationBatch {
    stm: Vec<i32>, nstm: Vec<i32>, buckets: Vec<i32>,
    targets: Vec<f32>, entry_weights: Vec<f32>,
    bounds: (usize, usize, usize, usize),
    active: Option<usize>,
}

impl ValidationBatch {
    fn batch(&self) -> Batch<'_> {
        Batch { stm: &self.stm, nstm: &self.nstm, buckets: &self.buckets,
            targets: &self.targets, entry_weights: &self.entry_weights }
    }
}

/// Counts at the upper QAT activation limit, over real validation positions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SaturationCounts {
    pub positions: usize,
    pub ft_upper: u64,
    pub l1_upper: u64,
    pub l1_square_upper: u64,
    pub l2_upper: u64,
    pub l2_square_upper: u64,
}

/// Learning-rate multipliers for each SFNN2 parameter group. L2 bias uses
/// `l2 * l2_bias`, matching the ordinary SFNN trainer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LayerLrMultipliers {
    pub ft: f32,
    /// Multiplier for the factorized physical HalfKA rows only.
    pub ft_bucket: f32,
    /// Multiplier for CYF ThreatFull rows only.
    pub threat: f32,
    pub weight_decays: Option<WeightDecayGroups>,
    pub l1: f32,
    pub l2: f32,
    pub l2_bias: f32,
    pub output: f32,
}

impl Default for LayerLrMultipliers {
    fn default() -> Self { Self { ft: 1.0, ft_bucket: 1.0, threat: 1.0, weight_decays: None, l1: 1.0, l2: 1.0, l2_bias: 1.0, output: 1.0 } }
}

/// In-memory reference snapshot. Checkpoint persistence and data-loader state
/// are deliberately not implied by this type.
#[derive(Debug, Clone, PartialEq)]
pub struct Snapshot {
    pub weights: Vec<Vec<f32>>,
    pub optimizer: Vec<RangerParamStateReadback>,
    pub ft_factorizer: Option<sfnn2_ft::Factorizer>,
}

/// 16-32 or 16-64 dense shape. Inputs contain physical FT row indexes; an optional
/// factorizer supplies the corresponding virtual rows.
pub struct Runner {
    batch: usize,
    active: usize,
    rows: usize,
    width: usize,
    stacks: usize,
    h2: usize,
    factorizer: Option<sfnn2_ft::Factorizer>,
    packed_norm: RefCell<Option<F32Buffer>>,
    packed_ft: Option<RefCell<sfnn2_threat::PackedFtRunner>>,
    stm: I32Buffer,
    nstm: I32Buffer,
    buckets: I32Buffer,
    targets: F32Buffer,
    entry: F32Buffer,
    staged_metadata: RefCell<Option<StagedMetadata>>,
    weights: Vec<F32Buffer>,
    prepared_pair_qat: Cell<Option<bool>>,
    pair_effective_l1: Option<(F32Buffer, F32Buffer)>,
    optimizer: Vec<RefCell<RangerParamState>>,
    ft_half_moments: RefCell<Option<FtHalfMoments>>,
    train_ft_qat: Cell<bool>,
    ft_half_gradients: Cell<bool>,
    transpose_ft: bool,
    ft_half_counts: Cell<[u64; 2]>,
    gradients: Vec<F32Buffer>,
    ft_out: F32Buffer,
    ft_cache: F32Buffer,
    float_ft_cache: RefCell<Option<F32Buffer>>,
    float_ft_cache_unavailable: Cell<bool>,
    quant_ft: F32Buffer,
    dense_out: F32Buffer,
    dense_cache: F32Buffer,
    quant_l1: F32Buffer,
    ft_upstream: F32Buffer,
    loss: ScalarLossWorkspace,
}

impl Runner {
    pub fn width(&self) -> usize { self.width }
    pub fn h2(&self) -> usize { self.h2 }
    /// Adds the axis tensors after shared L1.
    pub fn with_pair_l1(mut self, ctx: &Context, weights: &[f32], bias: &[f32]) -> Result<Self> {
        let axes = bias.len()/16;
        if sfnn2_dense::pair_axes(self.stacks) != Some(axes) &&
            !(self.h2 == 64 && sfnn2_dense::is_hand_king(self.stacks,axes)) {
            return Err(CudaCppError::message("unsupported SFNNv20 pair layout"));
        }
        if self.weights.len() != 10 || weights.len() != axes * 16 * self.width || bias.len() != axes * 16
            || weights.iter().chain(bias).any(|v| !v.is_finite()) {
            return Err(CudaCppError::message("invalid SFNNv20 pair L1 tensors"));
        }
        for values in [weights, bias] {
            self.weights.push(F32Buffer::from_host(ctx, values)?);
            self.optimizer.push(RefCell::new(RangerParamState::from_host_weights(ctx, values)?));
            self.gradients.push(F32Buffer::new(ctx, values.len())?);
        }
        self.pair_effective_l1 = Some((F32Buffer::new(ctx, self.stacks * 16 * self.width)?,
            F32Buffer::new(ctx, self.stacks * 16)?));
        Ok(self)
    }

    fn prepare_pair_l1(&self, ctx: &Context, qat: bool, training: bool) -> Result<()> {
        if let Some((w, b)) = &self.pair_effective_l1 {
            // Validation can overwrite both buffers. Consume the cache once,
            // before backward reuses the effective weights as scratch.
            let ready = self.prepared_pair_qat.take();
            if training && ready == Some(qat) {
                // Bias is folded separately below.
            } else if qat {
                sfnn2_dense::fold_bounded_pair(ctx, &self.weights[2], &self.weights[8], &self.weights[10],
                    w, 16*self.width, self.stacks, Some(&self.quant_l1))?;
            } else {
                sfnn2_dense::pair_l1(ctx, &self.weights[2], &self.weights[8], &self.weights[10], Some(w), 16*self.width, self.stacks, 0)?;
            }
            sfnn2_dense::pair_l1(ctx, &self.weights[3], &self.weights[9], &self.weights[11], Some(b), 16, self.stacks, 0)?;
        }
        Ok(())
    }
    /// Adds bucket-independent L1 weight and bias with independent optimizer state.
    pub fn with_shared_l1(mut self, ctx: &Context, weights: &[f32], bias: &[f32]) -> Result<Self> {
        if self.weights.len() != 8
            || weights.len() != 16 * self.width
            || bias.len() != 16
            || weights.iter().chain(bias).any(|v| !v.is_finite())
        {
            return Err(CudaCppError::message("invalid SFNNv20 shared L1 initial values"));
        }
        for values in [weights, bias] {
            self.weights.push(F32Buffer::from_host(ctx, values)?);
            self.optimizer.push(RefCell::new(RangerParamState::from_host_weights(ctx, values)?));
            self.gradients.push(F32Buffer::new(ctx, values.len())?);
        }
        Ok(self)
    }

    pub fn new(
        ctx: &Context,
        batch: usize,
        active: usize,
        rows: usize,
        width: usize,
        stacks: usize,
        init: InitialWeights<'_>,
    ) -> Result<Self> {
        Self::new_with_factorizer(ctx, batch, active, rows, width, stacks, init, None)
    }

    pub fn new_with_factorizer(
        ctx: &Context,
        batch: usize,
        active: usize,
        rows: usize,
        width: usize,
        stacks: usize,
        init: InitialWeights<'_>,
        factorizer: Option<sfnn2_ft::Factorizer>,
    ) -> Result<Self> {
        if batch == 0
            || active == 0
            || rows == 0
            || width == 0
            || width % 2 != 0
            || stacks == 0
            || batch > 16_777_216
            || active > 4096
            || rows > 1_000_000
            || width > 4096
            || stacks > 4096
        {
            return Err(CudaCppError::message("unsupported SFNNv20 reference runner shape"));
        }
        if factorizer.is_some_and(|f| {
            f.base == 0
                || f.virtual_rows == 0
                || f.base.checked_add(f.virtual_rows) != Some(rows)
                || !f.alpha.is_finite()
                || f.alpha < 0.0
        }) {
            return Err(CudaCppError::message("invalid SFNNv20 FT factorizer"));
        }
        let h2 = init.l2_bias.len() / stacks;
        if !matches!(h2, 32 | 64) { return Err(CudaCppError::message("unsupported SFNNv20 L2 width")); }
        let sizes =
            [rows * width, width, stacks * 16 * width, stacks * 16, stacks * 32 * h2, stacks * h2, stacks * (32+2*h2), stacks];
        let initial =
            [init.ft, init.ft_bias, init.l1, init.l1_bias, init.l2, init.l2_bias, init.output, init.output_bias];
        for (index, (&size, values)) in sizes.iter().zip(initial.iter()).enumerate() {
            if values.len() != size || values.iter().any(|x| !x.is_finite()) {
                return Err(CudaCppError::message(format!("invalid SFNNv20 initial weight group {index}")));
            }
        }
        let weights = initial.iter().map(|v| F32Buffer::from_host(ctx, v)).collect::<Result<Vec<_>>>()?;
        let optimizer =
            initial.iter().map(|v| RangerParamState::from_host_weights(ctx, v).map(RefCell::new)).collect::<Result<Vec<_>>>()?;
        let gradients = sizes.iter().map(|&n| F32Buffer::new(ctx, n)).collect::<Result<Vec<_>>>()?;
        Ok(Self {
            batch,
            active,
            rows,
            width,
            stacks,
            h2,
            factorizer,
            packed_norm: RefCell::new(None),
            packed_ft: None,
            stm: I32Buffer::new(ctx, batch * active)?,
            nstm: I32Buffer::new(ctx, batch * active)?,
            buckets: I32Buffer::new(ctx, batch)?,
            targets: F32Buffer::new(ctx, batch)?,
            entry: F32Buffer::new(ctx, batch)?,
            staged_metadata: RefCell::new(None),
            weights,
            prepared_pair_qat: Cell::new(None),
            pair_effective_l1: None,
            optimizer,
            ft_half_moments: RefCell::new(None),
            train_ft_qat: Cell::new(true),
            ft_half_gradients: Cell::new(false),
            transpose_ft: batch == 65_536 && matches!(width, 1024 | 1536 | 2048 | 2304),
            ft_half_counts: Cell::new([0; 2]),
            gradients,
            ft_out: F32Buffer::new(ctx, batch * width)?,
            ft_cache: F32Buffer::new(ctx, (batch * width + 1) / 2)?,
            float_ft_cache: RefCell::new(None),
            float_ft_cache_unavailable: Cell::new(false),
            quant_ft: F32Buffer::new(ctx, (factorizer.map_or(rows, |f| f.base) * width + 3) / 4)?,
            dense_out: F32Buffer::new(ctx, batch)?,
            dense_cache: F32Buffer::new(ctx, batch * (49+3*h2))?,
            quant_l1: F32Buffer::new(ctx, (stacks * 16 * width + 3) / 4)?,
            ft_upstream: F32Buffer::new(ctx, batch * width)?,
            loss: ScalarLossWorkspace::new(ctx, ScalarLossWorkspaceLayout::new(batch))?,
        })
    }

    /// Experimental dense runner with compact Threat FT storage. Production
    /// checkpointing and saturation reporting are not wired up yet.
    pub fn new_with_packed_threat(
        ctx: &Context, shape: sfnn2_threat::PackedFtShape, stacks: usize,
        packed_weights: &[f32], packed_bias: &[f32], dense: InitialWeights<'_>,
    ) -> Result<Self> {
        let rows = shape.piece_rows.checked_add(216720).and_then(|n| n.checked_add(shape.ek_rows))
            .ok_or_else(|| CudaCppError::message("packed Threat FT rows overflow"))?;
        let placeholder = vec![0.0; shape.width];
        let init = InitialWeights { ft: &placeholder, ft_bias: &placeholder, l1: dense.l1,
            l1_bias: dense.l1_bias, l2: dense.l2, l2_bias: dense.l2_bias,
            output: dense.output, output_bias: dense.output_bias };
        let mut runner = Self::new(ctx, shape.batch, shape.active, 1, shape.width, stacks, init)?;
        runner.rows = rows;
        // Packed FT produces sample-major output, which can use the same tiled
        // dense path after a separate transpose.
        runner.transpose_ft = shape.batch == 65_536 && matches!(shape.width, 1024 | 1536 | 2048 | 2304);
        // PackedFtRunner owns the sparse input buffers; do not retain the
        // duplicate buffers allocated by the ordinary constructor.
        runner.stm = I32Buffer::new(ctx, 0)?;
        runner.nstm = I32Buffer::new(ctx, 0)?;
        let packed = sfnn2_threat::PackedFtRunner::new(ctx, shape, packed_weights, packed_bias)?;
        runner.packed_ft = Some(RefCell::new(packed));
        Ok(runner)
    }

    pub fn has_packed_ft(&self) -> bool { self.packed_ft.is_some() }

    /// Gate FT rounding for training only. Validation always uses its requested mode.
    pub fn set_training_ft_qat(&self, enabled: bool) {
        self.train_ft_qat.set(enabled);
    }

    pub fn configure_threat_factors(&self, ctx: &Context, partners: Option<&[[i32; 3]]>, pair: f32, square: f32) -> Result<()> {
        self.packed_ft.as_ref().ok_or_else(|| CudaCppError::message("packed Threat FT required"))?
            .borrow_mut().configure_threat_factors(ctx, partners, pair, square)
    }

    pub fn set_ft_i8_clamp(&self, enabled: bool) -> Result<()> {
        if let Some(packed) = &self.packed_ft {
            packed.borrow_mut().set_i8_clamp(enabled);
        } else if enabled {
            return Err(CudaCppError::message("ft_i8_clamp requires packed Threat FT"));
        }
        Ok(())
    }

    pub fn set_ft_update_interval(&self, interval: u64, force: bool) -> Result<()> {
        if let Some(packed) = &self.packed_ft { packed.borrow_mut().set_update_interval(interval, force) }
        else if interval == 1 { Ok(()) }
        else { Err(CudaCppError::message("FT interval requires packed FT")) }
    }

    pub fn set_ft_grad_keep_from_l1(&self, enabled: bool) -> Result<()> {
        if let Some(packed) = &self.packed_ft { packed.borrow_mut().sample_from_l1 = enabled; }
        else if enabled { return Err(CudaCppError::message("L1 sampling requires packed FT")); }
        Ok(())
    }

    pub fn set_ft_gradient_sampling(&self, ctx: &Context, ratio: f32, seed: u64) -> Result<()> {
        if let Some(packed) = &self.packed_ft { packed.borrow_mut().set_gradient_sampling(ctx, ratio, seed) }
        else if ratio == 1.0 { Ok(()) }
        else { Err(CudaCppError::message("FT gradient sampling requires packed Threat FT")) }
    }


    fn validate_batch(&self, b: &Batch<'_>) -> Result<Option<usize>> {
        self.validate_batch_mode(b, false)
    }

    fn validate_batch_mode(&self, b: &Batch<'_>, trusted_packed: bool) -> Result<Option<usize>> {
        if (self.packed_ft.is_none() && (b.stm.len() != self.batch * self.active || b.nstm.len() != self.batch * self.active))
            || b.buckets.len() != self.batch
            || b.targets.len() != self.batch
            || b.entry_weights.len() != self.batch
        {
            return Err(CudaCppError::message("invalid SFNNv20 training batch shape"));
        }
        let physical_rows = self.factorizer.map_or(self.rows, |f| f.base);
        let packed_active = if let Some(packed) = &self.packed_ft {
            if trusted_packed {
                if b.stm.len() != b.nstm.len() || b.stm.len() % self.batch != 0 {
                    return Err(CudaCppError::message("invalid packed Threat FT input length"));
                }
                let active = b.stm.len() / self.batch;
                // Empty host views select the packed-only path. The byte
                // buffers supply the actual stride, checked by sparse24_count.
                if active > packed.borrow().shape().active {
                    return Err(CudaCppError::message("invalid packed Threat FT input stride"));
                }
                Some(active)
            } else { Some(packed.borrow().validate_indices(b.stm, b.nstm)?) }
        } else if b.stm.iter().chain(b.nstm).any(|&i| i < -1 || i >= physical_rows as i32) {
            return Err(CudaCppError::message("invalid SFNNv20 training feature index"));
        } else { None };
        if b.buckets.iter().any(|&i| i < 0 || i >= self.stacks as i32)
            || b.targets.iter().any(|v| !v.is_finite())
            || b.entry_weights.iter().any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err(CudaCppError::message("invalid SFNNv20 training batch value"));
        }
        Ok(packed_active)
    }

    fn dense_weights(&self) -> sfnn2_dense::Weights<'_> {
        sfnn2_dense::Weights {
            w1: self.pair_effective_l1.as_ref().map_or(&self.weights[2], |p| &p.0),
            b1: self.pair_effective_l1.as_ref().map_or(&self.weights[3], |p| &p.1),
            w2: &self.weights[4],
            b2: &self.weights[5],
            w3: &self.weights[6],
            b3: &self.weights[7],
        }
    }

    fn shared_l1(&self, backward: bool) -> Option<sfnn2_dense::SharedL1<'_>> {
        (self.weights.len() == 10).then(|| sfnn2_dense::SharedL1 {
            weights: &self.weights[8],
            bias: &self.weights[9],
            gradients: backward
                .then(|| sfnn2_dense::SharedL1Gradients { weights: &self.gradients[8], bias: &self.gradients[9] }),
        })
    }

    /// Evaluate the same forward path as training, without updating weights.
    pub fn forward(&self, ctx: &Context, batch: Batch<'_>, qat: bool) -> Result<Vec<f32>> {
        self.forward_impl(ctx, batch, qat, false)
    }

    fn forward_impl(&self, ctx: &Context, batch: Batch<'_>, qat: bool, cache: bool) -> Result<Vec<f32>> {
        self.forward_impl_mode(ctx, batch, i32::from(qat), cache)
    }

    /// Validation with the same fake quantization used by the training step.
    pub fn forward_fake_quant(&self, ctx: &Context, batch: Batch<'_>) -> Result<Vec<f32>> {
        self.forward_impl_mode(ctx, batch, 2, false)
    }

    fn forward_impl_mode(&self, ctx: &Context, batch: Batch<'_>, mode: i32, cache: bool) -> Result<Vec<f32>> {
        let active = self.validate_batch(&batch)?;
        self.forward_checked(ctx, batch, mode, cache, active, false)
    }

    fn validation_bounds(&self) -> (usize, usize, usize, usize) {
        let rows = self.packed_ft.as_ref().map_or_else(|| self.factorizer.map_or(self.rows, |f| f.base), |p| {
            let s = p.borrow().shape();
            s.piece_rows + 216720 + s.ek_rows
        });
        (self.batch, self.active, rows, self.stacks)
    }

    pub fn prepare_validation(&self, stm: Vec<i32>, nstm: Vec<i32>, buckets: Vec<i32>,
        targets: Vec<f32>, entry_weights: Vec<f32>) -> Result<ValidationBatch> {
        let mut data = ValidationBatch { stm, nstm, buckets, targets, entry_weights,
            bounds: self.validation_bounds(), active: None };
        data.active = self.validate_batch(&data.batch())?;
        Ok(data)
    }

    pub fn forward_validation(&self, ctx: &Context, data: &ValidationBatch, integer: bool) -> Result<Vec<f32>> {
        if data.bounds != self.validation_bounds() || data.active.is_some() != self.packed_ft.is_some() {
            return Err(CudaCppError::message("SFNNv20 validation layout changed"));
        }
        self.forward_checked(ctx, data.batch(), i32::from(integer), false, data.active, false)
    }

    /// Share only the inputs and the current effective L1 between both passes.
    pub fn forward_validation_pair(&self, ctx: &Context, data: &ValidationBatch) -> Result<(Vec<f32>, Vec<f32>)> {
        let float = self.forward_validation(ctx, data, false)?;
        let integer = self.forward_checked(ctx, data.batch(), 1, false, data.active, true)?;
        Ok((float, integer))
    }

    fn forward_checked(&self, ctx: &Context, batch: Batch<'_>, mode: i32, cache: bool,
        packed_active: Option<usize>, repeat: bool) -> Result<Vec<f32>> {
        if !repeat {
            self.prepare_pair_l1(ctx, false, false)?;
            if self.packed_ft.is_none() {
                self.stm.upload(ctx, batch.stm)?;
                self.nstm.upload(ctx, batch.nstm)?;
            }
            self.buckets.upload(ctx, batch.buckets)?;
        }
        let transpose = mode == 0 && self.transpose_ft;
        let dot_rows = mode == 1 && self.width % 128 == 0 && self.batch <= 65536;
        if mode == 2 || dot_rows {
            if mode == 2 && self.packed_ft.is_none() {
            sfnn2_ft::prepare_ft_mode(ctx, &self.weights[0], &self.quant_ft, self.rows, self.width, self.factorizer, true)?;
            }
            sfnn2_dense::prepare_l1_mode(ctx, self.dense_weights().w1,
                if self.pair_effective_l1.is_some() { None } else { self.weights.get(8) },
                &self.quant_l1, self.width, self.stacks, mode == 2 && self.weights.len() < 10)?;
        }
        if let Some(packed) = &self.packed_ft {
            let mut packed = packed.borrow_mut();
            // With int8 clamp the packed training kernel computes the same
            // integer activation, but byte derivatives cannot supply qstats.
            let fast_integer = mode == 1 && !cache && self.batch <= 65536 && packed.i8_forward_available();
            packed.set_fake_quant(mode == 2 || fast_integer)?;
            let active = packed_active.expect("packed batch active width");
            let output = if repeat { packed.repeat_integer(ctx, fast_integer)? }
                else if mode == 1 && !fast_integer { packed.forward_integer_validated(ctx, batch.stm, batch.nstm, active)? }
                else { packed.forward_validated(ctx, batch.stm, batch.nstm, active)? };
            if transpose {
                sfnn2_dense::transpose_ft(ctx, output, &self.ft_upstream, self.batch, self.width)?;
            }
            if mode == 1 && cache { packed.write_integer_cache(ctx, &self.ft_cache)?; }
            packed.discard_pending();
            if fast_integer { packed.set_fake_quant(false)?; }
        } else { sfnn2_ft::forward_backward_factorized_mode(
            ctx,
            &self.stm,
            &self.nstm,
            &self.weights[0],
            &self.weights[1],
            &self.ft_out,
            None,
            self.batch,
            self.active,
            self.rows,
            self.width,
            mode,
            self.factorizer,
            cache.then_some(&self.ft_cache),
            (mode == 2).then_some(&self.quant_ft),
            false,
        )?;
        if transpose { sfnn2_dense::transpose_ft(ctx, &self.ft_out, &self.ft_upstream, self.batch, self.width)?; }
        }
        let packed_rows = self.packed_ft.as_ref().filter(|_| !transpose).map(|p| p.borrow());
        let input = if transpose { &self.ft_upstream }
            else { packed_rows.as_ref().map_or(&self.ft_out, |p| p.activation_output()) };
        sfnn2_dense::forward_backward_with_rows(
            ctx, input,
            &self.buckets,
            self.dense_weights(),
            &self.dense_out,
            None,
            self.batch,
            self.width,
            self.stacks,
            mode,
            self.shared_l1(false),
            (cache || dot_rows).then_some(&self.dense_cache),
            (mode == 2 || dot_rows).then_some(&self.quant_l1),
            transpose,
            dot_rows.then_some(input), false,
        )?;
        self.dense_out.download(ctx)
    }

    /// Count quantized activations reaching the upper limit, excluding batch padding.
    pub fn forward_quantized_saturation(&self, ctx: &Context, batch: Batch<'_>, positions: usize)
        -> Result<(Vec<f32>, SaturationCounts)> {
        if positions == 0 || positions > self.batch {
            return Err(CudaCppError::message("invalid SFNNv20 saturation position count"));
        }
        let output = self.forward_impl(ctx, batch, true, true)?;
        let result = F32Buffer::new(ctx, 10)?;
        check(unsafe { bulletou_sfnn2_saturation_counts(ctx.as_ptr(), self.ft_cache.as_ptr(),
            self.dense_cache.as_ptr(), result.as_ptr(), positions, self.width, self.h2) })?;
        let words = result.download(ctx)?;
        let count = |i: usize| u64::from(words[i * 2].to_bits()) | (u64::from(words[i * 2 + 1].to_bits()) << 32);
        let counts = SaturationCounts { positions, ft_upper: count(0), l1_upper: count(1),
            l1_square_upper: count(2), l2_upper: count(3), l2_square_upper: count(4) };
        Ok((output, counts))
    }

    /// Runs one non-QAT batch and updates all weights. This deliberately favors
    /// correctness over speed; do not use it for production-scale training.
    pub fn step(
        &self,
        ctx: &Context,
        batch: Batch<'_>,
        params: RangerUpdateParams,
        kind: ScalarLossKind,
        output_inv_scale: f32,
    ) -> Result<ScalarLossReadback> {
        self.step_with_qat(ctx, batch, params, kind, output_inv_scale, false)
    }

    /// Dense weights are clipped after each update, regardless of QAT.
    /// FT clipping is explicit via `clip_ft`, normally at the epoch boundary.
    pub fn step_with_qat(
        &self,
        ctx: &Context,
        batch: Batch<'_>,
        params: RangerUpdateParams,
        kind: ScalarLossKind,
        output_inv_scale: f32,
        qat: bool,
    ) -> Result<ScalarLossReadback> {
        self.step_with_qat_and_lrs(ctx, batch, params, kind, output_inv_scale, qat, LayerLrMultipliers::default())
    }

    pub fn step_with_qat_and_lrs(
        &self, ctx: &Context, batch: Batch<'_>, params: RangerUpdateParams,
        kind: ScalarLossKind, output_inv_scale: f32, qat: bool, lrs: LayerLrMultipliers,
    ) -> Result<ScalarLossReadback> {
        self.step_with_qat_lrs_optimizer(ctx, batch, params, kind, output_inv_scale, qat, lrs, false)
    }

    /// Select AdamW while retaining the same FP32/FP16 moment storage as RAdam.
    pub fn step_with_qat_lrs_optimizer(
        &self, ctx: &Context, batch: Batch<'_>, params: RangerUpdateParams,
        kind: ScalarLossKind, output_inv_scale: f32, qat: bool, lrs: LayerLrMultipliers, adamw: bool,
    ) -> Result<ScalarLossReadback> {
        unsafe { self.step_with_qat_lrs_optimizer_packed24(ctx, batch, params, kind, output_inv_scale, qat, lrs, adamw, None) }
    }

    /// # Safety
    /// With packed indices, both i32 slices may be empty. In that case the
    /// packed slices must contain complete, validated rows of the same stride.
    /// Otherwise, when packed indices are provided, both sparse arrays must be
    /// validated: each row must contain only in-range feature indices followed
    /// by -1 padding. The packed rows must match exactly except that both
    /// views may omit the same number of trailing -1 entries from every row.
    pub unsafe fn step_with_qat_lrs_optimizer_packed24(
        &self, ctx: &Context, batch: Batch<'_>, params: RangerUpdateParams,
        kind: ScalarLossKind, output_inv_scale: f32, qat: bool, lrs: LayerLrMultipliers, adamw: bool,
        packed24: Option<(&[u8], &[u8])>,
    ) -> Result<ScalarLossReadback> {
        unsafe { self.enqueue_training_step(ctx, batch, params, kind, output_inv_scale, qat, lrs, adamw, packed24, None)? };
        self.loss.download(ctx)
    }

    /// The training loop only uses the scalar. Keep the stream fence, but
    /// avoid reading back two per-position arrays and the weighted sum.
    ///
    /// # Safety
    /// Same packed input requirements as step_with_qat_lrs_optimizer_packed24.
    pub unsafe fn step_mean_packed24(
        &self, ctx: &Context, batch: Batch<'_>, params: RangerUpdateParams,
        kind: ScalarLossKind, output_inv_scale: f32, qat: bool, lrs: LayerLrMultipliers, adamw: bool,
        packed24: Option<(&[u8], &[u8])>,
    ) -> Result<f32> {
        unsafe { self.enqueue_training_step(ctx, batch, params, kind, output_inv_scale, qat, lrs, adamw, packed24, None)? };
        self.read_step_mean(ctx)
    }

    fn read_step_mean(&self, ctx: &Context) -> Result<f32> {
        let mut mean = [0.0];
        self.loss.mean.download_prefix(ctx, &mut mean)?;
        Ok(mean[0])
    }

    /// Stage the next sparse input while the previous update runs. Drain the
    /// previous loss before overwriting it, and flush on every SB boundary.
    /// # Safety
    /// Same sparse input contract as step_with_qat_lrs_optimizer_packed24.
    /// Use the same compute context for the entire sequence.
    pub unsafe fn step_overlap_packed24(
        &self, ctx: &Context, transfer: &Context, batch: Batch<'_>, params: RangerUpdateParams,
        kind: ScalarLossKind, output_inv_scale: f32, qat: bool, lrs: LayerLrMultipliers, adamw: bool,
        packed24: Option<(&[u8], &[u8])>, pending: bool, flush: bool,
    ) -> Result<(Option<f32>, Option<f32>)> {
        // The loss and staging slots are ready after forward. Backward
        // consumes separate device buffers. Keep all parameter updates
        // ordered on ctx, but read the scalar on the transfer stream.
        let previous = {
            let mut slot = self.staged_metadata.borrow_mut();
            match slot.as_mut() {
                Some(meta) if meta.pending => {
                    meta.loss_ready.synchronize()?;
                    let mean = pending.then(|| self.read_step_mean(transfer)).transpose()?;
                    meta.pending = false;
                    mean
                }
                _ => pending.then(|| self.read_step_mean(ctx)).transpose()?,
            }
        };
        if previous.is_some_and(|v| !v.is_finite()) {
            ctx.synchronize()?;
            return Err(CudaCppError::message("non-finite SFNNv20 scheduled loss"));
        }
        // Check all host values during the previous update. A packed-only
        // batch has a validated host stride of zero, distinct from None.
        let staged_active = if let Some(bytes) = packed24 {
            let packed = self.packed_ft.as_ref().ok_or_else(|| CudaCppError::message("expected packed FT"))?;
            let active = self.validate_batch_mode(&batch, true)?;
            packed.borrow_mut().stage_sparse24(transfer, batch.stm.len(), bytes)?;
            let mut slot = self.staged_metadata.borrow_mut();
            if slot.is_none() {
                *slot = Some(StagedMetadata::new(ctx, self.batch)?);
            }
            if let Some(meta) = slot.as_ref() {
                meta.upload(transfer, &batch)?;
            }
            active
        } else { None };
        let step = unsafe { self.enqueue_training_step(ctx, batch, params, kind, output_inv_scale, qat, lrs, adamw,
            packed24, staged_active) };
        if step.is_err() && packed24.is_some() {
            // A failed enqueue may have copied only part of the staging slots.
            // Drain before the next call can overwrite them on another stream.
            let _ = ctx.synchronize();
        }
        step?;
        let current = flush.then(|| self.read_step_mean(ctx)).transpose()?;
        if let Some(meta) = self.staged_metadata.borrow_mut().as_mut() {
            meta.pending = staged_active.is_some() && !flush;
        }
        Ok((previous, current))
    }

    // Input copies must finish before returning even when loss readback is deferred.
    unsafe fn enqueue_training_step(
        &self, ctx: &Context, batch: Batch<'_>, params: RangerUpdateParams,
        kind: ScalarLossKind, output_inv_scale: f32, qat: bool, lrs: LayerLrMultipliers, adamw: bool,
        packed24: Option<(&[u8], &[u8])>, staged_active: Option<usize>,
    ) -> Result<()> {
        if self.packed_ft.is_some() && (params.sgd_momentum.is_some()
            || params.tatara_sgd
            || (lrs.weight_decays.is_none() && params.radam.decay != 0.0)) {
            return Err(CudaCppError::message("unsupported packed Threat optimizer or FP16 gradients"));
        }
        // Packed bytes are produced after teacher-side index validation. The
        // unsafe contract above allows us to avoid scanning the same arrays a
        // second time; the ordinary safe entry point still validates them.
        params.validate()?;
        let norm_rate = 2.0 * params.norm_loss_strength * params.radam.learning_rate;
        if !norm_rate.is_finite() || (params.norm_loss_strength != 0.0 &&
            (adamw || params.sgd_momentum.is_some() || params.tatara_sgd || params.lookahead_period == u64::MAX)) {
            return Err(CudaCppError::message("SFNNv20 norm loss requires Ranger and a finite rate"));
        }
        // SFNNv20 applies per-output correction once before RAdam. Disable
        // the legacy per-tensor correction in the generic optimizer.
        let params = RangerUpdateParams { norm_loss_strength: 0.0, ..params };
        let staged = staged_active.is_some();
        let packed_active = match staged_active {
            Some(active) => Some(active),
            None => self.validate_batch_mode(&batch, packed24.is_some())?,
        };
        self.prepare_pair_l1(ctx, qat, true)?;
        params.validate()?;
        if self.ft_half_moments.borrow().is_some() && (params.sgd_momentum.is_some() || params.tatara_sgd) {
            return Err(CudaCppError::message("SFNNv20 FP16 FT moments do not support SGD"));
        }
        if [lrs.ft, lrs.ft_bucket, lrs.threat, lrs.l1, lrs.l2, lrs.l2_bias, lrs.output].into_iter().any(|v| !v.is_finite() || v < 0.0) {
            return Err(CudaCppError::message("invalid SFNNv20 layer learning-rate multiplier"));
        }
        if let Some(decays) = lrs.weight_decays { decays.validate()?; }
        let packed_update = if let Some(packed) = &self.packed_ft {
            let mut radam = params.radam;
            radam.learning_rate *= lrs.ft;
            let decay = lrs.weight_decays;
            let groups = sfnn2_threat::PackedFtOptimizerGroups {
                piece_lr_mult: lrs.ft_bucket, threat_lr_mult: lrs.threat,
                physical_decay: decay.map_or(0.0, |d| d.ft),
                shared_decay: decay.map_or(0.0, |d| d.virtual_ft),
            };
            let ft_params = RangerUpdateParams { radam, ..params };
            packed.borrow().validate_next_step(ft_params, groups, adamw)?;
            Some((ft_params, groups))
        } else { None };
        let mut group_params = vec![params; self.weights.len()];
        if let Some(d) = lrs.weight_decays {
            for (i, p) in group_params.iter_mut().enumerate() {
                let decay = match i { 0 => d.ft, 2 | 4 | 6 => d.dense, 8 | 10 => d.factorized, _ => 0.0 };
                p.radam.decay = grouped_decay_for_kernel(*p, decay, adamw);
            }
        }
        let multipliers = [lrs.ft, lrs.ft, lrs.l1, lrs.l1, lrs.l2, lrs.l2 * lrs.l2_bias,
            lrs.output, lrs.output, lrs.l1, lrs.l1, lrs.l1, lrs.l1];
        for (p, multiplier) in group_params.iter_mut().zip(multipliers) {
            p.radam.learning_rate *= multiplier;
            p.validate()?;
        }
        // Bound L1 residual, shared and axis weights independently, including
        // Lookahead updates. Never push the sum's excess back into residual.
        for (i, p) in group_params.iter_mut().enumerate() {
            let limit = match i {
                2 | 6 | 8 | 10 => 127.0 / 128.0,
                4 => 127.0 / 64.0,
                _ => continue,
            };
            p.radam.min_weight = p.radam.min_weight.max(-limit);
            p.radam.max_weight = p.radam.max_weight.min(limit);
            p.clip_after_lookahead = true;
            p.validate()?;
        }
        if !output_inv_scale.is_finite() || output_inv_scale <= 0.0 {
            return Err(CudaCppError::message("invalid SFNNv20 output scale"));
        }
        if self.packed_ft.is_none() {
            self.stm.upload(ctx, batch.stm)?;
            self.nstm.upload(ctx, batch.nstm)?;
        }
        if staged {
            // Both copies and the unpack precede loss_ready on this stream.
            let slot = self.staged_metadata.borrow();
            let meta = slot.as_ref().ok_or_else(|| CudaCppError::message("missing staged batch metadata"))?;
            self.buckets.copy_from(ctx, &meta.buckets)?;
            self.targets.copy_from(ctx, &meta.targets)?;
            self.entry.copy_from(ctx, &meta.entry)?;
        } else {
            self.buckets.upload(ctx, batch.buckets)?;
            self.targets.upload(ctx, batch.targets)?;
            self.entry.upload(ctx, batch.entry_weights)?;
        }
        let ft_qat = qat && self.train_ft_qat.get();
        if ft_qat && self.packed_ft.is_none() {
            sfnn2_ft::prepare_ft_mode(ctx, &self.weights[0], &self.quant_ft, self.rows, self.width, self.factorizer, true)?;
        }
        let eligible_float_cache = !ft_qat && self.transpose_ft && self.batch >= 1024
            && self.factorizer.is_some_and(|f| matches!(f.base, 73_305 | 74_601 | 290_025 | 291_321))
            && std::env::var_os("BULLETOU_SFNN2_FLOAT_FT_CACHE_REFERENCE").is_none()
            && std::env::var_os("BULLETOU_SFNN2_FLOAT_FT_FORWARD_REFERENCE").is_none();
        let mut float_cache = self.float_ft_cache.borrow_mut();
        if eligible_float_cache && float_cache.is_none() && !self.float_ft_cache_unavailable.get() {
            let cache_len = 2 * self.batch * self.width;
            if unsafe { bulletou_sfnn2_float_cache_fits(ctx.as_ptr(), cache_len * std::mem::size_of::<f32>()) } != 0 {
                *float_cache = F32Buffer::new(ctx, cache_len).ok();
            }
            if float_cache.is_none() { self.float_ft_cache_unavailable.set(true); }
        }
        if ft_qat { *float_cache = None; self.float_ft_cache_unavailable.set(false); }
        let use_float_cache = eligible_float_cache && float_cache.is_some();
        let transpose = self.transpose_ft;
        let fused_transpose = self.packed_ft.is_none() && ft_qat && transpose && self.width % 128 == 0
            && (std::env::var_os("BULLETOU_SFNN2_FT_FUSED_TRANSPOSE").is_some()
                || [
                    "BULLETOU_SFNN2_FT_FUSED_TRANSPOSE_REFERENCE",
                    "BULLETOU_SFNN2_FT_FORWARD_REFERENCE",
                    "BULLETOU_SFNN2_FT_FORWARD_FOUR_REFERENCE",
                    "BULLETOU_SFNN2_FT_FORWARD_FOUR",
                ].iter().all(|name| std::env::var_os(name).is_none()));
        let packed_transpose = transpose && self.packed_ft.is_some()
            && std::env::var_os("BULLETOU_PACKED_LAYOUT_REFERENCE").is_none();
        let direct_rows = packed_transpose && (ft_qat || (!qat && self.batch >= 1024)) && self.width % 128 == 0 && self.batch <= 65536
            && self.shared_l1(false).is_none() && std::env::var_os("BULLETOU_QAT_DOT_REFERENCE").is_none();
        // Only pass partial sums produced by this forward. Packed weights
        // stay unchanged until step_with_norm, including across dense updates.
        let mut scratch = self.packed_norm.borrow_mut();
        let mut norm = None;
        let mut byte_rows = false;
        if let Some(packed) = &self.packed_ft {
            let mut packed = packed.borrow_mut();
            packed.set_fake_quant(ft_qat)?;
            // Very narrow matrices lack enough independent columns to
            // hide the latency of walking all rows in the fused kernel.
            if norm_rate != 0.0 && !packed.shape().threat_square_factorize && (packed.uses_i8_pack() || packed.prepare_float_pack(ctx, !self.train_ft_qat.get())) && self.width >= 512
                && (self.width >= 1024 || packed.shape().threat_width >= 256)
                && std::env::var_os("BULLETOU_FT_NORM_REFERENCE").is_none() {
                if scratch.is_none() { *scratch = Some(F32Buffer::new(ctx, self.width * 256)?); }
                norm = scratch.as_ref();
            }
            let active = packed_active.expect("packed batch active width");
            // With no i32 mirror the packed stride controls the 257-row
            // limit for byte output, not the empty host slice.
            let active = if active == 0 {
                let (a, b) = packed24.ok_or_else(|| CudaCppError::message("missing packed24 rows"))?;
                packed.sparse24_count(0, a, b)? / self.batch
            } else { active };
            byte_rows = direct_rows && packed.uses_i8_pack() && active <= 257
                && std::env::var_os("BULLETOU_FT_OUTPUT_REFERENCE").is_none();
            let output = unsafe { packed.forward_validated_packed24(ctx, batch.stm, batch.nstm,
                active, packed24, staged, norm, byte_rows, !self.train_ft_qat.get())? };
            if packed_transpose {
                if !direct_rows {
                    sfnn2_dense::transpose_ft(ctx, output, &self.ft_upstream, self.batch, self.width)?;
                }
            } else {
                self.ft_out.copy_from(ctx, output)?;
            }
        } else { sfnn2_ft::forward_backward_factorized_layout(
            ctx,
            &self.stm,
            &self.nstm,
            &self.weights[0],
            &self.weights[1],
            if fused_transpose { &self.ft_upstream } else { &self.ft_out },
            None,
            self.batch,
            self.active,
            self.rows,
            self.width,
            if ft_qat { 2 } else { 0 },
            self.factorizer,
            if ft_qat { Some(&self.ft_cache) } else if use_float_cache { float_cache.as_ref() } else { None },
            ft_qat.then_some(&self.quant_ft),
            false,
            fused_transpose,
        )?; }
        if transpose && !fused_transpose && !packed_transpose {
            // The forward output is no longer needed after transposition. Reuse
            // the upstream buffer for dense input and write its gradient into
            // ft_out. QAT FT backward reads cached activations, and may safely
            // read its upstream gradient from the same buffer as `output`.
            // Without QAT the backward pass recomputes and writes its output,
            // so it uses the other buffer to avoid overwriting the gradient.
            sfnn2_dense::transpose_ft(ctx, &self.ft_out, &self.ft_upstream, self.batch, self.width)?;
        }
        let packed_rows = self.packed_ft.as_ref().filter(|_| packed_transpose).map(|p| p.borrow());
        let row_input = packed_rows.as_ref().map(|p| p.activation_output());
        let dense_input = if direct_rows { row_input.unwrap() } else if transpose { &self.ft_upstream } else { &self.ft_out };
        let ft_gradient = if transpose { &self.ft_out } else { &self.ft_upstream };
        if qat && self.pair_effective_l1.is_none() {
            sfnn2_dense::prepare_l1_mode(ctx, self.dense_weights().w1, self.weights.get(8),
                &self.quant_l1, self.width, self.stacks, self.weights.len() < 10)?;
        }
        sfnn2_dense::forward_backward_with_rows(
            ctx,
            dense_input,
            &self.buckets,
            self.dense_weights(),
            &self.dense_out,
            None,
            self.batch,
            self.width,
            self.stacks,
            if qat { 2 } else { 0 },
            self.shared_l1(false),
            Some(&self.dense_cache),
            qat.then_some(&self.quant_l1),
            transpose && !direct_rows,
            row_input.filter(|_| direct_rows), byte_rows,
        )?;
        let reference_loss_sum = std::env::var_os("BULLETOU_SFNN2_LOSS_SUM_REFERENCE").is_some();
        scalar_loss_device_from_buffers_with_finalize(
            ctx,
            kind,
            output_inv_scale,
            self.batch,
            &self.dense_out,
            &self.targets,
            &self.entry,
            &self.loss,
            reference_loss_sum,
        )?;
        if !reference_loss_sum {
            check(unsafe { bulletou_sfnn2_loss_sum(ctx.as_ptr(), self.loss.per_sample.as_ptr(),
                self.loss.weighted_sum.as_ptr(), self.loss.mean.as_ptr(), self.batch) })?;
        }
        if staged {
            let slot = self.staged_metadata.borrow();
            let meta = slot.as_ref().ok_or_else(|| CudaCppError::message("missing staged batch metadata"))?;
            meta.loss_ready.record(ctx)?;
        }
        let mut draw = packed_rows.as_ref().and_then(|p| p.l1_draw());
        sfnn2_dense::forward_backward_draw(
            ctx,
            dense_input,
            &self.buckets,
            self.dense_weights(),
            &self.dense_out,
            Some(sfnn2_dense::Gradients {
                upstream: &self.loss.mean_output_gradients,
                input: ft_gradient,
                w1: &self.gradients[2],
                b1: &self.gradients[3],
                w2: &self.gradients[4],
                b2: &self.gradients[5],
                w3: &self.gradients[6],
                b3: &self.gradients[7],
            }),
            self.batch,
            self.width,
            self.stacks,
            if qat { 2 } else { 0 },
            self.shared_l1(true),
            Some(&self.dense_cache),
            qat.then_some(&self.quant_l1),
            transpose && !direct_rows,
            row_input, byte_rows, draw.as_mut(),
        )?;
        let deferred_stacks = draw.as_ref().map_or(0, |d| d.deferred_stacks);
        let selected = draw.is_some_and(|d| d.selected());
        drop(packed_rows);
        if let Some(packed) = &self.packed_ft {
            let mut ft = packed.borrow_mut();
            let masked = packed_update.is_some_and(|(p, groups)| ft.fused_norm(p, groups, adamw, norm_rate));
            ft.backward_gx(ctx, ft_gradient, selected, masked, deferred_stacks)?;
        } else { sfnn2_ft::forward_backward_factorized_mode(
            ctx,
            &self.stm,
            &self.nstm,
            &self.weights[0],
            &self.weights[1],
            if transpose && !ft_qat { &self.ft_upstream } else { &self.ft_out },
            Some(sfnn2_ft::Gradients {
                upstream: ft_gradient,
                weights: &self.gradients[0],
                bias: &self.gradients[1],
            }),
            self.batch,
            self.active,
            self.rows,
            self.width,
            if ft_qat { 2 } else { 0 },
            self.factorizer,
            if use_float_cache { float_cache.as_ref() } else { Some(&self.ft_cache) },
            ft_qat.then_some(&self.quant_ft),
            self.ft_half_gradients.get(),
        )?; }
        if let Some((w,b)) = &self.pair_effective_l1 {
            sfnn2_dense::pair_l1(ctx, &self.gradients[2], &self.gradients[8], &self.gradients[10], Some(w), 16*self.width, self.stacks, 1)?;
            sfnn2_dense::pair_l1(ctx, &self.gradients[3], &self.gradients[9], &self.gradients[11], Some(b), 16, self.stacks, 1)?;
        }
        // Pair reductions are finished. The effective L1 buffer is scratch
        // until fold_bounded_pair; each update consumes its own row scales.
        let row_norm = |i: usize| self.pair_effective_l1.as_ref()
            .filter(|_| norm_rate > 0.0 && matches!(i, 2 | 10) && self.width % 4 == 0
                && self.width <= 4096 && self.weights[i].len() >= 1 << 20)
            .map(|(w,_)| (w, self.width, norm_rate));
        if norm_rate != 0.0 {
            // Packed FT computes its column norms immediately before the range updates.
            if self.packed_ft.is_none() {
                sfnn2_threat::regularize_ft(ctx, &self.weights[0], self.rows, self.width, norm_rate)?;
                sfnn2_threat::regularize_dense(ctx, &self.weights[1], self.width, norm_rate)?;
            }
            let dense = &self.weights[2..];
            let mut lengths = [0; 10];
            for (i, (len, w)) in lengths.iter_mut().zip(dense).enumerate() {
                *len = match i + 2 {
                    2 | 8 | 10 => self.width,
                    4 => 32,
                    6 => 32 + 2 * self.h2,
                    _ => w.len(), // each bias tensor is one group
                };
            }
            sfnn2_threat::regularize_dense_groups(ctx, dense, &lengths[..dense.len()], norm_rate, |i| row_norm(i+2).is_some())?;
        }
        for i in 0..self.weights.len() {
            if self.packed_ft.is_some() && i < 2 { continue; }
            let s = self.optimizer[i].borrow();
            let half = self.ft_half_moments.borrow();
            if i == 0 && (lrs.ft_bucket != 1.0 || lrs.threat != 1.0 || lrs.weight_decays.is_some()) {
                let base = self.factorizer.map_or(self.rows, |f| f.base);
                let factorized_end = if matches!(base, 290_025 | 291_321) { 73_305 } else { base };
                let threat_end = if matches!(base, 290_025 | 291_321) { 290_025 } else { factorized_end };
                let bucket_mult = lrs.ft_bucket;
                let d = lrs.weight_decays;
                let ranges = [(0, factorized_end, bucket_mult, d.map(|x| x.ft)),
                    (factorized_end, threat_end, lrs.threat, d.map(|x| x.ft)),
                    (threat_end, base, 1.0, d.map(|x| x.ft)),
                    (base, self.rows, 1.0, d.map(|x| x.virtual_ft))];
                for (start, end, multiplier, decay) in ranges {
                    if start == end { continue; }
                    let offset = start * self.width; let count = (end-start) * self.width;
                    if (count % 4 == 0 && offset % 4 != 0)
                        || (half.is_some() && (offset % 4 != 0 || count % 4 != 0)) {
                        return Err(CudaCppError::message("unaligned SFNNv20 FT optimizer ranges"));
                    }
                    let mut p = group_params[i]; p.radam.learning_rate *= multiplier; if let Some(d) = decay { p.radam.decay = grouped_decay_for_kernel(p, d, adamw); } p.validate()?;
                }
                for (start, end, multiplier, decay) in ranges {
                    if start == end { continue; }
                    let mut p = group_params[i]; p.radam.learning_rate *= multiplier; if let Some(d) = decay { p.radam.decay = grouped_decay_for_kernel(p, d, adamw); }
                    ranger_update_device_range(ctx, p, RangerDeviceStateMut {
                        gradients: &self.gradients[i], weights: &self.weights[i], momentum: &s.momentum,
                        velocity: &s.velocity, slow_params: &s.slow_params,
                    }, half.as_ref(), adamw, start * self.width, (end-start) * self.width)?;
                }
                continue;
            }
            // Dense backward overwrites every row (including empty buckets)
            // or clears it before atomic accumulation. The pair reductions
            // also assign every element. FT has separate accumulation rules.
            ranger_update_with_gradient_policy(
                ctx,
                group_params[i],
                RangerDeviceStateMut {
                    gradients: &self.gradients[i],
                    weights: &self.weights[i],
                    momentum: &s.momentum,
                    velocity: &s.velocity,
                    slow_params: &s.slow_params,
                },
                if i == 0 { half.as_ref() } else { None },
                adamw, i >= 2, row_norm(i),
            )?;
        }
        if let (Some(packed), Some((ft_params, groups))) = (&self.packed_ft, packed_update) {
            packed.borrow_mut().step_with_norm(ctx, ft_params, groups, adamw, norm_rate, norm)?;
        }
        if let Some((w,_)) = &self.pair_effective_l1 {
            sfnn2_dense::fold_bounded_pair(ctx, &self.weights[2], &self.weights[8], &self.weights[10],
                w, 16*self.width, self.stacks, qat.then_some(&self.quant_l1))?;
            self.prepared_pair_qat.set(Some(qat));
        }
        Ok(())
    }

    /// Clip FT physical + virtual weights, leaving virtual rows and optimizer state intact.
    pub fn clip_ft(&self, ctx: &Context) -> Result<()> {
        if let Some(packed) = &self.packed_ft { return packed.borrow_mut().clip_weights(ctx); }
        let (base, virtual_rows, alpha) =
            self.factorizer.map_or((self.rows, 0, 0.0), |f| (f.base, f.virtual_rows, f.alpha));
        sfnn2_ft::clip_effective(ctx, &self.weights[0], base, virtual_rows, self.width, alpha)
    }

    /// Statistics are over all physical FT weight cells, after factorizer folding.
    pub fn ft_range_stats(&self, ctx: &Context) -> Result<sfnn2_ft::FtRangeStats> {
        if let Some(packed) = &self.packed_ft { return packed.borrow().range_stats(ctx); }
        let (base, virtual_rows, alpha) = self.factorizer.map_or((self.rows, 0, 0.0), |f| (f.base, f.virtual_rows, f.alpha));
        sfnn2_ft::range_stats(ctx, &self.weights[0], base, virtual_rows, self.width, alpha)
    }

    /// Groups are FT weight/bias, L1 weight/bias, L2 weight/bias, output weight/bias.
    pub fn download_weights(&self, ctx: &Context) -> Result<Vec<Vec<f32>>> {
        if self.packed_ft.is_some() { return Err(CudaCppError::message("packed Threat weight export is not connected yet")); }
        self.weights.iter().map(|w| w.download(ctx)).collect()
    }

    /// Read selected master-weight cells without downloading a full tensor.
    pub fn probe_weights(&self, ctx: &Context, group: usize, offsets: &[usize]) -> Result<Vec<f32>> {
        if self.packed_ft.is_some() && group < 2 {
            return Err(CudaCppError::message("use packed FT snapshot for packed Threat weight probes"));
        }
        let weights = self.weights.get(group).ok_or_else(|| CudaCppError::message("invalid SFNNv20 probe group"))?;
        sfnn2_ft::probe(ctx, weights, offsets)
    }

    /// Sample the FT outputs from the most recent forward/backward call.
    pub fn probe_ft_outputs(&self, ctx: &Context, offsets: &[usize]) -> Result<Vec<f32>> {
        sfnn2_ft::probe(ctx, &self.ft_out, offsets)
    }

    /// Use scaled FP16 sparse FT weight gradients; bias gradients remain FP32.
    pub fn set_ft_half_gradients(&self, enabled: bool) {
        self.ft_half_gradients.set(enabled);
        if let Some(packed) = &self.packed_ft { packed.borrow_mut().set_half_gradients(enabled); }
    }

    /// Experimental FP16 FT optimizer moments. This does not enable all_optim.
    pub fn set_ft_half_moments(&self, ctx: &Context, enabled: bool) -> Result<()> {
        if let Some(packed) = &self.packed_ft { return packed.borrow_mut().set_half_moments(ctx, enabled); }
        let mut half = self.ft_half_moments.borrow_mut();
        let mut optimizer = self.optimizer[0].borrow_mut();
        let len = self.weights[0].len();
        if enabled && half.is_none() {
            if len % 4 != 0 {
                return Err(CudaCppError::message("SFNNv20 FP16 FT moments require a length divisible by four"));
            }
            let empty_momentum = F32Buffer::new(ctx, 0)?;
            let empty_velocity = F32Buffer::new(ctx, 0)?;
            let encoded = FtHalfMoments::new(ctx, &optimizer, false)?;
            // Encoding reads the old FP32 buffers asynchronously.
            ctx.synchronize()?;
            optimizer.momentum = empty_momentum;
            optimizer.velocity = empty_velocity;
            *half = Some(encoded);
        } else if !enabled {
            if let Some(state) = half.as_ref() {
                let momentum = F32Buffer::new(ctx, len)?;
                let velocity = F32Buffer::new(ctx, len)?;
                state.decode_buffers(ctx, &momentum, &velocity)?;
                let counts = state.take_counts(ctx)?;
                let previous = self.ft_half_counts.get();
                self.ft_half_counts.set([previous[0].saturating_add(counts[0]), previous[1].saturating_add(counts[1])]);
                optimizer.momentum = momentum;
                optimizer.velocity = velocity;
            }
            *half = None;
        }
        Ok(())
    }

    /// Read and reset the clipped and NaN FP16 moment counters.
    pub fn take_ft_half_moment_counts(&self, ctx: &Context) -> Result<[u64; 2]> {
        if let Some(packed) = &self.packed_ft { return packed.borrow_mut().take_half_moment_counts(ctx); }
        let current = match self.ft_half_moments.borrow().as_ref() {
            Some(state) => state.take_counts(ctx)?, None => [0; 2],
        };
        let previous = self.ft_half_counts.replace([0; 2]);
        Ok([previous[0].saturating_add(current[0]), previous[1].saturating_add(current[1])])
    }

    pub fn snapshot(&self, ctx: &Context) -> Result<Snapshot> {
        if self.packed_ft.is_some() { return Err(CudaCppError::message("packed Threat checkpoint is not connected yet")); }
        self.snapshot_dense(ctx)
    }

    fn snapshot_dense(&self, ctx: &Context) -> Result<Snapshot> {
        let mut optimizer = Vec::with_capacity(self.optimizer.len());
        for (i, state) in self.optimizer.iter().enumerate() {
            let state = state.borrow();
            if i == 0 {
                if let Some(half) = self.ft_half_moments.borrow().as_ref() {
                    let len = self.weights[0].len();
                    let chunk = len.min(1 << 20);
                    let momentum = F32Buffer::new(ctx, chunk)?;
                    let velocity = F32Buffer::new(ctx, chunk)?;
                    let mut host_momentum = vec![0.0; len];
                    let mut host_velocity = vec![0.0; len];
                    for offset in (0..len).step_by(chunk) {
                        let count = chunk.min(len - offset);
                        half.decode_range(ctx, &momentum, &velocity, offset, count)?;
                        momentum.download_prefix(ctx, &mut host_momentum[offset..offset+count])?;
                        velocity.download_prefix(ctx, &mut host_velocity[offset..offset+count])?;
                    }
                    optimizer.push(RangerParamStateReadback {
                        momentum: host_momentum, velocity: host_velocity,
                        slow_params: state.slow_params.download(ctx)?,
                    });
                    continue;
                }
            }
            optimizer.push(state.download(ctx)?);
        }
        Ok(Snapshot { weights: self.weights.iter().map(|w| w.download(ctx)).collect::<Result<Vec<_>>>()?,
            optimizer, ft_factorizer: self.factorizer })
    }

    /// Snapshot dense and packed FT at the same completed optimizer step.
    pub fn snapshot_packed(&self, ctx: &Context) -> Result<(Snapshot, sfnn2_threat::PackedFtSnapshot)> {
        let packed = self.packed_ft.as_ref().ok_or_else(|| CudaCppError::message("runner has no packed Threat FT"))?;
        let ft = packed.borrow().snapshot(ctx)?;
        Ok((self.snapshot_dense(ctx)?, ft))
    }

    /// Create a self-contained packed checkpoint at the current update.
    pub fn packed_checkpoint(&self, ctx: &Context, epoch: u64, superbatch: u64,
        optimizer_step: u64, teacher_cursor: Vec<u8>) -> Result<sfnn2_packed_checkpoint::PackedCheckpoint> {
        let (snapshot, ft) = self.snapshot_packed(ctx)?;
        let checkpoint = sfnn2_packed_checkpoint::PackedCheckpoint {
            dense: sfnn2_checkpoint::Checkpoint {
                shape: sfnn2_checkpoint::Shape { batch: self.batch, active: self.active, rows: 1,
                    width: self.width, stacks: self.stacks },
                epoch, superbatch, optimizer_step, teacher_cursor, snapshot,
            }, ft,
        };
        checkpoint.validate().map_err(|e| CudaCppError::message(e.to_string()))?;
        Ok(checkpoint)
    }

    pub fn restore_packed_checkpoint(&self, ctx: &Context,
        checkpoint: &sfnn2_packed_checkpoint::PackedCheckpoint) -> Result<()> {
        checkpoint.validate().map_err(|e| CudaCppError::message(e.to_string()))?;
        if checkpoint.dense.shape.stacks != self.stacks {
            return Err(CudaCppError::message("packed Threat checkpoint dense layout differs"));
        }
        self.restore_packed(ctx, &checkpoint.dense.snapshot, &checkpoint.ft)
    }

    /// Checks all lengths and values before touching device state.
    pub fn restore(&self, ctx: &Context, snapshot: &Snapshot) -> Result<()> {
        if self.packed_ft.is_some() { return Err(CudaCppError::message("packed Threat checkpoint is not connected yet")); }
        self.restore_dense(ctx, snapshot)
    }

    fn validate_dense_snapshot(&self, snapshot: &Snapshot) -> Result<()> {
        if snapshot.ft_factorizer != self.factorizer {
            return Err(CudaCppError::message("SFNNv20 FT factorizer differs from checkpoint"));
        }
        if snapshot.weights.len() != self.weights.len() || snapshot.optimizer.len() != self.optimizer.len() {
            return Err(CudaCppError::message("invalid SFNNv20 reference snapshot group count"));
        }
        for i in 0..self.weights.len() {
            let n = self.weights[i].len();
            let o = &snapshot.optimizer[i];
            if snapshot.weights[i].len() != n
                || o.momentum.len() != n
                || o.velocity.len() != n
                || o.slow_params.len() != n
                || snapshot.weights[i]
                    .iter()
                    .chain(&o.momentum)
                    .chain(&o.velocity)
                    .chain(&o.slow_params)
                    .any(|v| !v.is_finite())
            {
                return Err(CudaCppError::message(format!("invalid SFNNv20 reference snapshot group {i}")));
            }
        }
        Ok(())
    }

    // Old checkpoints could store arbitrarily large cancelling components.
    // Fold only affected columns, using the same axis order as inference. Apply
    // the same translation to Lookahead's slow representation; moments stay put.
    fn rebase_legacy_l1(&self, ctx: &Context, snapshot: &Snapshot) -> Result<()> {
        if self.weights.len() < 10 { return Ok(()); }
        let stride = 16 * self.width;
        let mut mask = vec![false; stride];
        for i in (2..self.weights.len()).step_by(2).filter(|&i| i == 2 || i >= 8) {
            for rows in [&snapshot.weights[i], &snapshot.optimizer[i].slow_params] {
                for row in rows.chunks_exact(stride) {
                    for (flag, &v) in mask.iter_mut().zip(row) {
                        *flag |= v.abs() > 127.0 / 128.0;
                    }
                }
            }
        }
        if !mask.contains(&true) { return Ok(()); }
        let rebase = |r: &F32Buffer, s: &F32Buffer, axis: Option<&F32Buffer>| -> Result<()> {
            let mut residual = r.download(ctx)?;
            let mut shared = s.download(ctx)?;
            let folded = if let Some(a) = axis {
                let out = &self.pair_effective_l1.as_ref().unwrap().0;
                sfnn2_dense::pair_l1(ctx, r, s, a, Some(out), stride, self.stacks, 0)?;
                let mut axes = a.download(ctx)?;
                for row in axes.chunks_exact_mut(stride) {
                    for (v, &reset) in row.iter_mut().zip(&mask) {
                        if reset { *v = 0.0; }
                    }
                }
                a.upload(ctx, &axes)?;
                Some(out.download(ctx)?)
            } else { None };
            for (i, row) in residual.chunks_exact_mut(stride).enumerate() {
                for j in 0..stride {
                    if mask[j] {
                        let v = folded.as_ref().map_or_else(|| row[j] + shared[j], |w| w[i*stride+j]);
                        row[j] = v.clamp(-127.0/128.0, 127.0/128.0);
                    }
                }
            }
            for (v, &reset) in shared.iter_mut().zip(&mask) {
                if reset { *v = 0.0; }
            }
            r.upload(ctx, &residual)?;
            s.upload(ctx, &shared)
        };
        rebase(&self.weights[2], &self.weights[8], self.weights.get(10))?;
        let axes = self.optimizer.get(10).map(|o| o.borrow());
        rebase(&self.optimizer[2].borrow().slow_params, &self.optimizer[8].borrow().slow_params,
            axes.as_ref().map(|o| &o.slow_params))?;
        eprintln!("SFNNv20: rebased {} of {stride} L1 weight columns from legacy checkpoint",
            mask.iter().filter(|&&v| v).count());
        Ok(())
    }

    fn restore_dense(&self, ctx: &Context, snapshot: &Snapshot) -> Result<()> {
        self.validate_dense_snapshot(snapshot)?;
        self.prepared_pair_qat.set(None);
        let half_enabled = self.ft_half_moments.borrow().is_some();
        if half_enabled { self.set_ft_half_moments(ctx, false)?; }
        for i in 0..self.weights.len() {
            self.weights[i].upload(ctx, &snapshot.weights[i])?;
            let o = &snapshot.optimizer[i];
            self.optimizer[i].borrow().upload(
                ctx,
                self.weights[i].len(),
                RangerParamHostState { momentum: &o.momentum, velocity: &o.velocity, slow_params: &o.slow_params },
            )?;
        }
        self.rebase_legacy_l1(ctx, snapshot)?;
        if half_enabled { self.set_ft_half_moments(ctx, true)?; }
        Ok(())
    }

    /// Restore both portions of a packed model. FT half moments must be
    /// disabled before restore and can be enabled again afterwards.
    pub fn restore_packed(&self, ctx: &Context, dense: &Snapshot,
        ft: &sfnn2_threat::PackedFtSnapshot) -> Result<()> {
        let packed = self.packed_ft.as_ref().ok_or_else(|| CudaCppError::message("runner has no packed Threat FT"))?;
        self.validate_dense_snapshot(dense)?;
        ft.validate()?;
        let mut expected = packed.borrow().shape();
        expected.fake_quant = ft.shape.fake_quant;
        if expected != ft.shape {
            return Err(CudaCppError::message("packed Threat checkpoint shape mismatch"));
        }
        // The placeholder is never optimized; a nonzero value indicates a
        // mismatched or malformed dense checkpoint.
        for i in 0..2 {
            let o = &dense.optimizer[i];
            if dense.weights[i].iter().chain(&o.momentum).chain(&o.velocity).chain(&o.slow_params).any(|&v| v != 0.0) {
                return Err(CudaCppError::message("packed Threat dense FT placeholder must be zero"));
            }
        }
        packed.borrow_mut().restore_snapshot(ctx, ft)?;
        self.restore_dense(ctx, dense)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires CUDA"]
    fn fused_dense_lookahead_matches_separate_updates() {
        let ctx = Context::new(0).unwrap();
        let width = 1536;
        let n = width*9;
        let values = |seed: usize| (0..n).map(|i|
            (((i+seed)*131%257) as f32-128.0)/931.0).collect::<Vec<_>>();
        for norm in [false, true] {
            let make = || [0,5,9,12,23].map(|seed| {
                let mut v = values(seed);
                if seed == 12 { for x in &mut v { *x = x.abs(); } }
                if seed == 9 || seed == 12 { v[..width].fill(0.0); }
                F32Buffer::from_host(&ctx,&v).unwrap()
            });
            let scratch = F32Buffer::new(&ctx,9).unwrap();
            let a = make();
            let b = make();
            for step in [1, 6, 7, 12, 18] {
                let p = RangerUpdateParams {
                    radam: RAdamUpdateParams { step, gradient_factor:0.125, learning_rate:0.001,
                        decay:if step == 6 {0.0} else {0.002}, min_weight:-0.1, max_weight:0.1,
                        ..Default::default() },
                    lookahead_alpha:0.45, clip_after_lookahead:step != 12, ..Default::default()
                };
                let mut grad = values(step as usize);
                grad[..width].fill(0.0);
                for group in [&a,&b] { group[0].upload(&ctx,&grad).unwrap(); }
                fn state(g: &[F32Buffer;5]) -> RangerDeviceStateMut<'_> { RangerDeviceStateMut {
                    gradients:&g[0], weights:&g[1], momentum:&g[2], velocity:&g[3], slow_params:&g[4] } }
                let scales = norm.then_some((&scratch,width,1.75e-7));
                ranger_update_with_gradient_policy(&ctx,p,state(&a),None,false,false,scales).unwrap();
                ranger_update_with_gradient_policy(&ctx,p,state(&b),None,false,true,scales).unwrap();
                assert!(b[0].download(&ctx).unwrap() == grad);
                for i in 1..5 {
                    let lhs=a[i].download(&ctx).unwrap();
                    let rhs=b[i].download(&ctx).unwrap();
                    for (j,(x,y)) in lhs.iter().zip(&rhs).enumerate() {
                        assert_eq!(x.to_bits(),y.to_bits(),"norm={norm} step={step} buffer={i} idx={j} {x} vs {y}");
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn deferred_l1_norm_matches_separate_updates() {
        let ctx = Context::new(0).unwrap();
        for width in [1024usize,1536,2048,2304,4096] {
            let values = |seed: usize| (0..width*17).map(|i|
                (((i+seed)*131%257) as f32-128.0)/1024.0).collect::<Vec<_>>();
            let make = || [0,5,9,12,23].map(|seed| {
                let mut v = values(seed);
                if seed == 12 { for x in &mut v { *x = x.abs(); } }
                if seed != 5 { v[..width].fill(0.0); }
                F32Buffer::from_host(&ctx,&v).unwrap()
            });
            let scratch = F32Buffer::new(&ctx,17).unwrap();
            let a = make();
            let b = make();
            for step in [1,7,12,18] {
                let p = RangerUpdateParams {
                    radam: RAdamUpdateParams { step, gradient_factor:0.125, learning_rate:0.001,
                        decay:if step == 7 {0.0} else {0.002}, min_weight:-0.1, max_weight:0.1,
                        ..Default::default() },
                    lookahead_alpha:0.45, clip_after_lookahead:step != 12, ..Default::default()
                };
                let rate = if step == 1 { 0.002 } else { 1.75e-7 };
                let mut grad = values(step as usize);
                grad[..width].fill(0.0);
                for group in [&a,&b] { group[0].upload(&ctx,&grad).unwrap(); }
                let state = |i:usize| {
                    let g = if i == 0 { &a } else { &b };
                    RangerDeviceStateMut { gradients:&g[0], weights:&g[1], momentum:&g[2],
                        velocity:&g[3], slow_params:&g[4] }
                };
                sfnn2_threat::regularize_dense(&ctx,&a[1],width,rate).unwrap();
                ranger_update_device_with_half_moments_mode(&ctx,p,state(0),None,false).unwrap();
                ranger_update_with_gradient_policy(&ctx, p, state(1), None, false, false, Some((&scratch,width,rate))).unwrap();
                for i in 0..5 {
                    let lhs=a[i].download(&ctx).unwrap();
                    let rhs=b[i].download(&ctx).unwrap();
                    for (j,(x,y)) in lhs.iter().zip(&rhs).enumerate() {
                        assert_eq!(x.to_bits(),y.to_bits(),"width={width} step={step} buffer={i} idx={j} {x} vs {y}");
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA; experimental packed Threat runner"]
    fn packed_threat_dense_forward_matches_full_ft() {
        let ctx = Context::new(0).unwrap();
        let shape = sfnn2_threat::PackedFtShape { batch: 1, active: 2, width: 4, threat_width: 2,
            piece_rows: 1, ek_rows: 0, shared_piece_rows: 1, threat_factorizer: true, threat_square_factorize: false, fake_quant: false };
        let mut packed = vec![0.0; shape.weight_elements().unwrap()];
        packed[..4].copy_from_slice(&[0.1, 0.05, 0.15, 0.05]);
        packed[4..6].copy_from_slice(&[0.05, 0.1]);
        let piece_shared = 4 + 216720 * 2;
        let threat_shared = piece_shared + 4;
        packed[piece_shared..piece_shared + 4].copy_from_slice(&[0.01, 0.02, 0.03, 0.04]);
        packed[threat_shared..threat_shared + 2].copy_from_slice(&[0.02, 0.03]);
        let mut full = vec![0.0; (1 + 216720) * 4];
        for i in 0..4 { full[i] = packed[i] + packed[piece_shared + i]; }
        full[4] = packed[4] + packed[threat_shared];
        full[6] = packed[5] + packed[threat_shared + 1];
        let bias = [1.2, 0.3, 0.25, 0.2];
        let l1 = [0.01; 64]; let b1 = [0.15; 16]; let l2 = [0.02; 1024];
        let b2 = [0.1; 32]; let l3 = [0.01; 96]; let b3 = [0.0; 1];
        let dense = || InitialWeights { ft: &[], ft_bias: &[], l1: &l1, l1_bias: &b1,
            l2: &l2, l2_bias: &b2, output: &l3, output_bias: &b3 };
        let compact = Runner::new_with_packed_threat(&ctx, shape, 1, &packed, &bias, dense()).unwrap();
        let ordinary = Runner::new(&ctx, 1, 2, 1 + 216720, 4, 1, InitialWeights {
            ft: &full, ft_bias: &bias, ..dense() }).unwrap();
        let batch = || Batch { stm: &[0, 1], nstm: &[0, -1], buckets: &[0], targets: &[0.8], entry_weights: &[1.0] };
        for mode in 0..=2 {
            let actual = compact.forward_impl_mode(&ctx, batch(), mode, false).unwrap();
            let expected = ordinary.forward_impl_mode(&ctx, batch(), mode, false).unwrap();
            assert!((actual[0] - expected[0]).abs() < 1e-6, "mode {mode}: {actual:?} != {expected:?}");
        }
        let b = batch();
        let prepared = compact.prepare_validation(b.stm.to_vec(), b.nstm.to_vec(), b.buckets.to_vec(),
            b.targets.to_vec(), b.entry_weights.to_vec()).unwrap();
        for integer in [false, true, false] {
            assert_eq!(compact.forward_validation(&ctx, &prepared, integer).unwrap(),
                compact.forward(&ctx, batch(), integer).unwrap());
        }
        assert_eq!(compact.forward_validation_pair(&ctx, &prepared).unwrap(),
            (compact.forward(&ctx, batch(), false).unwrap(), compact.forward(&ctx, batch(), true).unwrap()));
        assert!(ordinary.forward_validation(&ctx, &prepared, false).is_err());
        assert!(compact.snapshot(&ctx).is_err());
        assert_eq!(compact.forward_quantized_saturation(&ctx, batch(), 1).unwrap(),
            ordinary.forward_quantized_saturation(&ctx, batch(), 1).unwrap());
        // Validation caches inputs, never the network output. They must
        // remain usable after the packed runner updates its live weights.
        let before = compact.forward_validation(&ctx, &prepared, false).unwrap();
        let params = RangerUpdateParams { radam: RAdamUpdateParams { step: 1, learning_rate: 0.005,
            ..Default::default() }, ..Default::default() };
        assert!(compact.step(&ctx, batch(), params, ScalarLossKind::BceWithLogits, 1.0).unwrap().mean.is_finite());
        let after = compact.forward_validation(&ctx, &prepared, false).unwrap();
        assert_ne!(before, after);
        assert_eq!(after, compact.forward(&ctx, batch(), false).unwrap());
    }

    #[test]
    #[ignore = "requires CUDA; experimental packed Threat runner"]
    fn packed_threat_runner_trains_all_layers() {
        let ctx = Context::new(0).unwrap();
        let shape = sfnn2_threat::PackedFtShape { batch: 1, active: 2, width: 4, threat_width: 2,
            piece_rows: 1, ek_rows: 0, shared_piece_rows: 1, threat_factorizer: true, threat_square_factorize: false, fake_quant: false };
        let mut packed = vec![0.0; shape.weight_elements().unwrap()];
        packed[..4].copy_from_slice(&[0.1, 0.05, 0.15, 0.05]);
        packed[4..6].copy_from_slice(&[0.05, 0.1]);
        let bias = [0.2, 0.3, 0.25, 0.2];
        let l1 = [0.01; 64]; let b1 = [0.15; 16]; let l2 = [0.02; 1024];
        let b2 = [0.1; 32]; let l3 = [0.01; 96]; let b3 = [0.0; 1];
        for (qat, half) in [(false, false), (true, false), (false, true), (true, true)] {
            let init = InitialWeights { ft: &[], ft_bias: &[], l1: &l1, l1_bias: &b1,
                l2: &l2, l2_bias: &b2, output: &l3, output_bias: &b3 };
            let runner = Runner::new_with_packed_threat(&ctx, shape, 1, &packed, &bias, init).unwrap()
                .with_shared_l1(&ctx, &[0.0; 64], &[0.0; 16]).unwrap();
            runner.set_ft_half_gradients(half);
            runner.set_ft_half_moments(&ctx, half).unwrap();
            let batch = || Batch { stm: &[0, 1], nstm: &[0, -1], buckets: &[0], targets: &[0.8], entry_weights: &[1.0] };
            let mut losses = Vec::new();
            for step in 1..=64 {
                let params = RangerUpdateParams { radam: RAdamUpdateParams { step, learning_rate: 0.005, ..Default::default() },
                    lookahead_period: u64::MAX, ..Default::default() };
                losses.push(runner.step_with_qat(&ctx, batch(), params, ScalarLossKind::BceWithLogits, 1.0, qat).unwrap().mean);
            }
            assert!(losses[63] < losses[0], "qat={qat}: {} -> {}", losses[0], losses[63]);
            let state = runner.packed_ft.as_ref().unwrap().borrow().snapshot(&ctx).unwrap();
            assert!(state.weights[..6].iter().zip(&packed[..6]).any(|(a, b)| (a - b).abs() > 1e-7));
            for i in [2, 4, 6] {
                let values = runner.weights[i].download(&ctx).unwrap();
                let before = match i { 2 => l1.as_slice(), 4 => l2.as_slice(), _ => l3.as_slice() };
                assert!(values.iter().zip(before).any(|(a, b)| (a - b).abs() > 1e-7), "qat={qat}, group={i}");
            }
            let (saved_dense, saved_ft) = runner.snapshot_packed(&ctx).unwrap();
            let checkpoint = crate::sfnn2_packed_checkpoint::PackedCheckpoint {
                dense: crate::sfnn2_checkpoint::Checkpoint {
                    shape: crate::sfnn2_checkpoint::Shape { batch: 1, active: 2, rows: 1, width: 4, stacks: 1 },
                    epoch: 1, superbatch: 1, optimizer_step: 64, teacher_cursor: vec![7, 8, 9], snapshot: saved_dense,
                }, ft: saved_ft,
            };
            let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
            let path = std::env::temp_dir().join(format!("bulletou-packed-runner-{}-{nonce}.bin", std::process::id()));
            checkpoint.save_new(&path).unwrap();
            let checkpoint = crate::sfnn2_packed_checkpoint::PackedCheckpoint::load(&path).unwrap();
            std::fs::remove_file(path).unwrap();
            let init = InitialWeights { ft: &[], ft_bias: &[], l1: &l1, l1_bias: &b1,
                l2: &l2, l2_bias: &b2, output: &l3, output_bias: &b3 };
            let restored = Runner::new_with_packed_threat(&ctx, shape, 1, &packed, &bias, init).unwrap()
                .with_shared_l1(&ctx, &[0.0; 64], &[0.0; 16]).unwrap();
            restored.restore_packed(&ctx, &checkpoint.dense.snapshot, &checkpoint.ft).unwrap();
            restored.set_ft_half_gradients(half);
            restored.set_ft_half_moments(&ctx, half).unwrap();
            let params = RangerUpdateParams { radam: RAdamUpdateParams { step: 65, learning_rate: 0.005, ..Default::default() },
                lookahead_period: u64::MAX, ..Default::default() };
            let a = runner.step_with_qat(&ctx, batch(), params, ScalarLossKind::BceWithLogits, 1.0, qat).unwrap();
            let b = restored.step_with_qat(&ctx, batch(), params, ScalarLossKind::BceWithLogits, 1.0, qat).unwrap();
            assert!((a.mean - b.mean).abs() < 1e-7);
            assert_eq!(runner.snapshot_packed(&ctx).unwrap(), restored.snapshot_packed(&ctx).unwrap());
            let before_rejected_step = runner.snapshot_packed(&ctx).unwrap();
            assert!(runner.step_with_qat(&ctx, batch(), params, ScalarLossKind::BceWithLogits, 1.0, qat).is_err());
            assert_eq!(runner.snapshot_packed(&ctx).unwrap(), before_rejected_step);
        }
    }

    #[test]
    #[ignore = "requires CUDA; experimental packed Threat runner"]
    fn packed_threat_pair_adamw_checkpoint_resume() {
        packed_pair_resume(true);
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn packed_threat_pair_ranger_norm_checkpoint_resume() {
        packed_pair_resume(false);
    }

    fn packed_pair_resume(adamw: bool) {
        let ctx = Context::new(0).unwrap();
        let shape = sfnn2_threat::PackedFtShape { batch: 1, active: 2, width: 4, threat_width: 2,
            piece_rows: 1, ek_rows: 0, shared_piece_rows: 1, threat_factorizer: true, threat_square_factorize: false, fake_quant: true };
        let mut packed = vec![0.0; shape.weight_elements().unwrap()];
        packed[..4].copy_from_slice(&[0.1, 0.05, 0.15, 0.05]);
        packed[4..6].copy_from_slice(&[0.05, 0.1]);
        let bias = [0.2, 0.3, 0.25, 0.2];
        let l1 = vec![0.01; 8*64]; let b1 = vec![0.15; 8*16]; let l2 = vec![0.02; 8*1024];
        let b2 = vec![0.1; 8*32]; let l3 = vec![0.01; 8*96]; let b3 = vec![0.0; 8];
        let make = || {
            let init = InitialWeights { ft: &[], ft_bias: &[], l1: &l1, l1_bias: &b1,
                l2: &l2, l2_bias: &b2, output: &l3, output_bias: &b3 };
            Runner::new_with_packed_threat(&ctx, shape, 8, &packed, &bias, init).unwrap()
                .with_shared_l1(&ctx, &[0.0;64], &[0.0;16]).unwrap()
                .with_pair_l1(&ctx, &[0.0;8*64], &[0.0;8*16]).unwrap()
        };
        for half in [false, true] {
            let runner = make();
            runner.set_ft_half_gradients(half);
            runner.set_ft_half_moments(&ctx, half).unwrap();
            let batch = || Batch { stm: &[0, 1], nstm: &[0, -1], buckets: &[3], targets: &[0.8], entry_weights: &[1.0] };
            let lrs = LayerLrMultipliers { ft_bucket: 0.25, threat: 0.5,
                weight_decays: Some(WeightDecayGroups { ft: 0.02, virtual_ft: 0.01, dense: 0.005, factorized: 0.01 }),
                ..Default::default() };
            let mut losses = Vec::new();
            let last = if adamw { 32 } else { 35 };
            for step in 1..=last {
                let params = RangerUpdateParams { radam: RAdamUpdateParams { step, learning_rate: 0.005, ..Default::default() },
                    lookahead_period: if adamw { u64::MAX } else { 6 },
                    norm_loss_strength: if adamw { 0.0 } else { 0.001 }, ..Default::default() };
                losses.push(runner.step_with_qat_lrs_optimizer(&ctx, batch(), params,
                    ScalarLossKind::BceWithLogits, 1.0, true, lrs, adamw).unwrap().mean);
            }
            assert!(losses[31] < losses[0]);
            let (dense, _) = runner.snapshot_packed(&ctx).unwrap();
            assert!(dense.weights[10].iter().any(|&v| v != 0.0));
            assert!(runner.packed_checkpoint(&ctx, 1, 1, 31, vec![7, 8, 9]).is_err());
            let checkpoint = runner.packed_checkpoint(&ctx, 1, 1, last, vec![7, 8, 9]).unwrap();
            let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
            let path = std::env::temp_dir().join(format!("bulletou-packed-pair-{}-{nonce}.bin", std::process::id()));
            checkpoint.save_new(&path).unwrap();
            let checkpoint = crate::sfnn2_packed_checkpoint::PackedCheckpoint::load(&path).unwrap();
            std::fs::remove_file(path).unwrap();
            let restored = make();
            restored.restore_packed_checkpoint(&ctx, &checkpoint).unwrap();
            restored.set_ft_half_gradients(half);
            restored.set_ft_half_moments(&ctx, half).unwrap();
            let params = RangerUpdateParams { radam: RAdamUpdateParams { step: last + 1, learning_rate: 0.005, ..Default::default() },
                lookahead_period: if adamw { u64::MAX } else { 6 },
                    norm_loss_strength: if adamw { 0.0 } else { 0.001 }, ..Default::default() };
            runner.step_with_qat_lrs_optimizer(&ctx, batch(), params, ScalarLossKind::BceWithLogits,
                1.0, true, lrs, adamw).unwrap();
            // Exercise both the original mirrored representation and the
            // compact representation with no host i32 copy.
            let mut compact = batch();
            if !half { compact.stm = &[]; compact.nstm = &[]; }
            unsafe { restored.step_with_qat_lrs_optimizer_packed24(&ctx, compact, params,
                ScalarLossKind::BceWithLogits, 1.0, true, lrs, adamw,
                Some((&[0,0,0,1,0,0], &[0,0,0,255,255,255]))) }.unwrap();
            if !adamw {
                let (_, ft) = runner.snapshot_packed(&ctx).unwrap();
                assert_eq!(ft.optimizer_kind, Some(sfnn2_threat::PackedFtOptimizerKind::Ranger));
                assert_eq!(ft.weights, ft.weight_optimizer.slow_params);
                assert_eq!(ft.bias, ft.bias_optimizer.slow_params);
            }
            assert_eq!(runner.snapshot_packed(&ctx).unwrap(), restored.snapshot_packed(&ctx).unwrap());
        }
    }

    #[test]
    #[ignore = "requires CUDA; experimental packed Threat runner"]
    fn overlap_recycles_inputs_without_intervening_compute_sync() {
        let ctx = Context::new(0).unwrap();
        let shape = sfnn2_threat::PackedFtShape { batch: 1, active: 2, width: 4, threat_width: 4,
            piece_rows: 1, ek_rows: 0, shared_piece_rows: 0, threat_factorizer: false, threat_square_factorize: false, fake_quant: false };
        let mut ft = vec![0.0; shape.weight_elements().unwrap()];
        ft[..8].copy_from_slice(&[0.1, 0.05, 0.15, 0.05, 0.02, 0.03, 0.04, 0.05]);
        let bias = [0.2, 0.3, 0.25, 0.2];
        let l1 = [0.01; 64]; let b1 = [0.15; 16]; let l2 = [0.02; 1024];
        let b2 = [0.1; 32]; let l3 = [0.01; 96]; let b3 = [0.0; 1];
        let init = || InitialWeights { ft: &ft, ft_bias: &bias, l1: &l1, l1_bias: &b1,
            l2: &l2, l2_bias: &b2, output: &l3, output_bias: &b3 };
        let transfer = Context::new(0).unwrap();
        let run = |overlap: bool| {
            let r = Runner::new_with_packed_threat(&ctx, shape, 1, &ft, &bias, init()).unwrap();
            let mut losses = Vec::new();
            let mut pending = false;
            let mut pinned = crate::PinnedBytes::new(&ctx, 12).unwrap();
            for step in 1..=12 {
                let params = RangerUpdateParams { radam: RAdamUpdateParams { step, learning_rate: 0.001,
                    ..Default::default() }, ..Default::default() };
                let targets = [step as f32 / 16.0];
                let entries = [1.0 / step as f32];
                let first = [0, if step%2 == 0 { 1 } else { -1 }];
                let second = [0, if step%3 == 0 { -1 } else { 1 }];
                let batch = Batch { stm: &first, nstm: &second, buckets: &[0],
                    targets: &targets, entry_weights: &entries };
                if overlap {
                    for (dst, src) in pinned.as_mut_slice().chunks_exact_mut(3).zip(first.iter().chain(&second)) {
                        dst.copy_from_slice(&src.to_le_bytes()[..3]);
                    }
                    // Exercise packed-only input and transfer slot reuse on
                    // both sides of a flush, without a synchronous reference
                    // step accidentally draining the compute stream.
                    let input = Batch { stm: &[], nstm: &[], ..batch };
                    let flush = step%6 == 0;
                    let (prev, now) = unsafe { r.step_overlap_packed24(&ctx, &transfer, input, params,
                        ScalarLossKind::BceWithLogits, 1.0, false, LayerLrMultipliers::default(), false,
                        Some(pinned.as_slice().split_at(6)), pending, flush) }.unwrap();
                    pinned.as_mut_slice().fill(0xff);
                    assert_eq!(prev.is_some(), pending);
                    assert_eq!(now.is_some(), flush);
                    losses.extend(prev);
                    losses.extend(now);
                    pending = !flush;
                } else {
                    losses.push(r.step_with_qat_lrs_optimizer(&ctx, batch, params, ScalarLossKind::BceWithLogits,
                        1.0, false, LayerLrMultipliers::default(), false).unwrap().mean);
                }
            }
            (losses, r.snapshot_packed(&ctx).unwrap())
        };
        let (losses, state) = run(false);
        let (overlapped, actual) = run(true);
        assert_eq!(losses, overlapped);
        assert!(state == actual);
    }

    #[test]
    #[ignore = "requires CUDA; experimental packed Threat runner"]
    fn packed_and_full_width_updates_match_without_factorizers() {
        let ctx = Context::new(0).unwrap();
        let shape = sfnn2_threat::PackedFtShape { batch: 1, active: 2, width: 4, threat_width: 4,
            piece_rows: 1, ek_rows: 0, shared_piece_rows: 0, threat_factorizer: false, threat_square_factorize: false, fake_quant: false };
        let mut ft = vec![0.0; shape.weight_elements().unwrap()];
        ft[..8].copy_from_slice(&[0.1, 0.05, 0.15, 0.05, 0.02, 0.03, 0.04, 0.05]);
        let bias = [0.2, 0.3, 0.25, 0.2];
        let l1 = [0.01; 64]; let b1 = [0.15; 16]; let l2 = [0.02; 1024];
        let b2 = [0.1; 32]; let l3 = [0.01; 96]; let b3 = [0.0; 1];
        let init = || InitialWeights { ft: &ft, ft_bias: &bias, l1: &l1, l1_bias: &b1,
            l2: &l2, l2_bias: &b2, output: &l3, output_bias: &b3 };
        let batch = || Batch { stm: &[0, 1], nstm: &[0, -1], buckets: &[0], targets: &[0.8], entry_weights: &[1.0] };
        for (qat, half, adamw) in [(false,false,false), (true,false,true), (false,true,false), (true,true,true)] {
            let packed = Runner::new_with_packed_threat(&ctx, shape, 1, &ft, &bias, init()).unwrap()
                .with_shared_l1(&ctx, &[0.0; 64], &[0.0; 16]).unwrap();
            let compressed = Runner::new_with_packed_threat(&ctx, shape, 1, &ft, &bias, init()).unwrap()
                .with_shared_l1(&ctx, &[0.0; 64], &[0.0; 16]).unwrap();
            let full = Runner::new(&ctx, 1, 2, 216721, 4, 1, init()).unwrap()
                .with_shared_l1(&ctx, &[0.0; 64], &[0.0; 16]).unwrap();
            let padded = Batch { stm: &[0, -1], nstm: &[0, -1], buckets: &[0],
                targets: &[0.8], entry_weights: &[1.0] };
            assert_eq!(compressed.validate_batch(&padded).unwrap(), Some(1));
            assert_eq!(compressed.validate_batch_mode(&padded, true).unwrap(), Some(2));
            let invalid = Batch { stm: &[0, -2], nstm: &[0, -1], buckets: &[0],
                targets: &[0.8], entry_weights: &[1.0] };
            assert!(compressed.validate_batch(&invalid).is_err());
            let invalid_bucket = Batch { stm: &[0, -1], nstm: &[0, -1], buckets: &[1],
                targets: &[0.8], entry_weights: &[1.0] };
            assert!(compressed.validate_batch_mode(&invalid_bucket, true).is_err());
            let invalid_shape = Batch { stm: &[0], nstm: &[0, -1], buckets: &[0],
                targets: &[0.8], entry_weights: &[1.0] };
            assert!(compressed.validate_batch_mode(&invalid_shape, true).is_err());
            if !qat && !half && !adamw {
                let reference = Runner::new_with_packed_threat(&ctx, shape, 1, &ft, &bias, init()).unwrap()
                    .with_shared_l1(&ctx, &[0.0; 64], &[0.0; 16]).unwrap();
                let trusted = Runner::new_with_packed_threat(&ctx, shape, 1, &ft, &bias, init()).unwrap()
                    .with_shared_l1(&ctx, &[0.0; 64], &[0.0; 16]).unwrap();
                let p = RangerUpdateParams { radam: RAdamUpdateParams { step: 1, learning_rate: 0.001, ..Default::default() },
                    lookahead_period: u64::MAX, ..Default::default() };
                let padded_batch = || Batch { stm: &[0, -1], nstm: &[0, -1], buckets: &[0],
                    targets: &[0.8], entry_weights: &[1.0] };
                let expected = reference.step_with_qat_lrs_optimizer(&ctx, padded_batch(), p,
                    ScalarLossKind::BceWithLogits, 1.0, false, LayerLrMultipliers::default(), false).unwrap();
                let actual = unsafe { trusted.step_with_qat_lrs_optimizer_packed24(&ctx, padded_batch(), p,
                    ScalarLossKind::BceWithLogits, 1.0, false, LayerLrMultipliers::default(), false,
                    Some((&[0,0,0,255,255,255], &[0,0,0,255,255,255]))) }.unwrap();
                assert_eq!(actual.mean, expected.mean);
                let state = reference.snapshot_packed(&ctx).unwrap();
                assert_eq!(trusted.snapshot_packed(&ctx).unwrap(), state);
                let trimmed = Runner::new_with_packed_threat(&ctx, shape, 1, &ft, &bias, init()).unwrap()
                    .with_shared_l1(&ctx, &[0.0; 64], &[0.0; 16]).unwrap();
                let transfer = Context::new(0).unwrap();
                let (_, loss) = unsafe { trimmed.step_overlap_packed24(&ctx, &transfer, padded_batch(), p,
                    ScalarLossKind::BceWithLogits, 1.0, false, LayerLrMultipliers::default(), false,
                    Some((&[0,0,0], &[0,0,0])), false, true) }.unwrap();
                assert_eq!(loss, Some(expected.mean));
                assert_eq!(trimmed.snapshot_packed(&ctx).unwrap(), state);
            }
            for runner in [&packed, &compressed, &full] {
                runner.set_ft_half_gradients(half);
                runner.set_ft_half_moments(&ctx, half).unwrap();
            }
            let transfer = Context::new(0).unwrap();
            let mut pending = None;
            let mut pinned = crate::PinnedBytes::new(&ctx, 12).unwrap();
            for step in 1..=3 {
                // Changing labels and weights makes one-batch lag observable.
                let targets = [step as f32 * 0.2];
                let entries = [1.0 / step as f32];
                let current = || Batch { targets: &targets, entry_weights: &entries, ..batch() };
                let params = RangerUpdateParams { radam: RAdamUpdateParams { step, learning_rate: 0.001, ..Default::default() },
                    lookahead_period: u64::MAX, ..Default::default() };
                let a = packed.step_with_qat_lrs_optimizer(&ctx, current(), params, ScalarLossKind::BceWithLogits,
                    1.0, qat, LayerLrMultipliers::default(), adamw).unwrap();
                let wire = [0, 0, 0, 1, 0, 0, 0, 0, 0, 255, 255, 255];
                pinned.as_mut_slice().copy_from_slice(&wire);
                let bytes = if step == 1 { &wire[..] } else { pinned.as_slice() };
                let (prev, now) = unsafe { compressed.step_overlap_packed24(&ctx, &transfer, current(), params,
                    ScalarLossKind::BceWithLogits, 1.0, qat, LayerLrMultipliers::default(), adamw,
                    Some(bytes.split_at(6)), step > 1, step == 3) }.unwrap();
                // Recycle the host storage immediately, even with a pending loss.
                pinned.as_mut_slice().fill(0xff);
                let b = full.step_with_qat_lrs_optimizer(&ctx, current(), params, ScalarLossKind::BceWithLogits,
                    1.0, qat, LayerLrMultipliers::default(), adamw).unwrap();
                assert!((a.mean-b.mean).abs() < 1e-7);
                assert_eq!(prev, pending);
                if step == 3 {
                    assert_eq!(now, Some(a.mean));
                } else {
                    assert!(now.is_none());
                    pending = Some(a.mean);
                }
            }
            let (dense, packed_ft) = packed.snapshot_packed(&ctx).unwrap();
            assert_eq!((dense.clone(), packed_ft.clone()), compressed.snapshot_packed(&ctx).unwrap());
            let checkpoint = compressed.packed_checkpoint(&ctx, 1, 1, 3, vec![]).unwrap();
            let resumed = Runner::new_with_packed_threat(&ctx, shape, 1, &ft, &bias, init()).unwrap()
                .with_shared_l1(&ctx, &[0.0; 64], &[0.0; 16]).unwrap();
            resumed.restore_packed_checkpoint(&ctx, &checkpoint).unwrap();
            resumed.set_ft_half_gradients(half);
            resumed.set_ft_half_moments(&ctx, half).unwrap();
            let params = RangerUpdateParams { radam: RAdamUpdateParams { step: 4, learning_rate: 0.001, ..Default::default() },
                lookahead_period: u64::MAX, ..Default::default() };
            for current in [&compressed, &resumed] {
                unsafe { current.step_with_qat_lrs_optimizer_packed24(&ctx, batch(), params,
                    ScalarLossKind::BceWithLogits, 1.0, qat, LayerLrMultipliers::default(), adamw,
                    Some((&[0,0,0,1,0,0], &[0,0,0,255,255,255]))) }.unwrap();
            }
            assert_eq!(compressed.snapshot_packed(&ctx).unwrap(), resumed.snapshot_packed(&ctx).unwrap());
            let full_state = full.snapshot(&ctx).unwrap();
            for (a,b) in packed_ft.weights.iter().zip(&full_state.weights[0]) {
                assert!((a-b).abs() < 1e-7, "FT mismatch qat={qat} half={half} adamw={adamw}");
            }
            for (a,b) in packed_ft.bias.iter().zip(&full_state.weights[1]) { assert!((a-b).abs() < 1e-7); }
            for i in 2..8 {
                for (a,b) in dense.weights[i].iter().zip(&full_state.weights[i]) { assert!((a-b).abs() < 1e-7); }
            }
        }
    }
    #[test]
    fn float_ft_cache_fallback_and_qat_transition() {
        let ctx=Context::new(0).unwrap();
        let (batch,width,base,rows)=(1024,4,73_305,73_306);
        let ft=vec![0.01;rows*width]; let ft_bias=vec![0.25;width];
        let mut runner=Runner::new_with_factorizer(&ctx,batch,1,rows,width,1,InitialWeights {
            ft:&ft,ft_bias:&ft_bias,l1:&vec![0.01;16*width],l1_bias:&[0.1;16],
            l2:&[0.02;1024],l2_bias:&[0.1;32],output:&[0.01;96],output_bias:&[0.0],
        },Some(sfnn2_ft::Factorizer {base,virtual_rows:1,alpha:0.5})).unwrap();
        runner.transpose_ft=true;
        let ids=vec![0;batch]; let buckets=vec![0;batch]; let targets=vec![0.8;batch]; let entries=vec![1.0;batch];
        let run=|qat:bool,step| {
            let p=RangerUpdateParams { radam:RAdamUpdateParams {step,learning_rate:0.001,..Default::default()},
                lookahead_period:u64::MAX,..Default::default() };
            runner.step_with_qat(&ctx,Batch {stm:&ids,nstm:&ids,buckets:&buckets,targets:&targets,entry_weights:&entries},
                p,ScalarLossKind::BceWithLogits,1.0,qat).unwrap();
        };
        runner.float_ft_cache_unavailable.set(true);
        run(false,1);
        assert!(runner.float_ft_cache.borrow().is_none(),"allocation fallback must use recomputation");
        *runner.float_ft_cache.borrow_mut()=Some(F32Buffer::new(&ctx,2*batch*width).unwrap());
        run(true,2);
        assert!(runner.float_ft_cache.borrow().is_none(),"QAT transition must release float cache");
        assert!(!runner.float_ft_cache_unavailable.get());
    }
    #[test]
    fn unquantized_transpose_training_matches_sample_major() {
        let ctx = Context::new(0).unwrap();
        let width = 1024;
        let ft: Vec<f32> = (0..4*width).map(|i| ((i % 17) as f32 - 8.0) / 1000.0).collect();
        let bias = vec![0.25; width]; let l1 = vec![0.01; 16*width]; let b1 = vec![0.1; 16];
        let l2 = vec![0.02; 1024]; let b2 = vec![0.1; 32]; let out = vec![0.01; 96]; let b3 = [0.0];
        let create = || Runner::new_with_factorizer(&ctx, 8, 2, 4, width, 1, InitialWeights {
            ft: &ft, ft_bias: &bias, l1: &l1, l1_bias: &b1, l2: &l2, l2_bias: &b2,
            output: &out, output_bias: &b3,
        }, Some(sfnn2_ft::Factorizer { base: 3, virtual_rows: 1, alpha: 0.5 })).unwrap();
        let reference = create(); let mut transposed = create(); transposed.transpose_ft = true;
        let stm: Vec<i32> = (0..16).map(|i| (i % 3) as i32).collect();
        let nstm: Vec<i32> = (0..16).map(|i| ((i + 1) % 3) as i32).collect();
        let run = |runner: &Runner| {
            let params = RangerUpdateParams { radam: RAdamUpdateParams { step: 1, learning_rate: 0.001, ..Default::default() },
                lookahead_period: u64::MAX, ..Default::default() };
            runner.step_with_qat(&ctx, Batch { stm: &stm, nstm: &nstm, buckets: &[0; 8], targets: &[0.8; 8], entry_weights: &[1.0; 8] },
                params, ScalarLossKind::BceWithLogits, 1.0, false).unwrap().mean
        };
        let (a, b) = (run(&reference), run(&transposed));
        assert!((a-b).abs() < 1e-6, "loss: {a} != {b}");
        for (group, (a,b)) in reference.snapshot(&ctx).unwrap().weights.iter().zip(transposed.snapshot(&ctx).unwrap().weights.iter()).enumerate() {
            for (i, (x,y)) in a.iter().zip(b).enumerate() {
                assert!((x-y).abs() < 1e-5, "group={group} i={i}: {x} != {y}");
            }
        }
    }
    #[test]
    fn fused_transpose_training_matches_reference() {
        let run = |fused: bool| {
            let mut command=std::process::Command::new(std::env::current_exe().unwrap());
            command.args(["--exact","sfnn2_runner::tests::fused_transpose_training_fixture","--ignored","--nocapture"]);
            command.env_remove("BULLETOU_SFNN2_FT_FORWARD_REFERENCE");
            if fused {
                command.env("BULLETOU_SFNN2_FT_FUSED_TRANSPOSE","1");
                command.env_remove("BULLETOU_SFNN2_FT_FUSED_TRANSPOSE_REFERENCE");
            } else {
                command.env_remove("BULLETOU_SFNN2_FT_FUSED_TRANSPOSE");
                command.env("BULLETOU_SFNN2_FT_FUSED_TRANSPOSE_REFERENCE","1");
            }
            let result=command.output().unwrap();
            assert!(result.status.success(),"{}",String::from_utf8_lossy(&result.stderr));
            let text=String::from_utf8(result.stdout).unwrap();
            text.lines().find_map(|line|line.split_once("TRAIN_BITS:").map(|(_,bits)|bits.to_owned())).unwrap()
        };
        assert_eq!(run(false),run(true));
    }
    #[test]
    #[ignore = "fixture invoked by fused_transpose_training_matches_reference"]
    fn fused_transpose_training_fixture() {
        let ctx=Context::new(0).unwrap(); let width=128;
        let ft:Vec<f32>=(0..4*width).map(|i|((i%13) as f32-6.0)/256.0).collect();
        let bias=vec![0.25;width]; let l1=vec![0.01;16*width]; let b1=vec![0.1;16];
        let l2=vec![0.02;1024]; let b2=vec![0.1;32]; let out=vec![0.01;96]; let b3=[0.0];
        let mut bits=Vec::new();
        for half in [false,true] {
            let mut runner=Runner::new_with_factorizer(&ctx,1,2,4,width,1,InitialWeights {
                ft:&ft,ft_bias:&bias,l1:&l1,l1_bias:&b1,l2:&l2,l2_bias:&b2,output:&out,output_bias:&b3,
            },Some(sfnn2_ft::Factorizer {base:3,virtual_rows:1,alpha:0.5})).unwrap();
            runner.transpose_ft=true; runner.set_ft_half_moments(&ctx,half).unwrap(); runner.set_ft_half_gradients(half);
            for step in 1..=2 {
                let params=RangerUpdateParams {radam:RAdamUpdateParams {step,learning_rate:0.001,..Default::default()},
                    lookahead_period:u64::MAX,..Default::default()};
                let batch=Batch {stm:&[0,1],nstm:&[1,2],buckets:&[0],targets:&[0.8],entry_weights:&[1.0]};
                bits.push(runner.step_with_qat(&ctx,batch,params,ScalarLossKind::BceWithLogits,1.0,true).unwrap().mean.to_bits());
            }
            let snap=runner.snapshot(&ctx).unwrap();
            for group in snap.weights { bits.extend(group.into_iter().map(f32::to_bits)); }
            for state in snap.optimizer { for group in [state.momentum,state.velocity,state.slow_params] {
                bits.extend(group.into_iter().map(f32::to_bits));
            }}
        }
        println!("TRAIN_BITS:{}",bits.iter().map(|v|format!("{v:08x}")).collect::<String>());
    }
    #[test]
    fn parallel_loss_sum_handles_irregular_batches_and_nonfinite_values() {
        let ctx = Context::new(0).unwrap();
        for n in [1, 255, 257, 65536, 131073] {
            let values: Vec<f32> = (0..n).map(|i| (i % 101) as f32 / 100.0).collect();
            let input = F32Buffer::from_host(&ctx, &values).unwrap();
            let sum = F32Buffer::new(&ctx, 1).unwrap();
            let mean = F32Buffer::new(&ctx, 1).unwrap();
            check(unsafe { bulletou_sfnn2_loss_sum(ctx.as_ptr(), input.as_ptr(), sum.as_ptr(), mean.as_ptr(), n) }).unwrap();
            let expected: f64 = values.iter().map(|&x| x as f64).sum();
            let actual = sum.download(&ctx).unwrap()[0] as f64;
            assert!((actual - expected).abs() < 0.00001 * (1.0 + expected), "n={n} actual={actual} expected={expected}");
            assert!((mean.download(&ctx).unwrap()[0] as f64 - expected / n as f64).abs() < 0.00001);
        }
        let input = F32Buffer::from_host(&ctx, &[1.0, f32::NAN, 2.0]).unwrap();
        let sum = F32Buffer::new(&ctx, 1).unwrap();
        let mean = F32Buffer::new(&ctx, 1).unwrap();
        check(unsafe { bulletou_sfnn2_loss_sum(ctx.as_ptr(), input.as_ptr(), sum.as_ptr(), mean.as_ptr(), 3) }).unwrap();
        assert!(sum.download(&ctx).unwrap()[0].is_nan());
        assert!(mean.download(&ctx).unwrap()[0].is_nan());
    }
    #[test]
    fn fake_quant_validation_matches_training_forward_with_out_of_range_ft() {
        let ctx=Context::new(0).unwrap();
        let runner=Runner::new(&ctx,1,1,1,4,1,InitialWeights {
            ft:&[0.65,0.12,0.7,0.2],ft_bias:&[0.05;4],l1:&[0.15;64],l1_bias:&[0.02;16],
            l2:&[0.03;1024],l2_bias:&[0.04;32],output:&[0.1;96],output_bias:&[0.0],
        }).unwrap();
        let batch=|| Batch { stm:&[0],nstm:&[0],buckets:&[0],targets:&[0.8],entry_weights:&[1.0] };
        let y=runner.forward_fake_quant(&ctx,batch()).unwrap()[0];
        let exact=runner.forward(&ctx,batch(),true).unwrap()[0];
        assert!((y-exact).abs()>1e-5,"fixture should exercise FT overflow");
        let p=RangerUpdateParams { radam:RAdamUpdateParams { learning_rate:0.0,..Default::default() },
            lookahead_period:u64::MAX,..Default::default() };
        let loss=runner.step_with_qat(&ctx,batch(),p,ScalarLossKind::BceWithLogits,1.0,true).unwrap().mean;
        let expected=y.max(0.0)-(y*0.8)+(-y.abs()).exp().ln_1p();
        assert!((loss-expected).abs()<1e-6,"{loss} != {expected}");
    }
    #[test]
    fn hand4_k8_pair_checkpoint_resume_fp32_and_fp16() {
        let ctx = Context::new(0).unwrap();
        let stacks = 2048; let width = 4;
        let ft = vec![0.1; 2 * width]; let ft_bias = vec![0.2; width];
        let l1 = vec![0.01; stacks * 16 * width]; let l1_bias = vec![0.15; stacks * 16];
        let l2 = vec![0.02; stacks * 1024]; let l2_bias = vec![0.1; stacks * 32];
        let output = vec![0.01; stacks * 96]; let output_bias = vec![0.0; stacks];
        let create = || Runner::new(&ctx, 2, 1, 2, width, stacks, InitialWeights {
            ft: &ft, ft_bias: &ft_bias, l1: &l1, l1_bias: &l1_bias,
            l2: &l2, l2_bias: &l2_bias, output: &output, output_bias: &output_bias,
        }).unwrap().with_shared_l1(&ctx, &[0.02; 64], &[0.01; 16]).unwrap()
            .with_pair_l1(&ctx, &vec![0.01; 828 * 64], &vec![0.01; 828 * 16]).unwrap();
        let batch = || Batch { stm: &[0, 1], nstm: &[1, 0], buckets: &[0, 2047], targets: &[0.8, 0.7], entry_weights: &[1.0; 2] };
        for half in [false, true] {
            let original = create();
            original.set_ft_half_moments(&ctx, half).unwrap();
            original.set_ft_half_gradients(half);
            let step = |r: &Runner, n| {
                let p = RangerUpdateParams { radam: RAdamUpdateParams { step:n, learning_rate:0.01, ..Default::default() },
                    lookahead_period:u64::MAX, ..Default::default() };
                r.step_with_qat_lrs_optimizer(&ctx, batch(), p, ScalarLossKind::BceWithLogits,
                    1.0, true, LayerLrMultipliers::default(), true).unwrap();
            };
            step(&original, 1);
            let saved = original.snapshot(&ctx).unwrap();
            let ckpt = crate::sfnn2_checkpoint::Checkpoint { shape: crate::sfnn2_checkpoint::Shape {
                batch: 2, active: 1, rows: 2, width, stacks }, epoch:1, superbatch:1,
                optimizer_step:1, teacher_cursor:vec![], snapshot:saved.clone() };
            let path=std::env::temp_dir().join(format!("sfnn2-hand4-k8-{}-{half}.bin",std::process::id()));
            ckpt.save_new(&path).unwrap();
            let loaded=crate::sfnn2_checkpoint::Checkpoint::load(&path).unwrap();
            std::fs::remove_file(path).unwrap();
            assert_eq!(loaded.snapshot,saved);
            let resumed=create(); resumed.restore(&ctx,&loaded.snapshot).unwrap();
            resumed.set_ft_half_moments(&ctx,half).unwrap(); resumed.set_ft_half_gradients(half);
            step(&original,2); step(&resumed,2);
            for (a,b) in original.snapshot(&ctx).unwrap().weights.iter().zip(resumed.snapshot(&ctx).unwrap().weights) {
                for (&x,y) in a.iter().zip(b) { assert!((x-y).abs()<1e-6); }
            }
        }
    }

    #[test]
    fn k8_pair_updates_and_snapshot_resume_in_both_optimizer_precisions() {
        let ctx = Context::new(0).unwrap();
        let stacks = 512; let width = 4;
        let ft = vec![0.1; 2 * width]; let ft_bias = vec![0.2; width];
        let l1 = vec![0.01; stacks * 16 * width]; let l1_bias = vec![0.15; stacks * 16];
        let l2 = vec![0.02; stacks * 1024]; let l2_bias = vec![0.1; stacks * 32];
        let output = vec![0.01; stacks * 96]; let output_bias = vec![0.0; stacks];
        let create = || Runner::new(&ctx, 2, 1, 2, width, stacks, InitialWeights {
            ft: &ft, ft_bias: &ft_bias, l1: &l1, l1_bias: &l1_bias,
            l2: &l2, l2_bias: &l2_bias, output: &output, output_bias: &output_bias,
        }).unwrap().with_shared_l1(&ctx, &[0.02; 64], &[0.01; 16]).unwrap()
            .with_pair_l1(&ctx, &vec![0.01; 536 * 64], &vec![0.01; 536 * 16]).unwrap();
        let batch = || Batch { stm: &[0, 1], nstm: &[1, 0], buckets: &[0, 511], targets: &[0.8, 0.7], entry_weights: &[1.0; 2] };
        for half in [false, true] {
            let continuous = create();
            continuous.set_ft_half_moments(&ctx, half).unwrap();
            continuous.set_ft_half_gradients(half);
            let step = |runner: &Runner, n| {
                let p = RangerUpdateParams { radam: RAdamUpdateParams { step: n, learning_rate: 0.01, ..Default::default() },
                    lookahead_period: u64::MAX, ..Default::default() };
                runner.step_with_qat_lrs_optimizer(&ctx, batch(), p, ScalarLossKind::BceWithLogits,
                    1.0, true, LayerLrMultipliers::default(), true).unwrap();
            };
            step(&continuous, 1);
            let saved = continuous.snapshot(&ctx).unwrap();
            assert!(saved.weights[10].iter().any(|&v| v != 0.01));
            let checkpoint = crate::sfnn2_checkpoint::Checkpoint {
                shape: crate::sfnn2_checkpoint::Shape { batch: 2, active: 1, rows: 2, width, stacks },
                epoch: 1, superbatch: 1, optimizer_step: 1, teacher_cursor: vec![], snapshot: saved.clone(),
            };
            let path = std::env::temp_dir().join(format!("sfnn2-k8-{}-{half}.bin", std::process::id()));
            checkpoint.save_new(&path).unwrap();
            let loaded = crate::sfnn2_checkpoint::Checkpoint::load(&path).unwrap();
            std::fs::remove_file(path).unwrap();
            assert_eq!(loaded.snapshot, saved);
            let resumed = create();
            resumed.restore(&ctx, &loaded.snapshot).unwrap();
            resumed.set_ft_half_moments(&ctx, half).unwrap();
            resumed.set_ft_half_gradients(half);
            step(&continuous, 2); step(&resumed, 2);
            for (left, right) in continuous.snapshot(&ctx).unwrap().weights.iter().zip(resumed.snapshot(&ctx).unwrap().weights) {
                for (&x, y) in left.iter().zip(right) { assert!((x-y).abs() < 1e-6); }
            }
        }
    }

    #[test]
    fn saturation_counts_64_unit_layout_and_partial_batch() {
        let ctx=Context::new(0).unwrap(); let width=4; let positions=2; let h2=64;
        let ft=F32Buffer::from_host(&ctx,&vec![f32::from_bits(0); 3*width/2]).unwrap();
        let mut host=vec![0.0;3*(49+3*h2)];
        host[48+h2+63]=1.0; host[(49+3*h2)+48+2*h2+63]=1.0;
        host[2*(49+3*h2)+48+h2+63]=1.0; // batch padding must not be counted
        let dense=F32Buffer::from_host(&ctx,&host).unwrap(); let result=F32Buffer::new(&ctx,10).unwrap();
        check(unsafe {bulletou_sfnn2_saturation_counts(ctx.as_ptr(),ft.as_ptr(),dense.as_ptr(),result.as_ptr(),positions,width,h2)}).unwrap();
        let words=result.download(&ctx).unwrap();
        let count=|i:usize| u64::from(words[2*i].to_bits()) | (u64::from(words[2*i+1].to_bits())<<32);
        assert_eq!((count(3),count(4)),(1,1));
    }
    #[test]
    #[ignore = "CUDA packed Threat transpose comparison"]
    fn packed_k4_h2_64_transpose_matches_original_updates() {
        let ctx=Context::new(0).unwrap();
        let shape=sfnn2_threat::PackedFtShape {batch:2,active:4,width:4,threat_width:2,piece_rows:1,ek_rows:0,shared_piece_rows:1,threat_factorizer:true,threat_square_factorize: false, fake_quant:false};
        let ft=vec![0.01;shape.weight_elements().unwrap()]; let bias=vec![0.2;4];
        let l1=vec![0.01;16*16*4]; let b1=vec![0.1;16*16]; let l2=vec![0.02;16*32*64];
        let b2=vec![0.1;16*64]; let out=vec![0.01;16*160]; let b3=vec![0.0;16];
        let create=|| Runner::new_with_packed_threat(&ctx,shape,16,&ft,&bias,InitialWeights {ft:&[],ft_bias:&[],l1:&l1,l1_bias:&b1,l2:&l2,l2_bias:&b2,output:&out,output_bias:&b3}).unwrap()
            .with_shared_l1(&ctx,&[0.0;64],&[0.0;16]).unwrap().with_pair_l1(&ctx,&[0.0;512],&[0.0;128]).unwrap();
        let batch=|| Batch {stm:&[0,1,0,-1],nstm:&[0,-1,0,1],buckets:&[0,15],targets:&[0.8,0.7],entry_weights:&[1.0;2]};
        let full_batch=|| Batch {stm:&[0,1,-1,-1,0,-1,-1,-1],nstm:&[0,-1,-1,-1,0,1,-1,-1],buckets:&[0,15],targets:&[0.8,0.7],entry_weights:&[1.0;2]};
        for (qat,half) in [(false,false),(true,false),(false,true),(true,true)] {
            let base=create(); let mut transposed=create(); transposed.transpose_ft=true;
            base.set_ft_half_moments(&ctx,half).unwrap(); base.set_ft_half_gradients(half);
            transposed.set_ft_half_moments(&ctx,half).unwrap(); transposed.set_ft_half_gradients(half);
            let params=RangerUpdateParams {radam:RAdamUpdateParams {step:1,learning_rate:0.001,..Default::default()},lookahead_period:u64::MAX,..Default::default()};
            base.step_with_qat_lrs_optimizer(&ctx,full_batch(),params,ScalarLossKind::BceWithLogits,1.0,qat,LayerLrMultipliers::default(),true).unwrap();
            transposed.step_with_qat_lrs_optimizer(&ctx,batch(),params,ScalarLossKind::BceWithLogits,1.0,qat,LayerLrMultipliers::default(),true).unwrap();
            let (a,fa)=base.snapshot_packed(&ctx).unwrap(); let (b,fb)=transposed.snapshot_packed(&ctx).unwrap();
            for (x,y) in a.weights.iter().zip(&b.weights) { for (&x,&y) in x.iter().zip(y) {assert!((x-y).abs()<1e-6,"qat={qat}: {x} != {y}");} }
            for (&x,&y) in fa.weights.iter().zip(&fb.weights) {assert!((x-y).abs()<1e-6,"qat={qat}");}
        }
    }

    #[test]
    fn k4_h2_64_pair_training_snapshot_resume() {
        let ctx=Context::new(0).unwrap();
        let (ft,bias,l1,b1,l2,b2,out,b3)=(vec![0.1;8],vec![0.2;4],vec![0.01;16*16*4],vec![0.1;16*16],
            vec![0.02;16*32*64],vec![0.1;16*64],vec![0.01;16*160],vec![0.0;16]);
        let create=|| Runner::new(&ctx,2,1,2,4,16,InitialWeights { ft:&ft,ft_bias:&bias,l1:&l1,l1_bias:&b1,
            l2:&l2,l2_bias:&b2,output:&out,output_bias:&b3 }).unwrap()
            .with_shared_l1(&ctx,&[0.0;64],&[0.0;16]).unwrap()
            .with_pair_l1(&ctx,&[0.0;512],&[0.0;128]).unwrap();
        let batch=|| Batch {stm:&[0,1],nstm:&[1,0],buckets:&[0,15],targets:&[0.8,0.7],entry_weights:&[1.0;2]};
        for half in [false,true] {
            let first=create(); first.set_ft_half_moments(&ctx,half).unwrap(); first.set_ft_half_gradients(half);
            let step=|r:&Runner,n| { let p=RangerUpdateParams { radam:RAdamUpdateParams {step:n,learning_rate:0.001,..Default::default()},lookahead_period:u64::MAX,..Default::default() };
                r.step_with_qat_lrs_optimizer(&ctx,batch(),p,ScalarLossKind::BceWithLogits,1.0,true,LayerLrMultipliers::default(),true).unwrap(); };
            step(&first,1);
            let snap=first.snapshot(&ctx).unwrap();
            assert!(snap.weights[4].iter().zip(&l2).any(|(a,b)| (a-b).abs()>1e-7));
            let ckpt=crate::sfnn2_checkpoint::Checkpoint {shape:crate::sfnn2_checkpoint::Shape {batch:2,active:1,rows:2,width:4,stacks:16},epoch:1,superbatch:1,optimizer_step:1,teacher_cursor:vec![],snapshot:snap};
            let mut bytes=Vec::new(); ckpt.write_to(&mut bytes).unwrap();
            let loaded=crate::sfnn2_checkpoint::Checkpoint::read_from(&bytes[..]).unwrap();
            let resumed=create(); resumed.restore(&ctx,&loaded.snapshot).unwrap(); resumed.set_ft_half_moments(&ctx,half).unwrap(); resumed.set_ft_half_gradients(half);
            step(&first,2); step(&resumed,2);
            for (a,b) in first.snapshot(&ctx).unwrap().weights.iter().zip(resumed.snapshot(&ctx).unwrap().weights) {
                for (&a,b) in a.iter().zip(b) { assert!((a-b).abs()<1e-6); }
            }
            let (_,s)=resumed.forward_quantized_saturation(&ctx,batch(),2).unwrap();
            assert!(s.l2_upper<=128 && s.l2_square_upper<=128);
        }
    }

    #[test]
    fn bounded_l1_components_preserve_legacy_and_saturate_only_quantized_sum() {
        let ctx = Context::new(0).unwrap();
        for pair in [false, true] {
            let runner = Runner::new(&ctx, 2, 1, 2, 4, 8, InitialWeights {
                ft: &[0.1; 8], ft_bias: &[0.2; 4], l1: &[0.75; 512], l1_bias: &[0.; 128],
                l2: &[0.02; 8192], l2_bias: &[0.1; 256], output: &[0.01; 768], output_bias: &[0.; 8],
            }).unwrap().with_shared_l1(&ctx, &[0.75; 64], &[0.; 16]).unwrap();
            let runner = if pair {
                runner.with_pair_l1(&ctx, &[0.25; 512], &[0.; 128]).unwrap()
            } else { runner };
            let batch = || Batch { stm: &[0,1], nstm: &[1,0], buckets: &[0,7],
                targets: &[0.8,0.7], entry_weights: &[1.;2] };
            let mut legacy = runner.snapshot(&ctx).unwrap();
            for (i, v) in [(2, 249.5), (8, -249.0)] {
                for j in (0..legacy.weights[i].len()).step_by(64) {
                    legacy.weights[i][j] = v;
                    legacy.optimizer[i].slow_params[j] = v;
                }
            }
            runner.restore(&ctx, &legacy).unwrap();
            let restored = runner.snapshot(&ctx).unwrap();
            let expected = if pair { 0.75 } else { 0.5 };
            assert_eq!(restored.weights[2][0], expected);
            assert_eq!(restored.optimizer[2].slow_params[0], expected);
            assert_eq!(restored.weights[8][0], 0.);
            assert_eq!(restored.weights[8][1], 0.75);
            if pair { assert_eq!(restored.weights[10][0], 0.); }
            runner.forward_fake_quant(&ctx, batch()).unwrap();
            let packed = runner.quant_l1.download(&ctx).unwrap();
            assert_eq!(packed[0].to_ne_bytes()[1], 127);
            // At zero LR the old clip would have moved the residual despite no update.
            let mut params = RangerUpdateParams::default();
            params.radam.learning_rate = 0.;
            params.radam.step = 1;
            runner.step_with_qat(&ctx, batch(), params, ScalarLossKind::BceWithLogits, 1., true).unwrap();
            assert_eq!(runner.download_weights(&ctx).unwrap()[2][1], 0.75);
            for i in [2, 8, 10].into_iter().filter(|&i| i < runner.weights.len()) {
                runner.weights[i].fill(&ctx, 3.).unwrap();
            }
            params.radam.step = 2;
            runner.step_with_qat(&ctx, batch(), params, ScalarLossKind::BceWithLogits, 1., false).unwrap();
            let bounded = runner.snapshot(&ctx).unwrap();
            for i in [2, 8, 10].into_iter().filter(|&i| i < runner.weights.len()) {
                assert!(bounded.weights[i].iter().all(|&x| x == 127./128.), "group {i}");
            }
            runner.restore(&ctx, &bounded).unwrap();
            assert_eq!(bounded, runner.snapshot(&ctx).unwrap());
        }
    }

    #[test]
    fn pair_l1_updates_and_resumes_with_fp32_and_fp16_ft_moments() {
        let ctx = Context::new(0).unwrap();
        let ft = [0.1; 8]; let ft_bias = [0.2; 4];
        let l1 = [0.01; 512]; let l1_bias = [0.15; 128];
        let l2 = [0.02; 8192]; let l2_bias = [0.1; 256];
        let output = [0.01; 768]; let output_bias = [0.0; 8];
        let create = || Runner::new(&ctx, 2, 1, 2, 4, 8, InitialWeights {
            ft: &ft, ft_bias: &ft_bias, l1: &l1, l1_bias: &l1_bias,
            l2: &l2, l2_bias: &l2_bias, output: &output, output_bias: &output_bias,
        }).unwrap().with_shared_l1(&ctx, &[0.02;64], &[0.01;16]).unwrap()
            .with_pair_l1(&ctx, &[0.01;512], &[0.01;128]).unwrap();
        let batch = || Batch { stm: &[0,1], nstm: &[1,0], buckets: &[0,7], targets: &[0.8,0.7], entry_weights: &[1.0;2] };
        // Force a fresh fold on one runner and exercise both QAT transitions,
        // validation and restore on the other, including two consecutive steps
        // per mode that actually reuse the clipped weights.
        let cached = create();
        let fresh = create();
        let initial = cached.snapshot(&ctx).unwrap();
        for (i,qat) in [true,true,false,false,true,true,true,true].into_iter().enumerate() {
            if i == 5 {
                cached.forward(&ctx, batch(), true).unwrap();
                assert_eq!(cached.prepared_pair_qat.get(),None);
            }
            if i == 6 {
                cached.restore(&ctx,&initial).unwrap();
                fresh.restore(&ctx,&initial).unwrap();
                assert_eq!(cached.prepared_pair_qat.get(),None);
            }
            fresh.prepared_pair_qat.set(None);
            // Include shared and pair axes. No dense gradient should depend
            // on a previous optimizer clearing the buffer.
            for grad in &fresh.gradients[2..] { grad.fill(&ctx,123.).unwrap(); }
            for runner in [&cached,&fresh] {
                let p = RangerUpdateParams { radam: RAdamUpdateParams { step:i as u64+1, learning_rate:0.01,
                    ..Default::default() }, ..Default::default() };
                runner.step_with_qat_lrs_optimizer(&ctx,batch(),p,ScalarLossKind::BceWithLogits,1.0,qat,
                    LayerLrMultipliers::default(),false).unwrap();
                assert_eq!(runner.prepared_pair_qat.get(),Some(qat));
            }
            assert_eq!(cached.snapshot(&ctx).unwrap(),fresh.snapshot(&ctx).unwrap());
        }
        for (half, adamw) in [(false,false), (true,false), (false,true), (true,true)] {
            let continuous=create(); continuous.set_ft_half_moments(&ctx,half).unwrap();
            let step = |r: &Runner, n| {
                let p=RangerUpdateParams { radam: RAdamUpdateParams { step:n, learning_rate:0.01, ..Default::default() },
                    lookahead_period:u64::MAX, ..Default::default() };
                r.step_with_qat_lrs_optimizer(&ctx,batch(),p,ScalarLossKind::BceWithLogits,1.0,true,
                    LayerLrMultipliers::default(),adamw).unwrap();
            };
            for n in 1..=3 { step(&continuous,n); }
            let saved=continuous.snapshot(&ctx).unwrap();
            assert!(saved.weights[10].iter().any(|&v| v != 0.01));
            assert!(saved.optimizer[10].momentum.iter().any(|&v| v != 0.0));
            let checkpoint=crate::sfnn2_checkpoint::Checkpoint {
                shape:crate::sfnn2_checkpoint::Shape { batch:2,active:1,rows:2,width:4,stacks:8 },
                epoch:1,superbatch:1,optimizer_step:3,teacher_cursor:vec![],snapshot:saved.clone(),
            };
            let path=std::env::temp_dir().join(format!("sfnn2-pair-{}-{half}.bin",std::process::id()));
            checkpoint.save_new(&path).unwrap();
            let loaded=crate::sfnn2_checkpoint::Checkpoint::load(&path).unwrap();
            std::fs::remove_file(path).unwrap();
            assert_eq!(loaded.snapshot,saved);
            let resumed=create(); resumed.restore(&ctx,&loaded.snapshot).unwrap(); resumed.set_ft_half_moments(&ctx,half).unwrap();
            for n in 4..=6 { step(&continuous,n); step(&resumed,n); }
            for (left,right) in continuous.snapshot(&ctx).unwrap().weights.iter().zip(resumed.snapshot(&ctx).unwrap().weights) {
                for (&x,y) in left.iter().zip(right) { assert!((x-y).abs()<1e-6); }
            }
        }
    }
    #[test]
    fn adamw_snapshot_resume_matches_continuous_updates() {
        let ctx = Context::new(0).unwrap();
        let ft = [0.1; 8]; let ft_bias = [0.2; 4];
        let l1 = [0.01; 64]; let l1_bias = [0.15; 16];
        let l2 = [0.02; 1024]; let l2_bias = [0.1; 32];
        let output = [0.01; 96]; let output_bias = [0.0];
        let create = || Runner::new(&ctx, 1, 1, 2, 4, 1, InitialWeights {
            ft: &ft, ft_bias: &ft_bias, l1: &l1, l1_bias: &l1_bias,
            l2: &l2, l2_bias: &l2_bias, output: &output, output_bias: &output_bias,
        }).unwrap().with_shared_l1(&ctx, &[0.02; 64], &[0.01; 16]).unwrap();
        let batch = || Batch { stm: &[0], nstm: &[1], buckets: &[0], targets: &[0.8], entry_weights: &[1.0] };
        for half in [false, true] {
            let continuous = create();
            continuous.set_ft_half_moments(&ctx, half).unwrap();
            let step = |runner: &Runner, n| {
                let p = RangerUpdateParams { radam: RAdamUpdateParams { step: n, learning_rate: 0.001,
                    decay: 0.02, ..Default::default() }, lookahead_period: u64::MAX, ..Default::default() };
                runner.step_with_qat_lrs_optimizer(&ctx, batch(), p, ScalarLossKind::BceWithLogits,
                    1.0, true, LayerLrMultipliers::default(), true).unwrap();
            };
            for n in 1..=3 { step(&continuous, n); }
            let saved = continuous.snapshot(&ctx).unwrap();
            let resumed = create();
            resumed.restore(&ctx, &saved).unwrap();
            resumed.set_ft_half_moments(&ctx, half).unwrap();
            for n in 4..=6 { step(&continuous, n); step(&resumed, n); }
            let a = continuous.snapshot(&ctx).unwrap();
            let b = resumed.snapshot(&ctx).unwrap();
            for (group, (x, y)) in a.weights.iter().zip(&b.weights).enumerate() {
                for (index, (&x, &y)) in x.iter().zip(y).enumerate() {
                    assert!((x-y).abs() < 1e-6, "half={half} group={group} index={index}: {x} != {y}");
                }
            }
        }
    }
    #[test]
    fn transposed_qat_update_matches_original_without_extra_ft_buffer() {
        let ctx = Context::new(0).unwrap();
        let ft = vec![0.03; 16]; let ft_bias = vec![0.2; 4];
        let l1 = vec![0.02; 128]; let l1_bias = vec![0.1; 32];
        let l2 = vec![0.01; 2048]; let l2_bias = vec![0.1; 64];
        let output = vec![0.02; 192]; let output_bias = vec![0.0; 2];
        let create = || Runner::new(&ctx, 33, 2, 4, 4, 2, InitialWeights {
            ft: &ft, ft_bias: &ft_bias, l1: &l1, l1_bias: &l1_bias, l2: &l2, l2_bias: &l2_bias,
            output: &output, output_bias: &output_bias,
        }).unwrap().with_shared_l1(&ctx, &[0.01;64], &[0.01;16]).unwrap();
        let mut ordinary = create(); ordinary.transpose_ft = false;
        let mut transposed = create(); transposed.transpose_ft = true;
        let stm: Vec<i32> = (0..66).map(|i| (i % 4) as i32).collect();
        let nstm: Vec<i32> = (0..66).map(|i| ((i + 1) % 4) as i32).collect();
        let buckets: Vec<i32> = (0..33).map(|i| (i % 2) as i32).collect();
        let targets: Vec<f32> = (0..33).map(|i| if i % 3 == 0 { 0.2 } else { 0.8 }).collect();
        let weights = [1.0;33];
        let batch = || Batch { stm: &stm, nstm: &nstm, buckets: &buckets, targets: &targets, entry_weights: &weights };
        let params = RangerUpdateParams { radam: RAdamUpdateParams { learning_rate: 0.001, step: 1, ..Default::default() },
            lookahead_period: u64::MAX, ..Default::default() };
        let a = ordinary.step_with_qat(&ctx, batch(), params, ScalarLossKind::BceWithLogits, 1.0, true).unwrap();
        let b = transposed.step_with_qat(&ctx, batch(), params, ScalarLossKind::BceWithLogits, 1.0, true).unwrap();
        assert!((a.mean - b.mean).abs() < 1e-7);
        let a = ordinary.snapshot(&ctx).unwrap(); let b = transposed.snapshot(&ctx).unwrap();
        for (group, (left, right)) in a.weights.iter().zip(&b.weights).enumerate() {
            for (i, (x, y)) in left.iter().zip(right).enumerate() {
                assert!((x-y).abs() < 1e-6, "group={group} index={i}: {x} != {y}");
            }
        }
    }
    #[test]
    fn quantized_saturation_counts_real_positions_and_matches_forward() {
        let ctx = Context::new(0).unwrap();
        let mut b1 = vec![0.0; 16]; b1[0] = 2.0; b1[1] = -2.0;
        let mut b2 = vec![0.0; 32]; b2[0] = 2.0; b2[1] = -2.0;
        let runner = Runner::new(&ctx, 2, 1, 1, 4, 1, InitialWeights {
            ft: &[0.0; 4], ft_bias: &[1.0, 0.0, 1.0, 0.0],
            l1: &[0.0; 64], l1_bias: &b1, l2: &[0.0; 1024], l2_bias: &b2,
            output: &[0.0; 96], output_bias: &[0.0],
        }).unwrap();
        let batch = || Batch { stm: &[0, -1], nstm: &[0, -1], buckets: &[0, 0],
            targets: &[0.5, 0.5], entry_weights: &[1.0, 0.0] };
        let expected = runner.forward(&ctx, batch(), true).unwrap();
        let (actual, stats) = runner.forward_quantized_saturation(&ctx, batch(), 1).unwrap();
        assert_eq!(actual, expected);
        assert_eq!(stats, SaturationCounts { positions: 1, ft_upper: 4, l1_upper: 1,
            l1_square_upper: 2, l2_upper: 1, l2_square_upper: 2 });
        assert!(runner.forward_quantized_saturation(&ctx, batch(), 0).is_err());
        assert!(runner.forward_quantized_saturation(&ctx, batch(), 3).is_err());
    }
    #[test]
    fn saturation_gpu_reduction_matches_host_for_multiple_blocks() {
        let ctx = Context::new(0).unwrap();
        let positions = 513usize; let width = 4usize;
        let words: Vec<u32> = (0..positions * width / 2).map(|i| {
            let mut word = 0u32;
            for j in 0..4 { word |= (if (i * 7 + j) % 11 == 0 { 255 } else { 17 }) << (j * 8); }
            word
        }).collect();
        let ft = F32Buffer::from_host(&ctx, &words.iter().map(|v| f32::from_bits(*v)).collect::<Vec<_>>()).unwrap();
        let dense_host: Vec<f32> = (0..positions * 145).map(|i| if i % 7 == 0 { 127.0 / 128.0 } else { 0.25 }).collect();
        let dense = F32Buffer::from_host(&ctx, &dense_host).unwrap();
        let result = F32Buffer::new(&ctx, 10).unwrap();
        check(unsafe { bulletou_sfnn2_saturation_counts(ctx.as_ptr(), ft.as_ptr(), dense.as_ptr(),
            result.as_ptr(), positions, width, 32) }).unwrap();
        let actual = result.download(&ctx).unwrap();
        let values: Vec<u64> = (0..5).map(|i| u64::from(actual[2*i].to_bits()) | (u64::from(actual[2*i+1].to_bits()) << 32)).collect();
        let mut expected = [0u64; 5];
        expected[0] = words.iter().flat_map(|v| v.to_le_bytes()).filter(|&b| b == 255).count() as u64;
        for sample in dense_host.chunks_exact(145) {
            for (k, (start, len)) in [(32,16), (16,16), (112,32), (80,32)].into_iter().enumerate() {
                expected[k+1] += sample[start..start+len].iter().filter(|&&v| v >= 127.0 / 128.0).count() as u64;
            }
        }
        assert_eq!(values, expected);
    }
    #[test]
    #[ignore = "GPU timing: allocates about 200 MiB; no training"]
    fn saturation_reduction_timing() {
        let ctx = Context::new(0).unwrap();
        let positions = 65_536usize; let width = 1024usize;
        let ft = F32Buffer::from_host(&ctx, &vec![f32::from_bits(0xff01ff02); positions * width / 2]).unwrap();
        let dense = F32Buffer::from_host(&ctx, &vec![0.25; positions * 145]).unwrap();
        let result = F32Buffer::new(&ctx, 10).unwrap();
        let started = std::time::Instant::now();
        let host_ft = ft.download(&ctx).unwrap(); let host_dense = dense.download(&ctx).unwrap();
        let host_ft_count: usize = host_ft.iter().flat_map(|v| v.to_bits().to_le_bytes()).filter(|&v| v == 255).count();
        let mut host_dense_counts = [0usize; 4];
        for sample in host_dense.chunks_exact(145) {
            for (k, (start, len)) in [(32,16), (16,16), (112,32), (80,32)].into_iter().enumerate() {
                host_dense_counts[k] += sample[start..start+len].iter().filter(|&&v| v >= 127.0 / 128.0).count();
            }
        }
        let host_time = started.elapsed();
        check(unsafe { bulletou_sfnn2_saturation_counts(ctx.as_ptr(), ft.as_ptr(), dense.as_ptr(),
            result.as_ptr(), positions, width, 32) }).unwrap();
        result.download(&ctx).unwrap(); // Warm up the kernel.
        let started = std::time::Instant::now();
        check(unsafe { bulletou_sfnn2_saturation_counts(ctx.as_ptr(), ft.as_ptr(), dense.as_ptr(),
            result.as_ptr(), positions, width, 32) }).unwrap();
        let words = result.download(&ctx).unwrap();
        let gpu_time = started.elapsed();
        let count = |i: usize| u64::from(words[i*2].to_bits()) | (u64::from(words[i*2+1].to_bits()) << 32);
        assert_eq!(count(0), host_ft_count as u64);
        for i in 0..4 { assert_eq!(count(i+1), host_dense_counts[i] as u64); }
        println!("SFNNv20 saturation 65536 positions: host={host_time:?} gpu={gpu_time:?}");
    }
    #[test]
    fn half_ft_moments_toggle_and_restore_continue_training() {
        let ctx = Context::new(0).unwrap();
        let ft = vec![0.1, 0.05, 0.15, 0.05, 0.2, 0.1, 0.05, 0.1, 0.01, -0.02, 0.01, -0.02];
        let ft_bias = vec![0.2, 0.3, 0.25, 0.2];
        let l1 = vec![0.01; 64]; let l1_bias = vec![0.15; 16];
        let l2 = vec![0.02; 1024]; let l2_bias = vec![0.1; 32];
        let output = vec![0.01; 96]; let output_bias = vec![0.0];
        let runner = Runner::new_with_factorizer(&ctx, 1, 2, 3, 4, 1, InitialWeights {
            ft: &ft, ft_bias: &ft_bias, l1: &l1, l1_bias: &l1_bias, l2: &l2,
            l2_bias: &l2_bias, output: &output, output_bias: &output_bias,
        }, Some(sfnn2_ft::Factorizer { base: 2, virtual_rows: 1, alpha: 0.5 })).unwrap()
            .with_shared_l1(&ctx, &[0.02; 64], &[0.01; 16]).unwrap();
        let batch = || Batch { stm: &[0, 1], nstm: &[1, -1], buckets: &[0], targets: &[0.8], entry_weights: &[1.0] };
        let mut p = RangerUpdateParams { radam: RAdamUpdateParams { learning_rate: 0.001, step: 1, ..Default::default() },
            lookahead_period: u64::MAX, ..Default::default() };
        runner.step_with_qat(&ctx, batch(), p, ScalarLossKind::BceWithLogits, 1.0, true).unwrap();
        let fp32 = runner.snapshot(&ctx).unwrap();
        runner.set_ft_half_moments(&ctx, true).unwrap();
        assert!(runner.optimizer[0].borrow().momentum.is_empty());
        assert!(runner.optimizer[0].borrow().velocity.is_empty());
        runner.set_ft_half_gradients(true);
        for step in 2..=6 {
            p.radam.step = step;
            runner.step_with_qat(&ctx, batch(), p, ScalarLossKind::BceWithLogits, 1.0, true).unwrap();
        }
        let saved = runner.snapshot(&ctx).unwrap();
        assert!(runner.optimizer[0].borrow().momentum.is_empty());
        assert!(runner.optimizer[0].borrow().velocity.is_empty());
        {
            let half = runner.ft_half_moments.borrow();
            let half = half.as_ref().unwrap();
            let m = F32Buffer::new(&ctx, 5).unwrap(); let v = F32Buffer::new(&ctx, 5).unwrap();
            half.decode_range(&ctx, &m, &v, 3, 5).unwrap();
            assert_eq!(m.download(&ctx).unwrap(), saved.optimizer[0].momentum[3..8]);
            assert_eq!(v.download(&ctx).unwrap(), saved.optimizer[0].velocity[3..8]);
            assert!(half.decode_range(&ctx, &m, &v, ft.len()-1, 2).is_err());
        }
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("bulletou-sfnn2-half-moments-{}-{nonce}.bin", std::process::id()));
        let checkpoint = crate::sfnn2_checkpoint::Checkpoint {
            shape: crate::sfnn2_checkpoint::Shape { batch: 1, active: 2, rows: 3, width: 4, stacks: 1 },
            epoch: 1, superbatch: 1, optimizer_step: 6, teacher_cursor: vec![1, 2, 3], snapshot: saved.clone(),
        };
        checkpoint.save_new(&path).unwrap();
        let loaded = crate::sfnn2_checkpoint::Checkpoint::load(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(loaded.snapshot, saved);
        assert_ne!(saved.weights[0], fp32.weights[0]);
        assert!(saved.optimizer[0].momentum.iter().any(|&x| x != 0.0));
        let mut invalid = saved.clone(); invalid.optimizer[0].momentum[0] = f32::NAN;
        assert!(runner.restore(&ctx, &invalid).is_err());
        assert_eq!(runner.snapshot(&ctx).unwrap(), saved);
        p.radam.step = 7;
        runner.step_with_qat(&ctx, batch(), p, ScalarLossKind::BceWithLogits, 1.0, true).unwrap();
        let expected = runner.snapshot(&ctx).unwrap();
        runner.restore(&ctx, &loaded.snapshot).unwrap();
        runner.step_with_qat(&ctx, batch(), p, ScalarLossKind::BceWithLogits, 1.0, true).unwrap();
        assert_eq!(runner.snapshot(&ctx).unwrap(), expected);
        runner.set_ft_half_moments(&ctx, false).unwrap();
        assert_eq!(runner.optimizer[0].borrow().momentum.len(), ft.len());
        assert_eq!(runner.optimizer[0].borrow().velocity.len(), ft.len());
        runner.set_ft_half_gradients(false);
        assert_eq!(runner.snapshot(&ctx).unwrap(), expected);
        p.radam.step = 8;
        runner.step_with_qat(&ctx, batch(), p, ScalarLossKind::BceWithLogits, 1.0, true).unwrap();
        let after_fp32 = runner.snapshot(&ctx).unwrap();
        runner.set_ft_half_moments(&ctx, true).unwrap();
        assert_eq!(runner.snapshot(&ctx).unwrap().weights, after_fp32.weights);
        assert_eq!(runner.take_ft_half_moment_counts(&ctx).unwrap()[1], 0);
        let before_sgd = runner.snapshot(&ctx).unwrap();
        let mut sgd = p; sgd.sgd_momentum = Some(0.9);
        assert!(runner.step_with_qat(&ctx, batch(), sgd, ScalarLossKind::BceWithLogits, 1.0, true).is_err());
        assert_eq!(runner.snapshot(&ctx).unwrap(), before_sgd);
        runner.set_ft_half_moments(&ctx, false).unwrap();
        let mut overflowing = runner.snapshot(&ctx).unwrap();
        overflowing.optimizer[0].momentum[0] = 1.0;
        runner.restore(&ctx, &overflowing).unwrap();
        runner.set_ft_half_moments(&ctx, true).unwrap();
        runner.set_ft_half_moments(&ctx, false).unwrap();
        assert!(runner.take_ft_half_moment_counts(&ctx).unwrap()[0] >= 1);
        assert_eq!(runner.take_ft_half_moment_counts(&ctx).unwrap(), [0, 0]);
        assert!(runner.snapshot(&ctx).unwrap().optimizer[0].momentum[0] < 1.0);
    }
    #[test]
    fn runner_trains_and_rejects_invalid_batch_without_updating() {
        train_and_resume(false, false);
    }

    #[test]
    fn qat_runner_trains_and_resumes() {
        train_and_resume(true, false);
    }

    #[test]
    fn shared_l1_qat_trains_and_resumes() {
        train_and_resume(true, true);
    }

    #[test]
    fn shared_l1_float_trains_and_resumes() {
        train_and_resume(false, true);
    }

    #[test]
    fn layer_lr_multipliers_scale_updates_including_shared_and_bias() {
        let ctx = Context::new(0).unwrap();
        let ft = vec![0.1, 0.05, 0.15, 0.05, 0.2, 0.1, 0.05, 0.1];
        let ft_bias = vec![0.2, 0.3, 0.25, 0.2];
        let l1 = vec![0.01; 64];
        let mut l1_bias = vec![0.15; 16];
        l1_bias[14] = 0.2; l1_bias[15] = 0.1;
        let l2 = vec![0.02; 1024];
        let l2_bias = vec![0.1; 32];
        let output = vec![0.01; 96];
        let output_bias = vec![0.0];
        let runner = Runner::new(&ctx, 1, 2, 2, 4, 1, InitialWeights {
            ft: &ft, ft_bias: &ft_bias, l1: &l1, l1_bias: &l1_bias,
            l2: &l2, l2_bias: &l2_bias, output: &output, output_bias: &output_bias,
        }).unwrap().with_shared_l1(&ctx, &[0.02; 64], &[0.01; 16]).unwrap();
        let batch = || Batch { stm: &[0, 1], nstm: &[1, -1], buckets: &[0], targets: &[0.8], entry_weights: &[1.0] };
        let p = RangerUpdateParams { radam: RAdamUpdateParams { learning_rate: 0.05, ..Default::default() },
            lookahead_period: u64::MAX, ..Default::default() };
        let original = runner.snapshot(&ctx).unwrap();
        runner.step_with_qat(&ctx, batch(), p, ScalarLossKind::BceWithLogits, 1.0, false).unwrap();
        let baseline = runner.snapshot(&ctx).unwrap();
        runner.restore(&ctx, &original).unwrap();
        let lrs = LayerLrMultipliers { ft: 0.5, l1: 0.25, l2: 0.4, l2_bias: 0.5, output: 0.75, ..Default::default() };
        runner.step_with_qat_and_lrs(&ctx, batch(), p, ScalarLossKind::BceWithLogits, 1.0, false, lrs).unwrap();
        let scaled = runner.snapshot(&ctx).unwrap();
        for (group, factor) in [(0, 0.5), (1, 0.5), (2, 0.25), (3, 0.25), (4, 0.4), (5, 0.2),
            (6, 0.75), (7, 0.75), (8, 0.25), (9, 0.25)] {
            let mut changed = 0;
            for ((&a, &b), &c) in original.weights[group].iter().zip(&baseline.weights[group]).zip(&scaled.weights[group]) {
                let delta = b - a;
                if delta.abs() > 1e-8 {
                    changed += 1;
                    assert!(((c - a) - factor * delta).abs() < 1e-7, "group {group}: {a} {b} {c}");
                }
            }
            assert!(changed > 0, "no observable update in group {group}");
        }
        let before = runner.snapshot(&ctx).unwrap();
        let invalid = LayerLrMultipliers { l2_bias: f32::NAN, ..lrs };
        assert!(runner.step_with_qat_and_lrs(&ctx, batch(), p, ScalarLossKind::BceWithLogits, 1.0, false, invalid).is_err());
        assert_eq!(runner.snapshot(&ctx).unwrap(), before);
    }

    #[test]
    fn factorized_ft_bucket_lr_scales_only_physical_weights() {
        let ctx = Context::new(0).unwrap();
        for half in [false, true] {
            for adamw in [false, true] {
                let ft = vec![0.10, 0.05, 0.15, 0.05, 0.20, 0.10, 0.05, 0.10, 0.03, 0.02, 0.04, 0.03];
                let mut l1_bias = vec![0.15; 16]; l1_bias[14] = 0.2; l1_bias[15] = 0.1;
                let runner = Runner::new_with_factorizer(&ctx, 1, 2, 3, 4, 1, InitialWeights {
                    ft: &ft, ft_bias: &[0.2, 0.3, 0.25, 0.2], l1: &[0.01; 64], l1_bias: &l1_bias,
                    l2: &[0.02; 1024], l2_bias: &[0.1; 32], output: &[0.01; 96], output_bias: &[0.0],
                }, Some(sfnn2_ft::Factorizer { base: 2, virtual_rows: 1, alpha: 1.0 })).unwrap();
                runner.set_ft_half_moments(&ctx, half).unwrap();
                let batch = || Batch { stm: &[0, 1], nstm: &[1, -1], buckets: &[0], targets: &[0.8], entry_weights: &[1.0] };
                let p = RangerUpdateParams { radam: RAdamUpdateParams { learning_rate: 0.05, ..Default::default() },
                    lookahead_period: u64::MAX, ..Default::default() };
                let before = runner.snapshot(&ctx).unwrap();
                runner.step_with_qat_lrs_optimizer(&ctx, batch(), p, ScalarLossKind::BceWithLogits,
                    1.0, false, LayerLrMultipliers::default(), adamw).unwrap();
                let reference = runner.snapshot(&ctx).unwrap();
                runner.restore(&ctx, &before).unwrap();
                runner.step_with_qat_lrs_optimizer(&ctx, batch(), p, ScalarLossKind::BceWithLogits,
                    1.0, false, LayerLrMultipliers { ft_bucket: 0.25, ..Default::default() }, adamw).unwrap();
                let actual = runner.snapshot(&ctx).unwrap();
                let mut changed = 0;
                for i in 0..8 {
                    let delta = reference.weights[0][i] - before.weights[0][i];
                    if delta.abs() > 1e-8 { changed += 1; }
                    assert!((actual.weights[0][i] - before.weights[0][i] - 0.25*delta).abs() < 1e-7);
                }
                assert!(changed > 0);
                assert_eq!(&actual.weights[0][8..], &reference.weights[0][8..]);
                assert_eq!(actual.weights[1], reference.weights[1]);
            }
        }
    }

    #[test]
    fn grouped_weight_decay_matches_adamw_for_ft_dense_factorizer_and_bias() {
        let ctx = Context::new(0).unwrap();
        for half in [false, true] {
            let ft = vec![0.1; 12];
            let runner = Runner::new_with_factorizer(&ctx, 1, 2, 3, 4, 1, InitialWeights {
                ft: &ft, ft_bias: &[0.2; 4], l1: &[0.01; 64], l1_bias: &[0.15; 16],
                l2: &[0.02; 1024], l2_bias: &[0.1; 32], output: &[0.01; 96], output_bias: &[0.1],
            }, Some(sfnn2_ft::Factorizer { base: 2, virtual_rows: 1, alpha: 1.0 })).unwrap()
                .with_shared_l1(&ctx, &[0.02; 64], &[0.01; 16]).unwrap();
            runner.set_ft_half_moments(&ctx, half).unwrap();
            let batch = || Batch { stm: &[0,1], nstm: &[1,-1], buckets: &[0], targets: &[0.8], entry_weights: &[1.0] };
            let p = RangerUpdateParams { radam: RAdamUpdateParams { learning_rate: 0.05, ..Default::default() }, lookahead_period: u64::MAX, ..Default::default() };
            let before = runner.snapshot(&ctx).unwrap();
            runner.step_with_qat_lrs_optimizer(&ctx, batch(), p, ScalarLossKind::BceWithLogits, 1.0, false, LayerLrMultipliers::default(), true).unwrap();
            let reference = runner.snapshot(&ctx).unwrap(); runner.restore(&ctx, &before).unwrap();
            let d = WeightDecayGroups { ft: 0.02, virtual_ft: 0.04, dense: 0.06, factorized: 0.08 };
            runner.step_with_qat_lrs_optimizer(&ctx, batch(), p, ScalarLossKind::BceWithLogits, 1.0, false,
                LayerLrMultipliers { weight_decays: Some(d), ..Default::default() }, true).unwrap();
            let actual = runner.snapshot(&ctx).unwrap();
            for (group, index, decay) in [(0, 0, d.ft), (0, 8, d.virtual_ft), (1, 0, 0.0), (2, 0, d.dense),
                (3, 0, 0.0), (4, 0, d.dense), (5, 0, 0.0), (6, 0, d.dense), (7, 0, 0.0),
                (8, 0, d.factorized), (9, 0, 0.0)] {
                let expected = p.radam.learning_rate * decay * before.weights[group][index];
                let actual_decay = reference.weights[group][index] - actual.weights[group][index];
                assert!((actual_decay - expected).abs() < 1e-6, "half={half} group={group}: {actual_decay} vs {expected}");
            }
        }
    }

    #[test]
    fn cyf_ft_learning_rates_apply_to_correct_feature_ranges() {
        let ctx = Context::new(0).unwrap();
        let base = 291_321usize;
        let rows = base + 1_629;
        let ft = vec![0.02; rows * 4];
        let mut l1_bias = vec![0.15; 16]; l1_bias[14] = 0.2; l1_bias[15] = 0.1;
        for half in [false, true] {
            let runner = Runner::new_with_factorizer(&ctx, 1, 3, rows, 4, 1, InitialWeights {
                ft: &ft, ft_bias: &[0.2, 0.3, 0.25, 0.2], l1: &[0.01; 64], l1_bias: &l1_bias,
                l2: &[0.02; 1024], l2_bias: &[0.1; 32], output: &[0.01; 96], output_bias: &[0.0],
            }, Some(sfnn2_ft::Factorizer { base, virtual_rows: 1_629, alpha: 1.0 })).unwrap();
            runner.set_ft_half_moments(&ctx, half).unwrap();
            let batch = || Batch { stm: &[0, 73_305, 290_025], nstm: &[1, 73_306, 290_026],
                buckets: &[0], targets: &[0.8], entry_weights: &[1.0] };
            let p = RangerUpdateParams { radam: RAdamUpdateParams { learning_rate: 0.05, ..Default::default() },
                lookahead_period: u64::MAX, ..Default::default() };
            let before = runner.snapshot(&ctx).unwrap();
            runner.step_with_qat_lrs_optimizer(&ctx, batch(), p, ScalarLossKind::BceWithLogits,
                1.0, false, LayerLrMultipliers::default(), false).unwrap();
            let reference = runner.snapshot(&ctx).unwrap();
            runner.restore(&ctx, &before).unwrap();
            runner.step_with_qat_lrs_optimizer(&ctx, batch(), p, ScalarLossKind::BceWithLogits,
                1.0, false, LayerLrMultipliers { ft_bucket: 0.25, threat: 0.5, ..Default::default() }, false).unwrap();
            let actual = runner.snapshot(&ctx).unwrap();
            for (row, ratio) in [(0,0.25), (73_305,0.5), (290_025,1.0), (base,1.0)] {
                let mut changed = false;
                for i in row*4..row*4+4 {
                    let delta = reference.weights[0][i] - before.weights[0][i];
                    changed |= delta.abs() > 1e-8;
                    assert!((actual.weights[0][i] - before.weights[0][i] - ratio*delta).abs() < 1e-7,
                        "half={half} row={row} offset={i}");
                }
                assert!(changed, "half={half} row={row} did not update");
            }
            assert_eq!(actual.weights[1], reference.weights[1]);
        }
    }

    #[test]
    fn full_bce_update_follows_numerical_gradient_in_each_layer() {
        let ctx = Context::new(0).unwrap();
        let ft = vec![0.10, 0.05, 0.15, 0.05, 0.20, 0.10, 0.05, 0.10, 0.03, 0.02, 0.04, 0.03];
        let ft_bias = vec![0.2, 0.3, 0.25, 0.2];
        let l1 = vec![0.01; 64];
        let mut l1_bias = vec![0.15; 16]; l1_bias[14] = 0.2; l1_bias[15] = 0.1;
        let l2 = vec![0.02; 1024]; let l2_bias = vec![0.1; 32];
        let output = vec![0.01; 96]; let output_bias = vec![0.0];
        let factorizer = sfnn2_ft::Factorizer { base: 2, virtual_rows: 1, alpha: 0.5 };
        let runner = Runner::new_with_factorizer(&ctx, 1, 2, 3, 4, 1, InitialWeights {
            ft: &ft, ft_bias: &ft_bias, l1: &l1, l1_bias: &l1_bias,
            l2: &l2, l2_bias: &l2_bias, output: &output, output_bias: &output_bias,
        }, Some(factorizer)).unwrap().with_shared_l1(&ctx, &[0.02; 64], &[0.01; 16]).unwrap();
        let batch = || Batch { stm: &[0, 1], nstm: &[1, -1], buckets: &[0], targets: &[0.8], entry_weights: &[1.0] };
        let original = runner.snapshot(&ctx).unwrap();
        let lr = 0.05f32;
        let scale = 600.0f32 / 340.0;
        let params = RangerUpdateParams { radam: RAdamUpdateParams { learning_rate: lr, ..Default::default() },
            lookahead_period: u64::MAX, ..Default::default() };
        runner.step_with_qat(&ctx, batch(), params, ScalarLossKind::BceWithLogits, scale, false).unwrap();
        let updated = runner.snapshot(&ctx).unwrap();
        let eps = 0.02f32;
        for group in 0..original.weights.len() {
            let index = (0..original.weights[group].len()).max_by(|&a, &b| {
                let diff = |i: usize| (updated.weights[group][i] - original.weights[group][i]).abs();
                diff(a).total_cmp(&diff(b))
            }).unwrap();
            let analytic = (original.weights[group][index] - updated.weights[group][index]) / lr;
            assert!(analytic.abs() > 1e-7, "group {group} has no observable update");
            let eval = |delta: f32| {
                let mut state = original.clone(); state.weights[group][index] += delta;
                runner.restore(&ctx, &state).unwrap();
                let y = runner.forward(&ctx, batch(), false).unwrap()[0] as f64 * f64::from(scale);
                (1.0 + y.exp()).ln() - 0.8 * y
            };
            let numeric = (eval(eps) - eval(-eps)) / (2.0 * f64::from(eps));
            assert!((f64::from(analytic) - numeric).abs() < 2e-5 + 0.03 * numeric.abs(),
                "group {group}, index {index}: analytic={analytic}, numerical={numeric}");
        }
    }

    #[test]
    fn factorized_runner_updates_both_rows_and_clips_only_effective_ft() {
        train_factorized_and_resume(false);
    }

    #[test]
    fn both_factorizers_update_and_resume() {
        train_factorized_and_resume(true);
    }

    fn train_factorized_and_resume(shared: bool) {
        let ctx = Context::new(0).unwrap();
        let ft = vec![0.6, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.2, 0.05, 0.04, 0.03];
        let ft_bias = vec![0.1; 4];
        let l1 = vec![0.01; 64];
        let mut l1_bias = vec![0.15; 16];
        l1_bias[14] = 0.2;
        l1_bias[15] = 0.1;
        let l2 = vec![0.02; 1024];
        let l2_bias = vec![0.1; 32];
        let output = vec![0.01; 96];
        let output_bias = vec![0.0];
        let f = sfnn2_ft::Factorizer { base: 2, virtual_rows: 1, alpha: 0.5 };
        let runner = Runner::new_with_factorizer(
            &ctx,
            1,
            2,
            3,
            4,
            1,
            InitialWeights {
                ft: &ft,
                ft_bias: &ft_bias,
                l1: &l1,
                l1_bias: &l1_bias,
                l2: &l2,
                l2_bias: &l2_bias,
                output: &output,
                output_bias: &output_bias,
            },
            Some(f),
        )
        .unwrap();
        let runner = if shared { runner.with_shared_l1(&ctx, &[0.01; 64], &[0.01; 16]).unwrap() } else { runner };
        let batch = || Batch { stm: &[0, 1], nstm: &[1, -1], buckets: &[0], targets: &[0.8], entry_weights: &[1.0] };
        let before = runner.snapshot(&ctx).unwrap();
        runner
            .step_with_qat(&ctx, batch(), RangerUpdateParams::default(), ScalarLossKind::BceWithLogits, 1.0, true)
            .unwrap();
        let after = runner.snapshot(&ctx).unwrap();
        assert!(after.weights[0][..8].iter().zip(&before.weights[0][..8]).any(|(a, b)| a != b));
        assert!(after.weights[0][8..].iter().zip(&before.weights[0][8..]).any(|(a, b)| a != b));
        runner.clip_ft(&ctx).unwrap();
        let clipped = runner.snapshot(&ctx).unwrap();
        assert_eq!(clipped.optimizer, after.optimizer);
        assert_eq!(&clipped.weights[0][8..], &after.weights[0][8..]);
        for row in 0..2 {
            for u in 0..4 {
                let effective = clipped.weights[0][row * 4 + u] + f.alpha * clipped.weights[0][8 + u];
                assert!(effective.abs() <= 127.0 / 256.0 + 1e-7);
            }
        }
        let invalid = Batch { stm: &[2, -1], ..batch() };
        assert!(runner.forward(&ctx, invalid, true).is_err());
        let mut wrong = clipped.clone();
        wrong.ft_factorizer.as_mut().unwrap().alpha = 0.25;
        assert!(runner.restore(&ctx, &wrong).is_err());
        assert_eq!(runner.snapshot(&ctx).unwrap(), clipped);
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let path =
            std::env::temp_dir().join(format!("bulletou-sfnn2-factor-checkpoint-{}-{nonce}.bin", std::process::id()));
        let state = crate::sfnn2_checkpoint::Checkpoint {
            shape: crate::sfnn2_checkpoint::Shape { batch: 1, active: 2, rows: 3, width: 4, stacks: 1 },
            epoch: 1,
            superbatch: 1,
            optimizer_step: 1,
            teacher_cursor: vec![1, 2, 3],
            snapshot: clipped,
        };
        state.save_new(&path).unwrap();
        let loaded = crate::sfnn2_checkpoint::Checkpoint::load(&path).unwrap();
        let mut corrupt = std::fs::read(&path).unwrap();
        let alpha_offset = 8 + 9 * 8 + state.teacher_cursor.len() + 2 * 8;
        corrupt[alpha_offset] ^= 1;
        assert!(crate::sfnn2_checkpoint::Checkpoint::read_from(corrupt.as_slice()).is_err());
        std::fs::remove_file(path).unwrap();
        assert_eq!(loaded, state);
        let mut p = RangerUpdateParams::default();
        p.radam.step = 2;
        let a = runner.step_with_qat(&ctx, batch(), p, ScalarLossKind::BceWithLogits, 1.0, true).unwrap();
        let expected = runner.snapshot(&ctx).unwrap();
        runner.restore(&ctx, &loaded.snapshot).unwrap();
        let b = runner.step_with_qat(&ctx, batch(), p, ScalarLossKind::BceWithLogits, 1.0, true).unwrap();
        assert_eq!(a, b);
        assert_eq!(runner.snapshot(&ctx).unwrap(), expected);
    }

    #[test]
    fn qat_clips_weights_to_exportable_layer_ranges() {
        let ctx = Context::new(0).unwrap();
        let ft = vec![2.0; 4];
        let ft_bias = vec![0.0; 4];
        let l1 = vec![2.0; 64];
        let l1_bias = vec![0.0; 16];
        let l2 = vec![3.0; 1024];
        let l2_bias = vec![0.0; 32];
        let output = vec![2.0; 96];
        let output_bias = vec![0.0];
        let runner = Runner::new(
            &ctx,
            1,
            1,
            1,
            4,
            1,
            InitialWeights {
                ft: &ft,
                ft_bias: &ft_bias,
                l1: &l1,
                l1_bias: &l1_bias,
                l2: &l2,
                l2_bias: &l2_bias,
                output: &output,
                output_bias: &output_bias,
            },
        )
        .unwrap();
        let batch = || Batch { stm: &[0], nstm: &[0], buckets: &[0], targets: &[0.5], entry_weights: &[1.0] };
        let mut p = RangerUpdateParams::default();
        p.radam.learning_rate = 0.0;
        p.radam.min_weight = 1.5;
        p.radam.max_weight = 2.0;
        let before = runner.snapshot(&ctx).unwrap();
        assert!(runner.step_with_qat(&ctx, batch(), p, ScalarLossKind::BceWithLogits, 1.0, true).is_err());
        assert_eq!(runner.snapshot(&ctx).unwrap(), before);
        p.radam.min_weight = f32::MIN;
        p.radam.max_weight = f32::MAX;
        p.clip_after_lookahead = false;
        p.radam.step = 6;
        runner.step_with_qat(&ctx, batch(), p, ScalarLossKind::BceWithLogits, 1.0, true).unwrap();
        let w = runner.download_weights(&ctx).unwrap();
        assert_eq!(w[0], ft, "FT is not clipped on every update");
        for (i, limit) in [(2, 127.0 / 128.0), (4, 127.0 / 64.0), (6, 127.0 / 128.0)] {
            assert!(w[i].iter().all(|x| x.abs() <= limit), "group {i}");
        }
        runner.clip_ft(&ctx).unwrap();
        assert!(runner.download_weights(&ctx).unwrap()[0].iter().all(|x| x.abs() <= 127.0 / 256.0));
        runner.restore(&ctx, &before).unwrap();
        runner.step_with_qat(&ctx, batch(), p, ScalarLossKind::BceWithLogits, 1.0, false).unwrap();
        let w = runner.download_weights(&ctx).unwrap();
        assert_eq!(w[0], ft);
        for (i, limit) in [(2, 127.0 / 128.0), (4, 127.0 / 64.0), (6, 127.0 / 128.0)] {
            assert!(w[i].iter().all(|x| x.abs() <= limit), "non-QAT group {i}");
        }
    }

    fn train_and_resume(qat: bool, shared: bool) {
        let ctx = Context::new(0).unwrap();
        let ft = vec![0.1, 0.05, 0.15, 0.05, 0.2, 0.1, 0.05, 0.1];
        let ft_bias = vec![0.2, 0.3, 0.25, 0.2];
        let l1 = vec![0.01; 64];
        let mut l1_bias = vec![0.15; 16];
        l1_bias[14] = 0.2;
        l1_bias[15] = 0.1;
        let l2 = vec![0.02; 1024];
        let l2_bias = vec![0.1; 32];
        let output = vec![0.01; 96];
        let output_bias = vec![0.0];
        let runner = Runner::new(
            &ctx,
            1,
            2,
            2,
            4,
            1,
            InitialWeights {
                ft: &ft,
                ft_bias: &ft_bias,
                l1: &l1,
                l1_bias: &l1_bias,
                l2: &l2,
                l2_bias: &l2_bias,
                output: &output,
                output_bias: &output_bias,
            },
        )
        .unwrap();
        let runner = if shared { runner.with_shared_l1(&ctx, &[0.02; 64], &[0.01; 16]).unwrap() } else { runner };
        let mkbatch = |bucket: &'static [i32]| Batch {
            stm: &[0, 1],
            nstm: &[1, -1],
            buckets: bucket,
            targets: &[0.8],
            entry_weights: &[1.0],
        };
        let before = runner.download_weights(&ctx).unwrap();
        let prediction = runner.forward(&ctx, mkbatch(&[0]), qat).unwrap();
        assert!(prediction[0].is_finite());
        assert_eq!(runner.download_weights(&ctx).unwrap(), before);
        assert!(
            runner
                .step(&ctx, mkbatch(&[1]), RangerUpdateParams::default(), ScalarLossKind::BceWithLogits, 1.0)
                .is_err()
        );
        assert_eq!(runner.download_weights(&ctx).unwrap(), before);
        let mut losses = Vec::new();
        for step in 1..=64 {
            let params = RangerUpdateParams {
                radam: RAdamUpdateParams { step, learning_rate: 0.005, ..Default::default() },
                ..Default::default()
            };
            losses.push(
                runner
                    .step_with_qat(&ctx, mkbatch(&[0]), params, ScalarLossKind::BceWithLogits, 1.0, qat)
                    .unwrap()
                    .mean,
            );
        }
        assert!(losses[63] < losses[0], "loss {} -> {}", losses[0], losses[63]);
        let after = runner.download_weights(&ctx).unwrap();
        for i in [0, 2, 4, 6] {
            assert!(after[i].iter().zip(&before[i]).any(|(a, b)| (a - b).abs() > 1e-7), "weight group {i}");
        }
        if shared {
            assert!(after[8].iter().zip(&before[8]).any(|(a, b)| (a - b).abs() > 1e-7));
            for i in [2, 8] {
                assert!(after[i].iter().all(|w| w.abs() <= 127.0 / 128.0));
            }
        }
        let saved = runner.snapshot(&ctx).unwrap();
        let mut invalid = saved.clone();
        invalid.optimizer[7].momentum[0] = f32::NAN;
        assert!(runner.restore(&ctx, &invalid).is_err());
        assert_eq!(runner.snapshot(&ctx).unwrap(), saved);
        let params = RangerUpdateParams {
            radam: RAdamUpdateParams { step: 65, learning_rate: 0.005, ..Default::default() },
            ..Default::default()
        };
        let first = runner.step_with_qat(&ctx, mkbatch(&[0]), params, ScalarLossKind::BceWithLogits, 1.0, qat).unwrap();
        let expected = runner.snapshot(&ctx).unwrap();
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("bulletou-sfnn2-checkpoint-{}-{nonce}.bin", std::process::id()));
        let state = crate::sfnn2_checkpoint::Checkpoint {
            shape: crate::sfnn2_checkpoint::Shape { batch: 1, active: 2, rows: 2, width: 4, stacks: 1 },
            epoch: 1,
            superbatch: 64,
            optimizer_step: 64,
            teacher_cursor: b"teacher-offset-test".to_vec(),
            snapshot: saved.clone(),
        };
        state.save_new(&path).unwrap();
        assert!(state.save_new(&path).is_err(), "must not overwrite an existing checkpoint");
        let loaded = crate::sfnn2_checkpoint::Checkpoint::load(&path).unwrap();
        assert_eq!(loaded, state);
        let mut corrupt = std::fs::read(&path).unwrap();
        let i = corrupt.len() - 9;
        corrupt[i] ^= 1;
        assert!(crate::sfnn2_checkpoint::Checkpoint::read_from(corrupt.as_slice()).is_err());
        assert!(crate::sfnn2_checkpoint::Checkpoint::read_from(&corrupt[..corrupt.len() - 1]).is_err());
        std::fs::remove_file(&path).unwrap();
        runner.restore(&ctx, &loaded.snapshot).unwrap();
        let second =
            runner.step_with_qat(&ctx, mkbatch(&[0]), params, ScalarLossKind::BceWithLogits, 1.0, qat).unwrap();
        assert_eq!(first, second);
        assert_eq!(runner.snapshot(&ctx).unwrap(), expected);
    }

    #[test]
    fn requested_1024_16_32_shape_uses_correct_bucket() {
        let ctx = Context::new(0).unwrap();
        let ft = vec![0.1; 2 * 1024];
        let ft_bias = vec![0.2; 1024];
        let l1 = vec![0.001; 72 * 16 * 1024];
        let l1_bias = vec![0.1; 72 * 16];
        let l2 = vec![0.01; 72 * 32 * 32];
        let l2_bias = vec![0.1; 72 * 32];
        let output = vec![0.01; 72 * 96];
        let output_bias = vec![0.0; 72];
        let runner = Runner::new(
            &ctx,
            2,
            2,
            2,
            1024,
            72,
            InitialWeights {
                ft: &ft,
                ft_bias: &ft_bias,
                l1: &l1,
                l1_bias: &l1_bias,
                l2: &l2,
                l2_bias: &l2_bias,
                output: &output,
                output_bias: &output_bias,
            },
        )
        .unwrap();
        let batch = Batch {
            stm: &[0, 1, 1, -1],
            nstm: &[1, -1, 0, -1],
            buckets: &[0, 71],
            targets: &[0.8, 0.2],
            entry_weights: &[1.0, 1.0],
        };
        let metrics =
            runner.step(&ctx, batch, RangerUpdateParams::default(), ScalarLossKind::BceWithLogits, 1.0).unwrap();
        assert!(metrics.mean.is_finite());
        let after = runner.download_weights(&ctx).unwrap();
        assert!(after[2][..16 * 1024].iter().zip(&l1[..16 * 1024]).any(|(a, b)| a != b));
        assert!(after[2][71 * 16 * 1024..].iter().zip(&l1[71 * 16 * 1024..]).any(|(a, b)| a != b));
        assert_eq!(&after[2][16 * 1024..71 * 16 * 1024], &l1[16 * 1024..71 * 16 * 1024]);
        assert!(after[0].iter().zip(&ft).any(|(a, b)| a != b));
    }
}
