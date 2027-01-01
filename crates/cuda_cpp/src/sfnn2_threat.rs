//! Reference CUDA operations for compact Threat weights. Not connected to Runner yet.
use super::*;

pub(super) fn regularize_dense(ctx: &Context, weights: &F32Buffer, length: usize, rate: f32) -> Result<()> {
    check(unsafe { bulletou_sfnn2_norm_loss(ctx.as_ptr(), weights.as_ptr(), length,
        0, 0, 0, 0, 0, 0, rate, 0, std::ptr::null_mut()) })
}

pub(super) fn regularize_dense_groups(ctx: &Context, weights: &[F32Buffer], lengths: &[usize], rate: f32,
    deferred: impl Fn(usize) -> bool) -> Result<()> {
    if weights.len() != lengths.len() || weights.is_empty() || weights.len() > 10 {
        return Err(CudaCppError::message("invalid SFNNv20 dense norm group count"));
    }
    let mut buffers = [std::ptr::null_mut(); 10];
    let mut dims = [0; 10];
    let mut count = 0;
    for (i,w) in weights.iter().enumerate() {
        if deferred(i) { continue; }
        buffers[count] = w.as_ptr();
        dims[count] = lengths[i];
        count += 1;
    }
    // The backend copies descriptors into the launch arguments before returning.
    check(unsafe { bulletou_sfnn2_dense_norm_groups(ctx.as_ptr(), buffers.as_ptr(), dims.as_ptr(), count, rate) })
}

pub(super) fn regularize_ft(ctx: &Context, weights: &F32Buffer, rows: usize, width: usize, rate: f32) -> Result<()> {
    check(unsafe { bulletou_sfnn2_norm_loss(ctx.as_ptr(), weights.as_ptr(), 0,
        width, 0, rows, 0, 0, 0, rate, 0, std::ptr::null_mut()) })
}

fn validate_sparse_row_scalar(row: &[i32], rows: usize) -> Option<usize> {
    let count = row.iter().rposition(|&index| index != -1).map_or(0, |i| i + 1);
    if row[..count].iter().any(|&index| index < 0 || index as usize >= rows) { None } else { Some(count) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn validate_sparse_row_avx2(row: &[i32], rows: usize) -> Option<usize> {
    use std::arch::x86_64::*;
    // The caller checks AVX2 support. Loads are unaligned and performed only
    // for complete eight-element chunks within the slice.
    unsafe {
        let pad = _mm256_set1_epi32(-1);
        let upper = _mm256_set1_epi32((rows - 1) as i32);
        let mut count = 0;
        let mut saw_padding = false;
        let mut offset = 0;
        while offset + 8 <= row.len() {
            let v = _mm256_loadu_si256(row.as_ptr().add(offset).cast());
            let pads = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v, pad))) as u32;
            if saw_padding {
                if pads != 255 { return None; }
            } else {
                let bad = _mm256_or_si256(_mm256_cmpgt_epi32(pad, v), _mm256_cmpgt_epi32(v, upper));
                if _mm256_movemask_ps(_mm256_castsi256_ps(bad)) != 0 { return None; }
                let present = (!pads) & 255;
                if present & (present + 1) != 0 { return None; }
                count += present.count_ones() as usize;
                saw_padding = pads != 0;
            }
            offset += 8;
        }
        for &value in &row[offset..] {
            if value == -1 { saw_padding = true; }
            else if saw_padding || value < 0 || value as usize >= rows { return None; }
            else { count += 1; }
        }
        Some(count)
    }
}

fn validate_sparse_row(row: &[i32], rows: usize) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    if rows > 0 && rows <= i32::MAX as usize && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: support is checked above; the implementation bounds its loads.
        return unsafe { validate_sparse_row_avx2(row, rows) };
    }
    validate_sparse_row_scalar(row, rows)
}

unsafe extern "C" {
    fn bulletou_sfnn2_square(ctx: *mut ffi::BulletOuCudaCppContext, data: *mut ffi::BulletOuCudaCppF32Buffer,
        out: *mut ffi::BulletOuCudaCppF32Buffer, map: *mut ffi::BulletOuCudaCppI32Buffer,
        mask: *mut ffi::BulletOuCudaCppI32Buffer, width: usize, tw: usize, pieces: usize, extra: usize, mode: i32) -> i32;
    fn bulletou_sfnn2_dense_norm_groups(ctx: *mut ffi::BulletOuCudaCppContext,
        weights: *const *mut ffi::BulletOuCudaCppF32Buffer, lengths: *const usize, count: usize, rate: f32) -> i32;
    fn bulletou_sfnn2_norm_loss(ctx: *mut ffi::BulletOuCudaCppContext,
        weights: *mut ffi::BulletOuCudaCppF32Buffer, length: usize, width: usize, compact: usize,
        piece: usize, threat: usize, extra: usize, shared: usize, rate: f32, defer: i32,
        sums: *mut ffi::BulletOuCudaCppF32Buffer) -> i32;
    fn bulletou_sfnn2_packed_upload24(ctx: *mut ffi::BulletOuCudaCppContext,
        staging: *mut ffi::BulletOuCudaCppI32Buffer, output: *mut ffi::BulletOuCudaCppI32Buffer,
        host: *const u8, count: usize) -> i32;
    fn bulletou_sfnn2_threat_expand(ctx: *mut ffi::BulletOuCudaCppContext,
        physical: *mut ffi::BulletOuCudaCppF32Buffer, shared: *mut ffi::BulletOuCudaCppF32Buffer,
        output: *mut ffi::BulletOuCudaCppF32Buffer, first: usize, rows: usize,
        width: usize, threat_width: usize) -> i32;
    fn bulletou_sfnn2_threat_accumulate(ctx: *mut ffi::BulletOuCudaCppContext,
        upstream: *mut ffi::BulletOuCudaCppF32Buffer, physical: *mut ffi::BulletOuCudaCppF32Buffer,
        shared: *mut ffi::BulletOuCudaCppF32Buffer, first: usize, rows: usize,
        width: usize, threat_width: usize) -> i32;
    fn bulletou_sfnn2_threat_clip(ctx: *mut ffi::BulletOuCudaCppContext,
        physical: *mut ffi::BulletOuCudaCppF32Buffer, shared: *mut ffi::BulletOuCudaCppF32Buffer,
        first: usize, rows: usize, width: usize, threat_width: usize) -> i32;
    fn bulletou_sfnn2_threat_expand_packed(ctx: *mut ffi::BulletOuCudaCppContext,
        packed: *mut ffi::BulletOuCudaCppF32Buffer, output: *mut ffi::BulletOuCudaCppF32Buffer,
        first: usize, rows: usize, width: usize, threat_width: usize,
        physical_offset: usize, shared_offset: usize, has_shared: i32) -> i32;
    fn bulletou_sfnn2_threat_accumulate_packed(ctx: *mut ffi::BulletOuCudaCppContext,
        upstream: *mut ffi::BulletOuCudaCppF32Buffer, packed: *mut ffi::BulletOuCudaCppF32Buffer,
        first: usize, rows: usize, width: usize, threat_width: usize,
        physical_offset: usize, shared_offset: usize, has_shared: i32) -> i32;
    fn bulletou_sfnn2_threat_clip_packed(ctx: *mut ffi::BulletOuCudaCppContext,
        packed: *mut ffi::BulletOuCudaCppF32Buffer, first: usize, rows: usize, width: usize,
        threat_width: usize, physical_offset: usize, shared_offset: usize, has_shared: i32) -> i32;
    fn bulletou_sfnn2_clipped_forward(ctx: *mut ffi::BulletOuCudaCppContext,
        weights: *mut ffi::BulletOuCudaCppF32Buffer, bias: *mut ffi::BulletOuCudaCppF32Buffer,
        out: *mut ffi::BulletOuCudaCppF32Buffer, cache: *mut ffi::BulletOuCudaCppF32Buffer, first: *mut ffi::BulletOuCudaCppI32Buffer,
        second: *mut ffi::BulletOuCudaCppI32Buffer, a: *mut ffi::BulletOuCudaCppF32Buffer, b: *mut ffi::BulletOuCudaCppF32Buffer,
        batch: usize, active: usize, width: usize, tw: usize, pieces: usize, ek: usize, shared: usize, factor: i32, bytes: i32,
        sums: *mut ffi::BulletOuCudaCppF32Buffer, byte_rows: i32, float_bits: i32, reuse: i32) -> i32;
    fn bulletou_sfnn2_window_norm(ctx: *mut ffi::BulletOuCudaCppContext, product: *mut ffi::BulletOuCudaCppF32Buffer,
        width: usize, first: i32, enabled: i32) -> i32;
    fn bulletou_sfnn2_packed_ft_accumulate(ctx: *mut ffi::BulletOuCudaCppContext,
        indices: *mut ffi::BulletOuCudaCppI32Buffer, weights: *mut ffi::BulletOuCudaCppF32Buffer,
        bias: *mut ffi::BulletOuCudaCppF32Buffer, output: *mut ffi::BulletOuCudaCppF32Buffer,
        batch: usize, active: usize, width: usize, threat_width: usize, piece_rows: usize,
        ek_rows: usize, shared_piece_rows: usize, has_threat_shared: i32, fake_quant: i32, trailing_padding: i32,
        use_piece_cache: i32, use_threat_cache: i32, use_f32_piece_cache: i32) -> i32;
    fn bulletou_sfnn2_packed_prepare_piece_cache(ctx: *mut ffi::BulletOuCudaCppContext,
        weights: *mut ffi::BulletOuCudaCppF32Buffer, batch: usize, piece_rows: usize, width: usize,
        threat_width: usize, ek_rows: usize, shared_piece_rows: usize, has_threat_shared: i32, enabled: *mut i32) -> i32;
    fn bulletou_sfnn2_packed_prepare_f32_piece_cache(ctx: *mut ffi::BulletOuCudaCppContext,
        weights: *mut ffi::BulletOuCudaCppF32Buffer, batch: usize, piece_rows: usize, width: usize,
        threat_width: usize, ek_rows: usize, shared_piece_rows: usize, has_threat_shared: i32, enabled: *mut i32) -> i32;
    fn bulletou_sfnn2_packed_release_f32_piece_cache(ctx: *mut ffi::BulletOuCudaCppContext) -> i32;
    fn bulletou_sfnn2_sample_ft_gradients(ctx: *mut ffi::BulletOuCudaCppContext,
        a: *mut ffi::BulletOuCudaCppF32Buffer, b: *mut ffi::BulletOuCudaCppF32Buffer,
        bias: *mut ffi::BulletOuCudaCppF32Buffer, factors: *mut ffi::BulletOuCudaCppF32Buffer,
        state: *mut ffi::BulletOuCudaCppI32Buffer, ia: *mut ffi::BulletOuCudaCppI32Buffer,
        ib: *mut ffi::BulletOuCudaCppI32Buffer, batch: usize, width: usize, active: usize,
        ratio: f32, seed: u64, step: u64, half_grad: i32, first: *mut ffi::BulletOuCudaCppF32Buffer,
        second: *mut ffi::BulletOuCudaCppF32Buffer, upstream: *mut ffi::BulletOuCudaCppF32Buffer,
        gradients: *mut ffi::BulletOuCudaCppF32Buffer, pieces: usize, tw: usize, ek: usize, gathered: *mut i32, bytes: i32,
        active_rows: *mut ffi::BulletOuCudaCppI32Buffer, accumulate: i32, from_l1: i32, reuse_dirty: i32, deferred_stacks: i32) -> i32;
    fn bulletou_sfnn2_materialize_window(ctx: *mut ffi::BulletOuCudaCppContext,
        gradients: *mut ffi::BulletOuCudaCppF32Buffer, active_rows: *mut ffi::BulletOuCudaCppI32Buffer,
        pieces: usize, ek: usize, width: usize, tw: usize) -> i32;
    fn bulletou_sfnn2_packed_ft_backward(ctx: *mut ffi::BulletOuCudaCppContext,
        indices: *mut ffi::BulletOuCudaCppI32Buffer, upstream: *mut ffi::BulletOuCudaCppF32Buffer,
        gradients: *mut ffi::BulletOuCudaCppF32Buffer, bias_gradient: *mut ffi::BulletOuCudaCppF32Buffer,
        batch: usize, active: usize, width: usize, threat_width: usize, piece_rows: usize,
        ek_rows: usize, shared_piece_rows: usize, has_threat_shared: i32, half_grad: i32, trailing_padding: i32,
        defer_shared: i32, compute_bias: i32, pre: *mut ffi::BulletOuCudaCppF32Buffer,
        incoming: *mut ffi::BulletOuCudaCppF32Buffer, side: i32, bytes: i32,
        active_rows: *mut ffi::BulletOuCudaCppI32Buffer, reuse_gradients: i32, deferred_stacks: i32) -> i32;
    fn bulletou_sfnn2_packed_shared_gradient(ctx: *mut ffi::BulletOuCudaCppContext,
        gradients: *mut ffi::BulletOuCudaCppF32Buffer, width: usize, threat_width: usize,
        piece_rows: usize, ek_rows: usize, shared_piece_rows: usize, has_threat_shared: i32,
        active_rows: *mut ffi::BulletOuCudaCppI32Buffer) -> i32;
    fn bulletou_sfnn2_packed_ft_activation(ctx: *mut ffi::BulletOuCudaCppContext,
        first: *mut ffi::BulletOuCudaCppF32Buffer, second: *mut ffi::BulletOuCudaCppF32Buffer,
        upstream: *mut ffi::BulletOuCudaCppF32Buffer, output: *mut ffi::BulletOuCudaCppF32Buffer,
        first_grad: *mut ffi::BulletOuCudaCppF32Buffer, second_grad: *mut ffi::BulletOuCudaCppF32Buffer,
        batch: usize, width: usize, fake_quant: i32, bytes: i32) -> i32;
    fn bulletou_sfnn2_packed_ft_clip(ctx: *mut ffi::BulletOuCudaCppContext,
        weights: *mut ffi::BulletOuCudaCppF32Buffer, width: usize, threat_width: usize,
        piece_rows: usize, ek_rows: usize, shared_piece_rows: usize, has_threat_shared: i32) -> i32;
    fn bulletou_sfnn2_packed_integer_cache(ctx: *mut ffi::BulletOuCudaCppContext,
        first: *mut ffi::BulletOuCudaCppF32Buffer, second: *mut ffi::BulletOuCudaCppF32Buffer,
        cache: *mut ffi::BulletOuCudaCppF32Buffer, batch: usize, width: usize) -> i32;
    fn bulletou_sfnn2_packed_ft_range_stats(ctx: *mut ffi::BulletOuCudaCppContext,
        weights: *mut ffi::BulletOuCudaCppF32Buffer, out: *mut ffi::BulletOuCudaCppF32Buffer,
        width: usize, threat_width: usize, piece_rows: usize, ek_rows: usize,
        shared_piece_rows: usize, has_threat_shared: i32) -> i32;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PackedFtShape {
    pub batch: usize,
    pub active: usize,
    pub width: usize,
    pub threat_width: usize,
    pub piece_rows: usize,
    pub ek_rows: usize,
    pub shared_piece_rows: usize,
    pub threat_factorizer: bool,
    pub threat_square_factorize: bool,
    pub fake_quant: bool,
}

impl PackedFtShape {
    pub(crate) fn weight_elements(self) -> Result<usize> {
        if (self.threat_square_factorize && (!self.threat_factorizer || self.threat_width % 8 != 0)) ||
            self.batch == 0 || self.batch > 65536 || self.active == 0 || self.active > 4096 ||
            self.width == 0 || self.width > 4096 || self.width % 2 != 0 || self.threat_width == 0 ||
            self.threat_width > self.width || self.threat_width % 2 != 0 || self.piece_rows == 0 ||
            self.piece_rows > 783280 || self.ek_rows > 783280 - self.piece_rows || self.shared_piece_rows > 1_000_000 {
            return Err(CudaCppError::message("invalid packed Threat FT shape"));
        }
        let lengths = [(self.piece_rows, self.width), (216720, self.threat_width),
            (self.ek_rows, self.width), (self.shared_piece_rows, self.width),
            (if self.threat_square_factorize { 324 + 55584 } else if self.threat_factorizer { 324 } else { 0 }, self.threat_width)];
        lengths.into_iter().try_fold(0usize, |n, (r, w)|
            r.checked_mul(w).and_then(|v| n.checked_add(v)).ok_or_else(|| CudaCppError::message("packed Threat FT size overflow")))
    }
}

/// Isolated correctness-first FT component. This is not connected to the
/// production SFNNv20 runner or its optimizer/checkpoint paths.
pub struct PackedFtRunner {
    shape: PackedFtShape,
    weights: F32Buffer,
    bias: F32Buffer,
    first_indices: I32Buffer,
    second_indices: I32Buffer,
    first_24: Option<I32Buffer>,
    second_24: Option<I32Buffer>,
    first_compact: Vec<i32>,
    second_compact: Vec<i32>,
    first: F32Buffer,
    second: F32Buffer,
    output: F32Buffer,
    first_gradient: F32Buffer,
    second_gradient: F32Buffer,
    gradients: F32Buffer,
    bias_gradient: F32Buffer,
    weight_optimizer: RangerParamState,
    bias_optimizer: RangerParamState,
    half_moments: Option<FtHalfMoments>,
    // Derived from stored moment bits, never checkpointed. One word covers 128 weights.
    live_moments: Option<I32Buffer>,
    square: Option<(I32Buffer, F32Buffer)>,
    folded_valid: std::cell::Cell<bool>,
    pair_mult: f32,
    square_mult: f32,
    active_rows: Option<I32Buffer>,
    half_gradients: bool,
    i8_clamp: bool,
    byte_pre_enabled: bool,
    // Layout of first/second for the pending backward, fixed at forward.
    byte_pre: bool,
    clipped_cache: Option<F32Buffer>,
    half_forward: bool,
    sampling: Option<(f32, u64, F32Buffer, I32Buffer)>,
    half_counts: [u64; 2],
    last_active: usize,
    ready: bool,
    gradient_ready: bool,
    pub(super) sample_from_l1: bool,
    window: FtWindow,
    gradients_cleared: bool,
    masked_gradients: bool,
    optimizer_step: u64,
    optimizer_kind: Option<PackedFtOptimizerKind>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackedFtOptimizerKind { RAdam, AdamW, Ranger }

fn optimizer_kind(params: RangerUpdateParams, adamw: bool) -> PackedFtOptimizerKind {
    if adamw { PackedFtOptimizerKind::AdamW }
    else if params.lookahead_period != u64::MAX { PackedFtOptimizerKind::Ranger }
    else { PackedFtOptimizerKind::RAdam }
}

/// Per-group learning rates and decoupled decay for the reference optimizer.
#[derive(Clone, Copy, Debug)]
pub struct PackedFtOptimizerGroups {
    pub piece_lr_mult: f32,
    pub threat_lr_mult: f32,
    pub physical_decay: f32,
    pub shared_decay: f32,
}

/// In-memory FT state; this is not yet a production checkpoint format.
#[derive(Debug, Clone, PartialEq)]
pub struct PackedFtSnapshot {
    pub shape: PackedFtShape,
    pub weights: Vec<f32>,
    pub bias: Vec<f32>,
    pub weight_optimizer: RangerParamStateReadback,
    pub bias_optimizer: RangerParamStateReadback,
    pub optimizer_step: u64,
    pub optimizer_kind: Option<PackedFtOptimizerKind>,
}

impl PackedFtSnapshot {
    pub(crate) fn validate(&self) -> Result<()> {
        let elements = self.shape.weight_elements()?;
        // Reduce exponent bits in blocks so the compiler can vectorize the scan.
        let finite = |xs: &[f32]| xs.chunks(4096).all(|block| {
            block.iter().fold(0u32, |bad, x| bad | u32::from(!x.is_finite())) == 0
        });
        let valid = |s: &RangerParamStateReadback, n: usize| {
            s.momentum.len() == n && s.velocity.len() == n && s.slow_params.len() == n &&
                finite(&s.momentum) && finite(&s.velocity) && finite(&s.slow_params)
        };
        if self.optimizer_step == u64::MAX || (self.optimizer_step == 0) != self.optimizer_kind.is_none() ||
            self.weights.len() != elements || self.bias.len() != self.shape.width ||
            !finite(&self.weights) || !finite(&self.bias) ||
            !valid(&self.weight_optimizer, elements) || !valid(&self.bias_optimizer, self.shape.width) {
            return Err(CudaCppError::message("invalid packed Threat FT snapshot"));
        }
        Ok(())
    }
}

#[derive(Default)]
struct FtWindow {
    interval: u64,
    force: bool,
    steps: u32,
    rates: [f32; 6],
    decay: [f32; 6],
    products: Option<F32Buffer>,
    cache: Option<(i32, usize)>,
    // Physical rows and column partials produced by the last optimizer step.
    updated_pack: Option<(i32, usize)>,
}

impl FtWindow {
    fn require_closed(&self) -> Result<()> {
        if self.steps != 0 { return Err(CudaCppError::message("FT update window has pending gradients")); }
        Ok(())
    }

    // Approximate the sum of rectified Ranger steps using a constant mean gradient.
    fn coefficients(&self, id: usize, p: RangerUpdateParams) -> FtWindowUpdate {
        let k = f64::from(self.steps);
        let beta = f64::from(p.kernel_beta1());
        let keep = beta.powi(self.steps as i32);
        let prior = beta * (1.0 - keep) / (1.0 - beta);
        FtWindowUpdate {
            keep1: keep as f32, gain1: ((1.0 - keep) / k) as f32,
            keep2: f64::from(p.kernel_beta2()).powi(self.steps as i32) as f32,
            prior: prior as f32, gradient: (1.0 - prior / k) as f32,
            rate: self.rates[id] / self.steps as f32, decay: self.decay[id],
        }
    }
}

impl PackedFtRunner {
    pub fn configure_threat_factors(&mut self, ctx: &Context, partners: Option<&[[i32; 3]]>,
        pair_mult: f32, square_mult: f32) -> Result<()> {
        self.window.require_closed()?;
        if self.shape.threat_square_factorize != partners.is_some() ||
            [pair_mult, square_mult].iter().any(|x| !x.is_finite() || *x < 0.0) {
            return Err(CudaCppError::message("invalid Threat factor configuration"));
        }
        if let Some(rows) = partners {
            if rows.len() != 216720 { return Err(CudaCppError::message("invalid Threat map length")); }
            // Forward lookup followed by the reverse CSR for deterministic gradient sums.
            let mut map = Vec::with_capacity(216720*6 + 55585);
            let mut offsets = vec![0i32; 55585];
            for row in rows {
                for (&id, range) in row.iter().zip([0..24948, 24948..49896, 49896..55584]) {
                    if !range.contains(&id) { return Err(CudaCppError::message("invalid Threat partner")); }
                    map.push(id);
                    offsets[id as usize + 1] += 1;
                }
            }
            for i in 1..offsets.len() {
                if offsets[i] == 0 { return Err(CudaCppError::message("unused Threat partner")); }
                offsets[i] += offsets[i-1];
            }
            map.extend_from_slice(&offsets);
            let base = map.len();
            map.resize(base + rows.len()*3, 0);
            for (row, ids) in rows.iter().enumerate() {
                for &id in ids {
                    let next = &mut offsets[id as usize];
                    map[base + *next as usize] = row as i32;
                    *next += 1;
                }
            }
            let n = self.shape.weight_elements()? - (324 + 55584)*self.shape.threat_width;
            self.square = Some((I32Buffer::from_host(ctx, &map)?, F32Buffer::new(ctx, n)?));
        }
        self.folded_valid.set(false);
        self.pair_mult = pair_mult;
        self.square_mult = square_mult;
        Ok(())
    }

    fn square_op(&self, ctx: &Context, data: &F32Buffer, mode: i32) -> Result<()> {
        let s = self.shape;
        let (map, folded) = self.square.as_ref().ok_or_else(|| CudaCppError::message("missing Threat square map"))?;
        let mask = self.active_rows.as_ref().filter(|_| mode == 2);
        check(unsafe { bulletou_sfnn2_square(ctx.as_ptr(), data.as_ptr(), folded.as_ptr(), map.as_ptr(),
            mask.map_or(std::ptr::null_mut(), I32Buffer::as_ptr), s.width, s.threat_width, s.piece_rows,
            s.ek_rows + s.shared_piece_rows, mode) })
    }

    fn fold_square(&self, ctx: &Context, shape: &mut PackedFtShape) -> Result<()> {
        if shape.threat_square_factorize {
            // Validation and multi-step FT windows can share the same projection.
            if !self.folded_valid.get() {
                self.square_op(ctx, &self.weights, 0)?;
                self.folded_valid.set(true);
            }
            shape.threat_square_factorize = false;
            shape.threat_factorizer = false;
        }
        Ok(())
    }

    pub(super) fn set_update_interval(&mut self, interval: u64, force: bool) -> Result<()> {
        if !matches!(interval, 1 | 2 | 3 | 6) || interval > 1 && (self.sampling.is_none()
            || self.shape.width % 8 != 0 || self.shape.threat_width % 8 != 0) {
            return Err(CudaCppError::message("FT interval requires sampled gradients and widths divisible by 8"));
        }
        if interval != self.window.interval { self.window.require_closed()?; }
        self.window.interval = interval;
        self.window.force = force;
        Ok(())
    }

    // Allocate before requesting fused norm sums: the fallback must compute
    // norms separately when there is insufficient space for a FP32 copy.
    pub(super) fn prepare_float_pack(&mut self, ctx: &Context, clip_float: bool) -> bool {
        let s = self.shape;
        if !clip_float || s.fake_quant || !self.i8_forward_available() || s.width % 128 != 0 || s.batch < 4096 {
            return false;
        }
        let n = (s.piece_rows+s.ek_rows)*s.width + 216720*s.threat_width;
        let n = if self.half_forward && self.half_gradients { n/2 }
            else if s.piece_rows == 73305 && s.width % 256 == 0 {
                // Reuse this space for both perspectives: king bins, fallback bin, permutation.
                n + 46 + s.batch
            } else { n };
        if self.clipped_cache.as_ref().is_some_and(|b| b.len() >= n) { return true; }
        if std::env::var_os("BULLETOU_PACKED_FORWARD_REFERENCE").is_some() ||
            unsafe { super::sfnn2_runner::bulletou_sfnn2_float_cache_fits(ctx.as_ptr(), n * 4) } == 0 { return false; }
        self.clipped_cache = F32Buffer::new(ctx, n).ok();
        if self.clipped_cache.is_some() && self.half_forward && self.half_gradients {
            eprintln!("  SFNNv20 FT forward cache=FP16 (FP32 master and accumulation)");
        }
        self.clipped_cache.is_some()
    }

    pub(super) fn uses_i8_pack(&self) -> bool {
        self.shape.fake_quant && self.i8_forward_available()
    }

    pub(super) fn i8_forward_available(&self) -> bool {
        self.i8_clamp && self.shape.width % 8 == 0 && self.shape.threat_width % 8 == 0
    }

    pub fn shape(&self) -> PackedFtShape { self.shape }
    pub(crate) fn validate_indices(&self, first: &[i32], second: &[i32]) -> Result<usize> {
        let rows = self.shape.piece_rows + 216720 + self.shape.ek_rows;
        if first.len() != second.len() || first.is_empty() || first.len() % self.shape.batch != 0 {
            return Err(CudaCppError::message("invalid packed Threat FT input length"));
        }
        let input_active = first.len() / self.shape.batch;
        if input_active == 0 || input_active > self.shape.active {
            return Err(CudaCppError::message("invalid packed Threat FT input stride"));
        }
        let mut max_active = 0;
        for sample in first.chunks_exact(input_active).chain(second.chunks_exact(input_active)) {
            let count = validate_sparse_row(sample, rows)
                .ok_or_else(|| CudaCppError::message("packed Threat FT indices require trailing -1 padding"))?;
            max_active = max_active.max(count);
        }
        Ok(max_active.max(1))
    }
    /// Set the training fake-quantization mode between completed operations.
    pub(crate) fn activation_output(&self) -> &F32Buffer { &self.output }

    pub(crate) fn set_i8_clamp(&mut self, enabled: bool) {
        self.i8_clamp = enabled;
        if !enabled { self.clipped_cache = None; self.window.cache = None; self.window.updated_pack = None; }
    }

    pub fn set_fake_quant(&mut self, enabled: bool) -> Result<()> {
        if self.ready || self.gradient_ready {
            return Err(CudaCppError::message("packed Threat FT mode change requires a completed operation"));
        }
        if self.shape.fake_quant != enabled { self.window.updated_pack = None; }
        self.shape.fake_quant = enabled;
        Ok(())
    }

    pub fn new(ctx: &Context, shape: PackedFtShape, weights: &[f32], bias: &[f32]) -> Result<Self> {
        let elements = shape.weight_elements()?;
        if weights.len() != elements || bias.len() != shape.width ||
            weights.iter().chain(bias).any(|v| !v.is_finite()) {
            return Err(CudaCppError::message("invalid packed Threat FT initial weights"));
        }
        let batch_width = shape.batch * shape.width;
        Ok(Self {
            shape,
            weights: F32Buffer::from_host(ctx, weights)?, bias: F32Buffer::from_host(ctx, bias)?,
            first_indices: I32Buffer::new(ctx, shape.batch * shape.active)?,
            second_indices: I32Buffer::new(ctx, shape.batch * shape.active)?,
            first_24: None, second_24: None,
            first_compact: Vec::new(), second_compact: Vec::new(),
            first: F32Buffer::new(ctx, batch_width)?, second: F32Buffer::new(ctx, batch_width)?,
            output: F32Buffer::new(ctx, batch_width)?, first_gradient: F32Buffer::new(ctx, batch_width)?,
            second_gradient: F32Buffer::new(ctx, batch_width)?, gradients: F32Buffer::new(ctx, elements)?,
            bias_gradient: F32Buffer::new(ctx, shape.width)?,
            weight_optimizer: RangerParamState::from_host_weights(ctx, weights)?,
            bias_optimizer: RangerParamState::from_host_weights(ctx, bias)?,
            square: None, folded_valid: std::cell::Cell::new(false), pair_mult: 1.0, square_mult: 0.15,
            half_moments: None, live_moments: None, active_rows: None, half_gradients: false, i8_clamp: false,
            byte_pre_enabled: std::env::var_os("BULLETOU_FT_PRE_REFERENCE").is_none(),
            byte_pre: false, clipped_cache: None,
            half_forward: std::env::var("BULLETOU_FT_FORWARD_FP16").as_deref() == Ok("1"),
            sampling: None, half_counts: [0; 2], last_active: shape.active,
            ready: false, gradient_ready: false, gradients_cleared: false, masked_gradients: false, sample_from_l1: false, window: FtWindow { interval: 1, ..Default::default() }, optimizer_step: 0, optimizer_kind: None,
        })
    }

    pub fn snapshot(&self, ctx: &Context) -> Result<PackedFtSnapshot> {
        self.window.require_closed()?;
        if self.ready || self.gradient_ready {
            return Err(CudaCppError::message("packed Threat FT snapshot requires a completed update"));
        }
        let weight_optimizer = if let Some(half) = &self.half_moments {
            let len = self.shape.weight_elements()?;
            let chunk = len.min(1 << 20);
            let momentum = F32Buffer::new(ctx, chunk)?;
            let velocity = F32Buffer::new(ctx, chunk)?;
            let mut host_momentum = vec![0.0; len];
            let mut host_velocity = vec![0.0; len];
            for offset in (0..len).step_by(chunk) {
                let count = chunk.min(len - offset);
                half.decode_range(ctx, &momentum, &velocity, offset, count)?;
                momentum.download_prefix(ctx, &mut host_momentum[offset..offset + count])?;
                velocity.download_prefix(ctx, &mut host_velocity[offset..offset + count])?;
            }
            RangerParamStateReadback { momentum: host_momentum, velocity: host_velocity,
                slow_params: self.weight_optimizer.slow_params.download(ctx)? }
        } else {
            self.weight_optimizer.download(ctx)?
        };
        Ok(PackedFtSnapshot { shape: self.shape, weights: self.weights.download(ctx)?, bias: self.bias.download(ctx)?,
            weight_optimizer, bias_optimizer: self.bias_optimizer.download(ctx)?,
            optimizer_step: self.optimizer_step, optimizer_kind: self.optimizer_kind })
    }

    /// Change FT moment storage between updates. The snapshot format remains
    /// FP32, so a checkpoint can be restored independently of this choice.
    pub fn set_half_moments(&mut self, ctx: &Context, enabled: bool) -> Result<()> {
        self.window.require_closed()?;
        if self.ready || self.gradient_ready {
            return Err(CudaCppError::message("packed Threat FT moment conversion requires a completed update"));
        }
        if enabled != self.half_moments.is_some() {
            self.live_moments = None;
            check(unsafe { bulletou_sfnn2_packed_release_f32_piece_cache(ctx.as_ptr()) })?;
        }
        let s = self.shape;
        let len = s.weight_elements()?;
        let p = s.piece_rows * s.width;
        let t = p + 216720 * s.threat_width;
        let e = t + s.ek_rows * s.width;
        let v = e + s.shared_piece_rows * s.width;
        if enabled && self.half_moments.is_none() {
            if [p, t, e, v, len].into_iter().any(|n| n % 4 != 0) {
                return Err(CudaCppError::message("packed Threat FP16 moments require four-aligned optimizer groups"));
            }
            let momentum = F32Buffer::new(ctx, 0)?;
            let velocity = F32Buffer::new(ctx, 0)?;
            let encoded = FtHalfMoments::new(ctx, &self.weight_optimizer, false)?;
            ctx.synchronize()?;
            self.weight_optimizer.momentum = momentum;
            self.weight_optimizer.velocity = velocity;
            self.half_moments = Some(encoded);
        } else if !enabled {
            if let Some(half) = &self.half_moments {
                let momentum = F32Buffer::new(ctx, len)?;
                let velocity = F32Buffer::new(ctx, len)?;
                half.decode_buffers(ctx, &momentum, &velocity)?;
                let counts = half.take_counts(ctx)?;
                self.half_counts = [self.half_counts[0].saturating_add(counts[0]),
                    self.half_counts[1].saturating_add(counts[1])];
                self.weight_optimizer.momentum = momentum;
                self.weight_optimizer.velocity = velocity;
            }
            self.half_moments = None;
        }
        Ok(())
    }

    /// Read and reset FP16 moment clipping and non-finite counters.
    pub fn take_half_moment_counts(&mut self, ctx: &Context) -> Result<[u64; 2]> {
        let current = match &self.half_moments { Some(half) => half.take_counts(ctx)?, None => [0; 2] };
        let counts = [self.half_counts[0].saturating_add(current[0]), self.half_counts[1].saturating_add(current[1])];
        self.half_counts = [0; 2];
        Ok(counts)
    }

    /// Project effective physical FT weights to the i8 range, retaining shared rows.
    pub fn clip_weights(&mut self, ctx: &Context) -> Result<()> {
        self.window.require_closed()?;
        if self.ready || self.gradient_ready {
            return Err(CudaCppError::message("packed Threat FT clip requires a completed update"));
        }
        let s = self.shape;
        self.window.updated_pack = None;
        self.folded_valid.set(false);
        if s.threat_square_factorize {
            self.square_op(ctx, &self.weights, 1)?;
            if self.optimizer_kind == Some(PackedFtOptimizerKind::Ranger) {
                // Lookahead can otherwise restore out-of-range effective Threat rows.
                self.square_op(ctx, &self.weight_optimizer.slow_params, 1)?;
            }
        }
        check(unsafe { bulletou_sfnn2_packed_ft_clip(ctx.as_ptr(), self.weights.as_ptr(), s.width,
            s.threat_width, s.piece_rows, s.ek_rows, s.shared_piece_rows, if s.threat_square_factorize { 2 } else { i32::from(s.threat_factorizer) }) })
    }

    pub fn range_stats(&self, ctx: &Context) -> Result<sfnn2_ft::FtRangeStats> {
        let mut s = self.shape;
        self.fold_square(ctx, &mut s)?;
        let weights = self.square.as_ref().map_or(&self.weights, |(_, buf)| buf);
        let out = F32Buffer::new(ctx, 5)?;
        check(unsafe { bulletou_sfnn2_packed_ft_range_stats(ctx.as_ptr(), weights.as_ptr(), out.as_ptr(),
            s.width, s.threat_width, s.piece_rows, s.ek_rows, s.shared_piece_rows, i32::from(s.threat_factorizer)) })?;
        let v = out.download(ctx)?;
        let u64_at = |i: usize| u64::from(v[i].to_bits()) | (u64::from(v[i + 1].to_bits()) << 32);
        Ok(sfnn2_ft::FtRangeStats { raw_exceeded: u64_at(0), quantized_exceeded: u64_at(2), max_abs: v[4],
            total: ((s.piece_rows + s.ek_rows) * s.width + 216720 * s.threat_width) as u64 })
    }

    /// Construct a fresh component from a validated in-memory snapshot.
    pub fn from_snapshot(ctx: &Context, state: &PackedFtSnapshot) -> Result<Self> {
        state.validate()?;
        let elements = state.shape.weight_elements()?;
        let mut runner = Self::new(ctx, state.shape, &state.weights, &state.bias)?;
        runner.weight_optimizer.upload(ctx, elements, RangerParamHostState {
            momentum: &state.weight_optimizer.momentum, velocity: &state.weight_optimizer.velocity,
            slow_params: &state.weight_optimizer.slow_params,
        })?;
        runner.bias_optimizer.upload(ctx, state.shape.width, RangerParamHostState {
            momentum: &state.bias_optimizer.momentum, velocity: &state.bias_optimizer.velocity,
            slow_params: &state.bias_optimizer.slow_params,
        })?;
        runner.optimizer_step = state.optimizer_step;
        runner.optimizer_kind = state.optimizer_kind;
        Ok(runner)
    }

    /// Restore without allocating a second full FT on the GPU. Disable FP16
    /// moments first; they may be re-enabled after the FP32 state is loaded.
    pub fn restore_snapshot(&mut self, ctx: &Context, state: &PackedFtSnapshot) -> Result<()> {
        self.window.require_closed()?;
        state.validate()?;
        let mut expected = self.shape;
        expected.fake_quant = state.shape.fake_quant;
        if self.ready || self.gradient_ready || self.half_moments.is_some() || expected != state.shape {
            return Err(CudaCppError::message("packed Threat FT restore shape or state mismatch"));
        }
        let elements = state.shape.weight_elements()?;
        self.live_moments = None;
        self.window.updated_pack = None;
        self.folded_valid.set(false);
        self.weights.upload(ctx, &state.weights)?;
        self.bias.upload(ctx, &state.bias)?;
        self.weight_optimizer.upload(ctx, elements, RangerParamHostState {
            momentum: &state.weight_optimizer.momentum, velocity: &state.weight_optimizer.velocity,
            slow_params: &state.weight_optimizer.slow_params,
        })?;
        self.bias_optimizer.upload(ctx, state.shape.width, RangerParamHostState {
            momentum: &state.bias_optimizer.momentum, velocity: &state.bias_optimizer.velocity,
            slow_params: &state.bias_optimizer.slow_params,
        })?;
        self.optimizer_step = state.optimizer_step;
        self.optimizer_kind = state.optimizer_kind;
        self.shape.fake_quant = state.shape.fake_quant;
        Ok(())
    }

    pub fn forward(&mut self, ctx: &Context, first: &[i32], second: &[i32]) -> Result<&F32Buffer> {
        let active = self.validate_indices(first, second)?;
        self.forward_validated(ctx, first, second, active)
    }

    fn upload_indices(&mut self, ctx: &Context, first: &[i32], second: &[i32], active: usize) -> Result<()> {
        if active == 0 || active > self.shape.active { return Err(CudaCppError::message("invalid packed Threat active width")); }
        let input_active = first.len() / self.shape.batch;
        if active == input_active {
            self.first_indices.upload(ctx, first)?;
            self.second_indices.upload(ctx, second)?;
            // Host slices are borrowed only for this call; complete DMA before
            // returning so callers may immediately reuse or drop their batch.
            ctx.synchronize()?;
        } else {
            let compact = |input: &[i32], result: &mut Vec<i32>| {
                result.clear();
                result.reserve(self.shape.batch * active);
                for sample in input.chunks_exact(input_active) { result.extend_from_slice(&sample[..active]); }
            };
            compact(first, &mut self.first_compact);
            compact(second, &mut self.second_compact);
            self.first_indices.upload(ctx, &self.first_compact)?;
            self.second_indices.upload(ctx, &self.second_compact)?;
            // Do not reuse or resize host buffers before their DMA completes.
            ctx.synchronize()?;
        }
        self.last_active = active;
        Ok(())
    }

    pub(crate) fn forward_validated(&mut self, ctx: &Context, first: &[i32], second: &[i32], active: usize) -> Result<&F32Buffer> {
        unsafe { self.forward_validated_packed24(ctx, first, second, active, None, false, None, false, false) }
    }

    // Derive the same transfer length for asynchronous staging and unpacking.
    // Existing full-width callers may include tail bytes for SIMD stores.
    pub(super) fn sparse24_count(&self, host_count: usize, a: &[u8], b: &[u8]) -> Result<usize> {
        let full = host_count.checked_mul(3).ok_or_else(|| CudaCppError::message("packed24 overflow"))?;
        if host_count != 0 && a.len() >= full && b.len() >= full { return Ok(host_count); }
        if a.is_empty() || a.len() != b.len() || a.len() % (self.shape.batch * 3) != 0 {
            return Err(CudaCppError::message("invalid compact packed24 row lengths"));
        }
        let count = a.len()/3;
        if count / self.shape.batch > self.shape.active {
            return Err(CudaCppError::message("packed24 row exceeds FT capacity"));
        }
        Ok(count)
    }

    pub(crate) fn stage_sparse24(&mut self, ctx: &Context, count: usize, (a,b): (&[u8], &[u8])) -> Result<()> {
        let count = self.sparse24_count(count, a, b)?;
        let bytes = count.checked_mul(3).ok_or_else(|| CudaCppError::message("packed24 overflow"))?;
        if a.len() < bytes || b.len() < bytes { return Err(CudaCppError::message("short packed24 input")); }
        let words = bytes.checked_add(3).ok_or_else(|| CudaCppError::message("packed24 overflow"))? / 4;
        if self.first_24.as_ref().map_or(true, |v| v.len() < words) { self.first_24 = Some(I32Buffer::new(ctx, words)?); }
        if self.second_24.as_ref().map_or(true, |v| v.len() < words) { self.second_24 = Some(I32Buffer::new(ctx, words)?); }
        let upload = (|| -> Result<()> {
            check(unsafe { bulletou_sfnn2_packed_upload24(ctx.as_ptr(), self.first_24.as_ref().unwrap().as_ptr(), std::ptr::null_mut(), a.as_ptr(), count) })?;
            check(unsafe { bulletou_sfnn2_packed_upload24(ctx.as_ptr(), self.second_24.as_ref().unwrap().as_ptr(), std::ptr::null_mut(), b.as_ptr(), count) })?;
            Ok(())
        })();
        // Wait even on an error: the first copy may already be using a host slice.
        let completion = ctx.synchronize();
        upload?;
        completion?;
        Ok(())
    }

    /// Empty host views require complete validated packed rows of stride active.
    /// Otherwise packed bytes must encode each validated row, optionally omitting a
    /// uniform number of trailing -1 entries in both views. If byte_rows is
    /// enabled, only a byte-aware dense consumer may read the output buffer.
    pub(crate) unsafe fn forward_validated_packed24(&mut self, ctx: &Context, first: &[i32], second: &[i32], active: usize, packed: Option<(&[u8], &[u8])>, staged: bool,
        norm: Option<&F32Buffer>, byte_rows: bool, clip_float: bool) -> Result<&F32Buffer> {
        if byte_rows && (!self.uses_i8_pack() || active > 257) {
            return Err(CudaCppError::message("packed FT byte rows require vectorized int8 QAT"));
        }
        if norm.is_some() && !self.uses_i8_pack() && !self.prepare_float_pack(ctx, clip_float) {
            return Err(CudaCppError::message("FT norm cache requires packed forward"));
        }
        if self.gradient_ready {
            return Err(CudaCppError::message("packed Threat FT has unapplied gradients"));
        }
        self.ready = false;
        self.byte_pre = false;
        let mut active = active;
        if let Some((a, b)) = packed.filter(|_| first.is_empty() || active == first.len() / self.shape.batch) {
            let count = self.sparse24_count(first.len(), a, b)?;
            if first.is_empty() && count / self.shape.batch != active {
                return Err(CudaCppError::message("packed24 input stride mismatch"));
            }
            active = count / self.shape.batch;
            if !staged { self.stage_sparse24(ctx, first.len(), (a, b))?; }
            // The overlapped runner waits for its loss event before reusing
            // either staging slot. Standalone callers still drain both views.
            for (slot, dst) in [(&self.first_24, &self.first_indices), (&self.second_24, &self.second_indices)] {
                let src = slot.as_ref().ok_or_else(|| CudaCppError::message("missing packed24 staging"))?;
                check(unsafe { bulletou_sfnn2_packed_upload24(ctx.as_ptr(), src.as_ptr(), dst.as_ptr(),
                    std::ptr::null(), count) })?;
            }
            if !staged { ctx.synchronize()?; }
            self.last_active = active;
        } else { self.upload_indices(ctx, first, second, active)?; }
        self.forward_uploaded(ctx, norm, byte_rows, clip_float)
    }

    // Indices stay resident until the next upload. Used immediately after
    // the float pass on the same validation batch, with no training in between.
    pub(super) fn repeat_integer(&mut self, ctx: &Context, fast: bool) -> Result<&F32Buffer> {
        self.set_fake_quant(fast)?;
        self.byte_pre = false;
        if fast { self.forward_uploaded(ctx, None, false, false) } else { self.integer_uploaded(ctx) }
    }

    fn forward_uploaded(&mut self, ctx: &Context, norm: Option<&F32Buffer>, byte_rows: bool, clip_float: bool) -> Result<&F32Buffer> {
        let active = self.last_active;
        let mut shape = PackedFtShape { active, ..self.shape };
        let float_pack = self.prepare_float_pack(ctx, clip_float);
        self.fold_square(ctx, &mut shape)?;
        let weights = self.square.as_ref().map_or(&self.weights, |(_, buf)| buf);
        let cached = self.window.cache.take();
        let updated = self.window.updated_pack.take();

        let float_bits = if !float_pack { 0 } else if self.half_forward && self.half_gradients { 16 } else { 32 };
        if float_pack || (shape.fake_quant && self.i8_clamp) {
            if shape.width % 8 == 0 && shape.threat_width % 8 == 0 {
                let n = (shape.piece_rows + shape.ek_rows) * shape.width + 216720 * shape.threat_width;
                if self.clipped_cache.is_none() {
                    // Reserve the same king-bin scratch as the FP32 cache, after the int8 rows.
                    let extra = if shape.piece_rows == 73305 && shape.width % 256 == 0 && shape.batch >= 8192 {
                        shape.batch + 46
                    } else { 0 };
                    self.clipped_cache = Some(F32Buffer::new(ctx, n / 4 + extra)?);
                }
                self.byte_pre = !float_pack && active <= 257 && self.byte_pre_enabled;
                let key = (float_bits, norm.map_or(0, |n| n.as_ptr() as usize));
                let reuse = if norm.is_some() && updated == Some(key) {
                    2 // Finish the optimizer's partial sums and EK rows.
                } else {
                    i32::from(self.window.steps != 0 && cached == Some(key))
                };
                check(unsafe { bulletou_sfnn2_clipped_forward(ctx.as_ptr(), weights.as_ptr(), self.bias.as_ptr(),
                    self.output.as_ptr(), self.clipped_cache.as_ref().unwrap().as_ptr(), self.first_indices.as_ptr(), self.second_indices.as_ptr(),
                    self.first.as_ptr(), self.second.as_ptr(), shape.batch, active, shape.width, shape.threat_width,
                    shape.piece_rows, shape.ek_rows, shape.shared_piece_rows, i32::from(shape.threat_factorizer),
                    i32::from(self.byte_pre), norm.map_or(std::ptr::null_mut(), F32Buffer::as_ptr), i32::from(byte_rows), float_bits, reuse) })?;
                self.window.cache = Some(key);
            } else {
                // The scalar engine path handles non-vector-aligned Threat widths.
                ft_accumulate_mode(ctx, &self.first_indices, weights, &self.bias, &self.first, shape, 2, true)?;
                ft_accumulate_mode(ctx, &self.second_indices, weights, &self.bias, &self.second, shape, 2, true)?;
            }
            if shape.width % 8 != 0 || shape.threat_width % 8 != 0 || (!float_pack && active > 257) {
                activate(ctx, &self.first, &self.second, &self.output, shape.batch, shape.width, true)?;
            }
            self.ready = true;
            return Ok(&self.output);
        }
        let mut cache_flags = 0;
        let clamp_only = clip_float && self.i8_clamp && !shape.fake_quant;
        if !clamp_only && !shape.fake_quant && shape.batch == 65536 && shape.piece_rows == 73305 &&
            shape.width == 1536 && shape.threat_width == 512 && shape.shared_piece_rows != 0 {
            let mut enabled = 0;
            check(unsafe { bulletou_sfnn2_packed_prepare_f32_piece_cache(ctx.as_ptr(), weights.as_ptr(), shape.batch,
                shape.piece_rows, shape.width, shape.threat_width, shape.ek_rows, shape.shared_piece_rows,
                i32::from(shape.threat_factorizer), &mut enabled) })?;
            if enabled != 0 { cache_flags |= 4; }
        }
        if shape.fake_quant {
            check(unsafe { bulletou_sfnn2_packed_prepare_piece_cache(ctx.as_ptr(), weights.as_ptr(), shape.batch,
                shape.piece_rows, shape.width, shape.threat_width, shape.ek_rows, shape.shared_piece_rows,
                i32::from(shape.threat_factorizer), &mut cache_flags) })?;
        }
        let mode = if clamp_only { 3 } else { i32::from(shape.fake_quant) };
        ft_accumulate_mode_cached(ctx, &self.first_indices, weights, &self.bias, &self.first, shape, mode, true, cache_flags)?;
        ft_accumulate_mode_cached(ctx, &self.second_indices, weights, &self.bias, &self.second, shape, mode, true, cache_flags)?;
        activate(ctx, &self.first, &self.second, &self.output, self.shape.batch, self.shape.width, self.shape.fake_quant)?;
        self.ready = true;
        Ok(&self.output)
    }

    /// Engine-style integer FT validation. This forward does not prepare a
    /// training backward pass; clipped int8 rows and int16 wrapping are used.
    pub fn forward_integer(&mut self, ctx: &Context, first: &[i32], second: &[i32]) -> Result<&F32Buffer> {
        let active = self.validate_indices(first, second)?;
        self.forward_integer_validated(ctx, first, second, active)
    }

    pub(crate) fn forward_integer_validated(&mut self, ctx: &Context, first: &[i32], second: &[i32], active: usize) -> Result<&F32Buffer> {
        if self.gradient_ready {
            return Err(CudaCppError::message("packed Threat FT has unapplied gradients"));
        }
        self.ready = false;
        self.upload_indices(ctx, first, second, active)?;
        self.integer_uploaded(ctx)
    }

    fn integer_uploaded(&mut self, ctx: &Context) -> Result<&F32Buffer> {
        let mut shape = PackedFtShape { active: self.last_active, ..self.shape };
        self.fold_square(ctx, &mut shape)?;
        let weights = self.square.as_ref().map_or(&self.weights, |(_, buf)| buf);
        ft_accumulate_mode(ctx, &self.first_indices, weights, &self.bias, &self.first, shape, 2, true)?;
        ft_accumulate_mode(ctx, &self.second_indices, weights, &self.bias, &self.second, shape, 2, true)?;
        activate(ctx, &self.first, &self.second, &self.output, self.shape.batch, self.shape.width, true)?;
        Ok(&self.output)
    }

    pub(crate) fn write_integer_cache(&self, ctx: &Context, cache: &F32Buffer) -> Result<()> {
        check(unsafe { bulletou_sfnn2_packed_integer_cache(ctx.as_ptr(), self.first.as_ptr(), self.second.as_ptr(),
            cache.as_ptr(), self.shape.batch, self.shape.width) })
    }

    /// Explicitly abandon the latest training forward or unapplied gradients.
    /// The next backward clears the gradient buffers before writing them.
    pub fn discard_pending(&mut self) {
        self.ready = false;
        self.gradient_ready = false;
    }

    pub fn set_half_gradients(&mut self, enabled: bool) { self.half_gradients = enabled; }

    pub fn set_gradient_sampling(&mut self, ctx: &Context, ratio: f32, seed: u64) -> Result<()> {
        self.window.require_closed()?;
        if !ratio.is_finite() || !(0.05..=1.0).contains(&ratio) {
            return Err(CudaCppError::message("FT gradient keep probability must be in [0.05, 1]"));
        }
        self.sampling = if ratio == 1.0 { None } else {
            Some((ratio, seed, F32Buffer::new(ctx, self.shape.batch)?, I32Buffer::new(ctx, 4 * 130)?))
        };
        Ok(())
    }


    pub(super) fn l1_draw(&self) -> Option<sfnn2_dense::L1Draw<'_>> {
        if let Some((keep,seed,factors,state)) = &self.sampling {
            if self.sample_from_l1 {
                return Some(sfnn2_dense::L1Draw::new(factors,state,&self.first_gradient,*seed,
                    self.optimizer_step.checked_add(1)?,*keep));
            }
            if !self.half_gradients || *keep <= 0.25
                || !matches!(self.shape.width, 1024 | 1536 | 2048 | 2304)
                || std::env::var_os("BULLETOU_SAMPLE_ACTIVATION_REFERENCE").is_some() { return None; }
        } else if self.shape.width < 1024 || self.shape.width % 128 != 0
            || std::env::var_os("BULLETOU_SEPARATE_FT_ACTIVATION").is_some() { return None; }
        // The direct and sampled paths can form W^T g in registers.
        if !self.byte_pre || !self.shape.batch.is_power_of_two() || !(32768..=65536).contains(&self.shape.batch)
            || std::env::var_os("BULLETOU_FT_GX_REFERENCE").is_some() { return None; }
        Some(sfnn2_dense::L1Draw::deferred())
    }

    /// Clears and computes packed weight/bias gradients for the latest forward.
    pub fn backward(&mut self, ctx: &Context, upstream: &F32Buffer) -> Result<(&F32Buffer, &F32Buffer)> {
        self.backward_selected(ctx, upstream, false, false)?;
        Ok((&self.gradients, &self.bias_gradient))
    }

    pub(super) fn fused_norm(&self, params: RangerUpdateParams, groups: PackedFtOptimizerGroups, adamw: bool, rate: f32) -> bool {
        rate != 0.0 && self.shape.width % 8 == 0 && self.shape.threat_width % 8 == 0
            && !adamw && params.sgd_momentum.is_none()
            && [groups.piece_lr_mult, groups.threat_lr_mult, 1.0].iter().all(|m| params.radam.learning_rate * m > 0.0)
            && std::env::var_os("BULLETOU_FT_NORM_REFERENCE").is_none()
    }

    pub(super) fn backward_selected(&mut self, ctx: &Context, upstream: &F32Buffer, selected: bool,
        masked_update: bool) -> Result<()> {
        self.backward_gx(ctx, upstream, selected, masked_update, 0)
    }

    pub(super) fn backward_gx(&mut self, ctx: &Context, upstream: &F32Buffer, selected: bool,
        masked_update: bool, deferred_stacks: i32) -> Result<()> {
        if !self.ready { return Err(CudaCppError::message("packed Threat FT backward requires a forward")); }
        self.ready = false;
        self.gradient_ready = false;
        // The optimizer zeros each updated range. A failed or abandoned
        // backward must still clear the buffer on its next use.
        let dirty = !std::mem::take(&mut self.gradients_cleared);
        self.masked_gradients = false;
        self.bias_gradient.fill(ctx, 0.0)?;
        let fused = self.sampling.is_some() && (self.sample_from_l1 ||
            matches!(self.shape.width, 1024 | 1536 | 2048 | 2304)
            && std::env::var_os("BULLETOU_SAMPLE_ACTIVATION_REFERENCE").is_none());
        let direct = self.sampling.is_none()
            && std::env::var_os("BULLETOU_SEPARATE_FT_ACTIVATION").is_none();
        if deferred_stacks != 0 && !fused && !direct { return Err(CudaCppError::message("missing fused FT backward")); }
        if !fused && !direct {
            activation_backward_mode(ctx, &self.first, &self.second, upstream, &self.first_gradient, &self.second_gradient,
                self.shape.batch, self.shape.width, self.byte_pre)?;
        }
        let shape = PackedFtShape { active: self.last_active, ..self.shape };
        let mut gathered = 0;
        let gather_samples = self.sampling.is_some() && shape.batch >= 1024
            && std::env::var_os("BULLETOU_SAMPLE_APPLY_REFERENCE").is_none()
            && std::env::var_os("BULLETOU_PACKED_PIECE_SCATTER").is_none()
            && std::env::var_os("BULLETOU_THREAT_SCATTER").is_none();
        // Keep the two-view union with this runner, independent of context scratch.
        let track = (direct || gather_samples) && shape.batch >= 1024 && shape.width % 4 == 0
            && shape.threat_width % 4 == 0 && std::env::var_os("BULLETOU_FT_ACTIVE_REFERENCE").is_none();
        if track {
            if self.active_rows.is_none() && self.window.steps == 0 {
                self.active_rows = Some(I32Buffer::new(ctx, shape.piece_rows + 216720 + shape.ek_rows)?);
            }
        }
        // Private training only: paired gather overwrites every active row.
        // Separate gathers clear second-only rows before adding that view.
        // Both the shared reduction and the optimizer must ignore inactive rows.
        let reuse = masked_update && track && self.active_rows.is_some()
            && (direct || (gather_samples && fused))
            && std::env::var_os("BULLETOU_FT_CLEAR_REFERENCE").is_none();
        if dirty && !reuse {
            if self.window.steps != 0 {
                let rows = self.active_rows.as_ref().ok_or_else(|| CudaCppError::message("missing FT window activity"))?;
                check(unsafe { bulletou_sfnn2_materialize_window(ctx.as_ptr(),self.gradients.as_ptr(),
                    rows.as_ptr(),shape.piece_rows,shape.ek_rows,shape.width,shape.threat_width) })?;
            } else {
                self.gradients.fill(ctx, 0.0)?;
            }
        }
        if !track { self.active_rows = None; }
        let sampled = if let Some((ratio, seed, factors, search)) = &self.sampling {
            let step = self.optimizer_step.checked_add(1).ok_or_else(|| CudaCppError::message("FT sampling step overflow"))?;
            check(unsafe { bulletou_sfnn2_sample_ft_gradients(ctx.as_ptr(), self.first_gradient.as_ptr(),
                self.second_gradient.as_ptr(), self.bias_gradient.as_ptr(), factors.as_ptr(), search.as_ptr(),
                self.first_indices.as_ptr(), self.second_indices.as_ptr(), shape.batch, shape.width, shape.active,
                *ratio, *seed, step, i32::from(self.half_gradients),
                if fused { self.first.as_ptr() } else { std::ptr::null_mut() },
                self.second.as_ptr(), upstream.as_ptr(),
                if gather_samples { self.gradients.as_ptr() } else { std::ptr::null_mut() },
                shape.piece_rows, shape.threat_width, shape.ek_rows, &mut gathered, i32::from(self.byte_pre),
                self.active_rows.as_ref().map_or(std::ptr::null_mut(), I32Buffer::as_ptr), i32::from(self.window.steps != 0), if selected { 2 } else { i32::from(self.sample_from_l1) },
                i32::from(dirty && reuse), deferred_stacks) })?;
            true
        } else { false };
        if gathered == 0 {
            if sampled { self.active_rows = None; }
            ft_backward_pre(ctx, &self.first_indices, &self.first_gradient, &self.gradients, &self.bias_gradient,
                shape, self.half_gradients && !sampled, true, true, !sampled, self.active_rows.as_ref(), direct.then_some((&self.first, upstream, 0, self.byte_pre)), direct && reuse && dirty, deferred_stacks)?;
            ft_backward_pre(ctx, &self.second_indices, &self.second_gradient, &self.gradients, &self.bias_gradient,
                shape, self.half_gradients && !sampled, true, true, !sampled, self.active_rows.as_ref(), direct.then_some((&self.second, upstream, 1, self.byte_pre)), direct && reuse && dirty, deferred_stacks)?;
        }
        if self.window.interval == 1 { self.reduce_shared(ctx)?; }
        self.masked_gradients = reuse && (direct || gathered != 0);
        self.gradient_ready = true;
        Ok(())
    }

    fn reduce_shared(&self, ctx: &Context) -> Result<()> {
        let s = self.shape;
        check(unsafe { bulletou_sfnn2_packed_shared_gradient(ctx.as_ptr(), self.gradients.as_ptr(), s.width,
            s.threat_width, s.piece_rows, s.ek_rows, s.shared_piece_rows, i32::from(s.threat_factorizer),
            self.active_rows.as_ref().map_or(std::ptr::null_mut(), I32Buffer::as_ptr)) })?;
        if s.threat_square_factorize { self.square_op(ctx, &self.gradients, 2)?; }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn regularize(&self, ctx: &Context, rate: f32) -> Result<()> {
        self.prepare_norm(ctx, rate, false, None)
    }

    fn prepare_norm(&self, ctx: &Context, rate: f32, defer: bool, norm: Option<&F32Buffer>) -> Result<()> {
        let s = self.shape;
        if !defer { self.folded_valid.set(false); }
        check(unsafe { bulletou_sfnn2_norm_loss(ctx.as_ptr(), self.weights.as_ptr(), 0,
            s.width, s.threat_width, s.piece_rows, 216720, s.ek_rows + s.shared_piece_rows,
            if s.threat_square_factorize { 324 + 55584 } else if s.threat_factorizer { 324 } else { 0 }, rate, i32::from(defer),
            norm.map_or(std::ptr::null_mut(), F32Buffer::as_ptr)) })?;
        regularize_dense(ctx, &self.bias, s.width, rate)
    }

    pub(crate) fn validate_next_step(&self, params: RangerUpdateParams,
        groups: PackedFtOptimizerGroups, adamw: bool) -> Result<()> {
        let radam = params.radam;
        if radam.step == u64::MAX || self.optimizer_step.checked_add(1) != Some(radam.step) {
            return Err(CudaCppError::message("packed Threat FT optimizer step is not consecutive"));
        }
        let kind = optimizer_kind(params, adamw);
        if self.window.interval > 1 && (kind != PackedFtOptimizerKind::Ranger || params.sgd_momentum.is_some() || self.sampling.is_none()) {
            return Err(CudaCppError::message("FT interval requires Ranger and sampled gradients"));
        }
        if self.optimizer_kind.is_some_and(|existing| existing != kind) {
            return Err(CudaCppError::message("packed Threat FT optimizer kind cannot change"));
        }
        if [groups.piece_lr_mult, groups.threat_lr_mult, groups.physical_decay, groups.shared_decay]
                .into_iter().any(|v| !v.is_finite() || v < 0.0) {
            return Err(CudaCppError::message("unsupported packed Threat FT optimizer settings"));
        }
        params.validate()?;
        let s = self.shape;
        let p = s.piece_rows * s.width;
        let t = p + 216720 * s.threat_width;
        let e = t + s.ek_rows * s.width;
        let v = e + s.shared_piece_rows * s.width;
        let end = s.weight_elements()?;
        let q = if s.threat_square_factorize { v + 324*s.threat_width } else { end };
        let ranges = [(0, p, groups.piece_lr_mult, groups.physical_decay),
            (p, t, groups.threat_lr_mult, groups.physical_decay),
            (t, e, 1.0, groups.physical_decay), (e, v, 1.0, groups.shared_decay),
            (v, q, self.pair_mult, groups.shared_decay),
            (q, end, groups.threat_lr_mult * self.square_mult, groups.shared_decay)];
        // Validate all ranges before the first device mutation.
        for &(start, end, multiplier, decay) in &ranges {
            if start == end { continue; }
            if (end - start) % 4 == 0 && start % 4 != 0 {
                return Err(CudaCppError::message("unaligned packed Threat optimizer range"));
            }
            let mut p = params;
            p.radam.learning_rate *= multiplier;
            p.radam.decay = grouped_decay_for_kernel(p, decay, adamw);
            p.validate()?;
            if adamw { p.radam.adamw_kernel_params()?; }
        }
        Ok(())
    }

    /// Apply RAdam or AdamW to all packed groups.
    pub fn step(&mut self, ctx: &Context, radam: RAdamUpdateParams,
        groups: PackedFtOptimizerGroups, adamw: bool) -> Result<()> {
        self.step_with_params(ctx, RangerUpdateParams { radam, lookahead_period: u64::MAX,
            ..Default::default() }, groups, adamw)
    }

    pub(crate) fn step_with_params(&mut self, ctx: &Context, params: RangerUpdateParams,
        groups: PackedFtOptimizerGroups, adamw: bool) -> Result<()> {
        self.step_with_norm(ctx, params, groups, adamw, 0.0, None)
    }

    pub(super) fn step_with_norm(&mut self, ctx: &Context, params: RangerUpdateParams,
        groups: PackedFtOptimizerGroups, adamw: bool, rate: f32, norm: Option<&F32Buffer>) -> Result<()> {
        if !self.gradient_ready { return Err(CudaCppError::message("packed Threat FT update requires gradients")); }
        self.validate_next_step(params, groups, adamw)?;
        let kind = optimizer_kind(params, adamw);
        let s = self.shape;
        let p = s.piece_rows * s.width;
        let t = p + 216720 * s.threat_width;
        let e = t + s.ek_rows * s.width;
        let v = e + s.shared_piece_rows * s.width;
        let end = s.weight_elements()?;
        let q = if s.threat_square_factorize { v + 324*s.threat_width } else { end };
        let ranges = [(0, p, groups.piece_lr_mult, groups.physical_decay),
            (p, t, groups.threat_lr_mult, groups.physical_decay),
            (t, e, 1.0, groups.physical_decay), (e, v, 1.0, groups.shared_decay),
            (v, q, self.pair_mult, groups.shared_decay),
            (q, end, groups.threat_lr_mult * self.square_mult, groups.shared_decay)];
        let piece_end = p;
        let scale = params.update_scale()?;
        let close = self.window.interval == 1 || self.window.force || !scale.use_denom
            || params.should_lookahead()? || params.radam.step % self.window.interval == 0;
        let windowed = self.window.steps != 0 || !close;
        if self.window.interval > 1 && close { self.reduce_shared(ctx)?; }
        let can_pack = self.fused_norm(params, groups, adamw, rate);
        let fused = windowed || can_pack;
        if self.masked_gradients && (!fused || self.active_rows.is_none()) {
            return Err(CudaCppError::message("masked FT gradients require a masked update"));
        }
        // A dropped or partially failed update must not leave stale bits.
        // Unaligned ranges always take the ordinary path for this fixed shape.
        let mut live = self.live_moments.take();
        if !fused || std::env::var_os("BULLETOU_FT_MOMENT_REFERENCE").is_some() {
            live = None;
        } else if live.is_none() && ranges.iter().any(|&(a, b, _, _)| a < b && a % 128 == 0 && b % 128 == 0) {
            // All ones forces a full read on the first step, also after restore.
            live = Some(I32Buffer::from_host(ctx, &vec![-1; end / 128])?);
        }
        if close { self.folded_valid.set(false); }
        if rate != 0.0 { self.prepare_norm(ctx, rate, fused, norm)?; }
        self.gradient_ready = false;
        if windowed {
            if self.window.products.is_none() { self.window.products = Some(F32Buffer::new(ctx, s.width)?); }
            check(unsafe { bulletou_sfnn2_window_norm(ctx.as_ptr(), self.window.products.as_ref().unwrap().as_ptr(),
                s.width, i32::from(self.window.steps == 0), i32::from(rate != 0.0)) })?;
            if self.window.steps == 0 {
                self.window.rates.fill(0.0);
                self.window.decay.fill(1.0);
            }
            self.window.steps += 1;
        }
        // The factorizer gradients were reduced before the update. Update
        // shared rows first so both physical groups see the new partners.
        // An open window still reuses the previous pack. Only rebuild on close.
        self.window.updated_pack = None;
        // Match the actual forward cache, including the precision chosen
        // after a QAT transition. A fallback may have no pack at all.
        let next = self.clipped_cache.as_ref().zip(norm).zip(self.window.cache).filter(|((_, sums), key)| {
            can_pack && close && key.1 == sums.as_ptr() as usize
                && live.is_some() && s.width % 128 == 0 && s.threat_width % 128 == 0
                && std::env::var_os("BULLETOU_FT_UPDATE_PACK_REFERENCE").is_none()
        });
        let order = if next.is_some() { [3, 4, 5, 2, 0, 1] } else { [0, 1, 2, 3, 4, 5] };
        for id in order {
            let (start, end, multiplier, decay) = ranges[id];
            if start == end { continue; }
            let mut p = params;
            p.radam.learning_rate *= multiplier;
            p.radam.decay = grouped_decay_for_kernel(p, decay, adamw);
            let coefficients = if windowed {
                let lr = p.radam.learning_rate * scale.step_size;
                self.window.rates[id] += lr;
                self.window.decay[id] *= (-p.kernel_decay()).mul_add(lr, 1.0);
                if !close { continue; }
                Some(self.window.coefficients(id, p))
            } else { None };
            let stride = if !fused { 0 } else if (start >= piece_end && start < t) || start >= v { s.threat_width } else { s.width };
            // Shared gradients combine multiple rows and have no corresponding input bit.
            let active = self.active_rows.as_ref().filter(|_| fused && start < e).map(|rows| {
                (rows, if start == 0 { 0 } else if start == piece_end { s.piece_rows } else { s.piece_rows + 216720 })
            });
            ranger_update_device_range_norm(ctx, p, RangerDeviceStateMut {
                gradients: &self.gradients, weights: &self.weights,
                momentum: &self.weight_optimizer.momentum, velocity: &self.weight_optimizer.velocity,
                slow_params: &self.weight_optimizer.slow_params,
            }, self.half_moments.as_ref(), adamw, start, end - start, stride, s.width,
                live.as_ref().filter(|_| start % 128 == 0 && end % 128 == 0), active,
                coefficients.as_ref().zip(self.window.products.as_ref()), self.masked_gradients,
                next.filter(|_| id < 2).map(|((cache, partial), (float_bits, _))| super::FtNextPack {
                    cache, partial, float_bits,
                    partner_start: if id == 0 { e } else { v },
                    shared_rows: if id == 0 { s.shared_piece_rows } else if s.threat_factorizer { 324 } else { 0 },
                }))?;
        }
        let mut bias_params = params;
        bias_params.radam.decay = 0.0;
        ranger_update_device_with_half_moments_mode(ctx, bias_params, RangerDeviceStateMut {
            gradients: &self.bias_gradient, weights: &self.bias,
            momentum: &self.bias_optimizer.momentum, velocity: &self.bias_optimizer.velocity,
            slow_params: &self.bias_optimizer.slow_params,
        }, None, adamw)?;
        if close { self.window.steps = 0; }
        self.window.updated_pack = next.map(|(_, key)| key);
        self.live_moments = live;
        self.gradients_cleared = !self.masked_gradients;
        self.optimizer_step = params.radam.step;
        self.optimizer_kind = Some(kind);
        Ok(())
    }
}

/// Preactivation for one perspective, optionally using SFNNv20 fake quantization.
pub fn ft_accumulate(ctx: &Context, indices: &I32Buffer, weights: &F32Buffer, bias: &F32Buffer,
    output: &F32Buffer, s: PackedFtShape) -> Result<()> {
    if s.threat_square_factorize { return Err(CudaCppError::message("square factors require PackedFtRunner")); }
    ft_accumulate_mode(ctx, indices, weights, bias, output, s, i32::from(s.fake_quant), false)
}

fn ft_accumulate_mode(ctx: &Context, indices: &I32Buffer, weights: &F32Buffer, bias: &F32Buffer,
    output: &F32Buffer, s: PackedFtShape, mode: i32, trailing_padding: bool) -> Result<()> {
    ft_accumulate_mode_cached(ctx, indices, weights, bias, output, s, mode, trailing_padding, 0)
}

fn ft_accumulate_mode_cached(ctx: &Context, indices: &I32Buffer, weights: &F32Buffer, bias: &F32Buffer,
    output: &F32Buffer, s: PackedFtShape, mode: i32, trailing_padding: bool, cache_flags: i32) -> Result<()> {
    check(unsafe { bulletou_sfnn2_packed_ft_accumulate(ctx.as_ptr(), indices.as_ptr(), weights.as_ptr(),
        bias.as_ptr(), output.as_ptr(), s.batch, s.active, s.width, s.threat_width, s.piece_rows,
        s.ek_rows, s.shared_piece_rows, i32::from(s.threat_factorizer), mode, i32::from(trailing_padding),
        i32::from(cache_flags & 1 != 0), i32::from(cache_flags & 2 != 0), i32::from(cache_flags & 4 != 0)) })
}

/// Accumulate unquantized preactivation gradients; caller clears both outputs.
pub fn ft_backward(ctx: &Context, indices: &I32Buffer, upstream: &F32Buffer, gradients: &F32Buffer,
    bias_gradient: &F32Buffer, s: PackedFtShape) -> Result<()> {
    if s.threat_square_factorize { return Err(CudaCppError::message("square factors require PackedFtRunner")); }
    ft_backward_mode(ctx, indices, upstream, gradients, bias_gradient, s, false, false, false, true)
}

fn ft_backward_mode(ctx: &Context, indices: &I32Buffer, upstream: &F32Buffer, gradients: &F32Buffer,
    bias_gradient: &F32Buffer, s: PackedFtShape, half_grad: bool, trailing_padding: bool, defer_shared: bool, compute_bias: bool) -> Result<()> {
    ft_backward_pre(ctx, indices, upstream, gradients, bias_gradient, s, half_grad, trailing_padding, defer_shared, compute_bias, None, None, false, 0)
}

fn ft_backward_pre(ctx: &Context, indices: &I32Buffer, upstream: &F32Buffer, gradients: &F32Buffer,
    bias_gradient: &F32Buffer, s: PackedFtShape, half_grad: bool, trailing_padding: bool, defer_shared: bool,
    compute_bias: bool, active_rows: Option<&I32Buffer>, activation: Option<(&F32Buffer, &F32Buffer, i32, bool)>,
    reuse_gradients: bool, deferred_stacks: i32) -> Result<()> {
    let (pre, incoming, side, bytes) = activation.map_or((std::ptr::null_mut(), std::ptr::null_mut(), 0, false),
        |(p, g, side, bytes)| (p.as_ptr(), g.as_ptr(), side, bytes));
    check(unsafe { bulletou_sfnn2_packed_ft_backward(ctx.as_ptr(), indices.as_ptr(), upstream.as_ptr(),
        gradients.as_ptr(), bias_gradient.as_ptr(), s.batch, s.active, s.width, s.threat_width, s.piece_rows,
        s.ek_rows, s.shared_piece_rows, i32::from(s.threat_factorizer), i32::from(half_grad), i32::from(trailing_padding), i32::from(defer_shared), i32::from(compute_bias), pre, incoming, side, i32::from(bytes),
        active_rows.map_or(std::ptr::null_mut(), I32Buffer::as_ptr), i32::from(reuse_gradients), deferred_stacks) })
}

pub fn activate(ctx: &Context, first: &F32Buffer, second: &F32Buffer, output: &F32Buffer,
    batch: usize, width: usize, fake_quant: bool) -> Result<()> {
    check(unsafe { bulletou_sfnn2_packed_ft_activation(ctx.as_ptr(), first.as_ptr(), second.as_ptr(),
        std::ptr::null_mut(), output.as_ptr(), std::ptr::null_mut(), std::ptr::null_mut(), batch, width, i32::from(fake_quant), 0) })
}

pub fn activation_backward(ctx: &Context, first: &F32Buffer, second: &F32Buffer, upstream: &F32Buffer,
    first_grad: &F32Buffer, second_grad: &F32Buffer, batch: usize, width: usize) -> Result<()> {
    activation_backward_mode(ctx, first, second, upstream, first_grad, second_grad, batch, width, false)
}

fn activation_backward_mode(ctx: &Context, first: &F32Buffer, second: &F32Buffer, upstream: &F32Buffer,
    first_grad: &F32Buffer, second_grad: &F32Buffer, batch: usize, width: usize, bytes: bool) -> Result<()> {
    check(unsafe { bulletou_sfnn2_packed_ft_activation(ctx.as_ptr(), first.as_ptr(), second.as_ptr(),
        upstream.as_ptr(), std::ptr::null_mut(), first_grad.as_ptr(), second_grad.as_ptr(), batch, width, 0, i32::from(bytes)) })
}

/// A contiguous interval of physical rows and its shared rows in one buffer.
/// `physical_offset` points to the interval's first row, already including
/// `first * threat_width`; `shared_offset` points to pair zero.
#[derive(Debug, Clone, Copy)]
pub struct PackedRows {
    pub first: usize,
    pub rows: usize,
    pub width: usize,
    pub threat_width: usize,
    pub physical_offset: usize,
    pub shared_offset: Option<usize>,
}

pub fn expand_packed(ctx: &Context, packed: &F32Buffer, output: &F32Buffer, s: PackedRows) -> Result<()> {
    check(unsafe { bulletou_sfnn2_threat_expand_packed(ctx.as_ptr(), packed.as_ptr(), output.as_ptr(),
        s.first, s.rows, s.width, s.threat_width, s.physical_offset,
        s.shared_offset.unwrap_or(0), i32::from(s.shared_offset.is_some())) })
}

pub fn accumulate_packed(ctx: &Context, upstream: &F32Buffer, packed: &F32Buffer, s: PackedRows) -> Result<()> {
    check(unsafe { bulletou_sfnn2_threat_accumulate_packed(ctx.as_ptr(), upstream.as_ptr(), packed.as_ptr(),
        s.first, s.rows, s.width, s.threat_width, s.physical_offset,
        s.shared_offset.unwrap_or(0), i32::from(s.shared_offset.is_some())) })
}

pub fn clip_packed(ctx: &Context, packed: &F32Buffer, s: PackedRows) -> Result<()> {
    check(unsafe { bulletou_sfnn2_threat_clip_packed(ctx.as_ptr(), packed.as_ptr(), s.first, s.rows,
        s.width, s.threat_width, s.physical_offset, s.shared_offset.unwrap_or(0),
        i32::from(s.shared_offset.is_some())) })
}

/// Clip each folded weight to the SFNNv20 i8 interval, changing physical rows only.
pub fn clip(ctx: &Context, physical: &F32Buffer, shared: Option<&F32Buffer>,
    first: usize, rows: usize, width: usize, threat_width: usize) -> Result<()> {
    check(unsafe { bulletou_sfnn2_threat_clip(ctx.as_ptr(), physical.as_ptr(),
        shared.map_or(std::ptr::null_mut(), |v| v.as_ptr()), first, rows, width, threat_width) })
}

/// Expand a contiguous slice of compact Threat rows into full-width folded rows.
/// `physical` starts at `first`; `shared` contains all 324 pair rows if enabled.
pub fn expand(ctx: &Context, physical: &F32Buffer, shared: Option<&F32Buffer>, output: &F32Buffer,
    first: usize, rows: usize, width: usize, threat_width: usize) -> Result<()> {
    check(unsafe { bulletou_sfnn2_threat_expand(ctx.as_ptr(), physical.as_ptr(),
        shared.map_or(std::ptr::null_mut(), |v| v.as_ptr()), output.as_ptr(),
        first, rows, width, threat_width) })
}

/// Add full-width gradients to compact physical and optional shared gradients.
/// The caller owns initialisation and clearing of both output buffers.
pub fn accumulate(ctx: &Context, upstream: &F32Buffer, physical: &F32Buffer, shared: Option<&F32Buffer>,
    first: usize, rows: usize, width: usize, threat_width: usize) -> Result<()> {
    check(unsafe { bulletou_sfnn2_threat_accumulate(ctx.as_ptr(), upstream.as_ptr(), physical.as_ptr(),
        shared.map_or(std::ptr::null_mut(), |v| v.as_ptr()), first, rows, width, threat_width) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(windows)]
    unsafe extern "C" { fn _putenv_s(name: *const std::ffi::c_char, value: *const std::ffi::c_char) -> i32; }

    fn set_native_test_env(name: &str, enabled: bool) {
        #[cfg(windows)] {
            let name = std::ffi::CString::new(name).unwrap();
            let value = std::ffi::CString::new(if enabled { "1" } else { "" }).unwrap();
            // C++ uses CRT getenv; Rust's Windows environment update alone need
            // not update the CRT environment read by the CUDA backend.
            assert_eq!(unsafe { _putenv_s(name.as_ptr(), value.as_ptr()) }, 0);
        }
        #[cfg(not(windows))] unsafe {
            if enabled { std::env::set_var(name, "1"); } else { std::env::remove_var(name); }
        }
    }

    unsafe extern "C" {
        fn bulletou_test_packed_half_piece_cache(ctx: *mut ffi::BulletOuCudaCppContext,
            weights: *mut ffi::BulletOuCudaCppF32Buffer, cache: *mut ffi::BulletOuCudaCppF32Buffer,
            piece_rows: usize, width: usize, threat_width: usize, ek_rows: usize, shared_piece_rows: usize) -> i32;
        fn bulletou_test_packed_ft_half_cached(ctx: *mut ffi::BulletOuCudaCppContext,
            indices: *mut ffi::BulletOuCudaCppI32Buffer, weights: *mut ffi::BulletOuCudaCppF32Buffer,
            bias: *mut ffi::BulletOuCudaCppF32Buffer, cache: *mut ffi::BulletOuCudaCppF32Buffer,
            output: *mut ffi::BulletOuCudaCppF32Buffer, batch: usize, active: usize, width: usize,
            threat_width: usize, piece_rows: usize, ek_rows: usize, shared_piece_rows: usize,
            has_threat_shared: i32) -> i32;
        fn bulletou_test_packed_half_threat_cache(ctx: *mut ffi::BulletOuCudaCppContext,
            weights: *mut ffi::BulletOuCudaCppF32Buffer, cache: *mut ffi::BulletOuCudaCppF32Buffer,
            piece_rows: usize, width: usize, threat_width: usize, ek_rows: usize, shared_piece_rows: usize,
            has_threat_shared: i32) -> i32;
        fn bulletou_test_packed_ft_both_cached(ctx: *mut ffi::BulletOuCudaCppContext,
            indices: *mut ffi::BulletOuCudaCppI32Buffer, weights: *mut ffi::BulletOuCudaCppF32Buffer,
            bias: *mut ffi::BulletOuCudaCppF32Buffer, piece_cache: *mut ffi::BulletOuCudaCppF32Buffer,
            threat_cache: *mut ffi::BulletOuCudaCppF32Buffer, output: *mut ffi::BulletOuCudaCppF32Buffer,
            batch: usize, active: usize, width: usize, threat_width: usize, piece_rows: usize, ek_rows: usize,
            shared_piece_rows: usize, has_threat_shared: i32) -> i32;
        fn bulletou_test_packed_ft_f32_cached(ctx: *mut ffi::BulletOuCudaCppContext,
            indices: *mut ffi::BulletOuCudaCppI32Buffer, weights: *mut ffi::BulletOuCudaCppF32Buffer,
            bias: *mut ffi::BulletOuCudaCppF32Buffer, cache: *mut ffi::BulletOuCudaCppF32Buffer,
            output: *mut ffi::BulletOuCudaCppF32Buffer, batch: usize, active: usize, width: usize,
            threat_width: usize, piece_rows: usize, ek_rows: usize, shared_piece_rows: usize,
            has_threat_shared: i32) -> i32;
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn delayed_ft_qat_cached_columns_match_reference() {
        let ctx = Context::new(0).unwrap();
        for (width, tw, factor, active) in [(256, 56, true, 4), (128, 128, false, 4), (384, 136, true, 67)] {
            let s = PackedFtShape { batch: 4097, active, width, threat_width: tw, piece_rows: 5,
                ek_rows: 1, shared_piece_rows: 1, threat_factorizer: factor, threat_square_factorize: false, fake_quant: false };
            let w: Vec<_> = (0..s.weight_elements().unwrap()).map(|i| ((i*37 % 101) as f32 - 50.0)*0.0123).collect();
            let mut r = PackedFtRunner::new(&ctx, s, &w, &vec![0.013; width]).unwrap();
            r.set_i8_clamp(true);
            // Exercise every possible terminator lane, an entire group of
            // Threat rows, and an EK row after that group in the short tail.
            let rows: Vec<_> = (0..s.batch).flat_map(|i| {
                let len = if active == 4 { 3 + i%2 } else { i%(active+1) };
                (0..active).map(move |j| match j {
                    _ if j >= len => -1,
                    0 => (i%5) as i32,
                    2 | 64 => 216725,
                    3 => 216724,
                    _ => (5+i+j) as i32,
                })
            }).collect();
            unsafe { r.forward_validated_packed24(&ctx, &rows, &rows, active, None, false, None, false, true) }.unwrap();
            assert!(r.clipped_cache.is_some());
            let activated = r.output.download(&ctx).unwrap();
            activate(&ctx, &r.first, &r.second, &r.output, s.batch, width, false).unwrap();
            assert_eq!(activated, r.output.download(&ctx).unwrap());
            r.discard_pending();
            let sums = F32Buffer::new(&ctx, width * 256).unwrap();
            unsafe { r.forward_validated_packed24(&ctx, &rows, &rows, active, None, false, Some(&sums), false, true) }.unwrap();
            assert_eq!(activated, r.output.download(&ctx).unwrap());
            let reference = F32Buffer::new(&ctx, s.batch * width).unwrap();
            ft_accumulate_mode(&ctx, &r.first_indices, &r.weights, &r.bias, &reference, s, 3, true).unwrap();
            let expected = reference.download(&ctx).unwrap();
            let actual = r.first.download(&ctx).unwrap();
            assert!(actual.iter().zip(expected).all(|(a,b)| a.to_bits() == b.to_bits()));
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn king_groups_preserve_both_views_before_and_during_qat() {
        let ctx = Context::new(0).unwrap();
        let s = PackedFtShape { batch: 8193, active: 4, width: 256, threat_width: 56,
            piece_rows: 73305, ek_rows: 1, shared_piece_rows: 1629, threat_factorizer: true, threat_square_factorize: false, fake_quant: false };
        let weights: Vec<_> = (0..s.weight_elements().unwrap())
            .map(|i| ((i * 37 % 101) as f32 - 50.) * 0.0123).collect();
        let mut r = PackedFtRunner::new(&ctx, s, &weights, &[0.013; 256]).unwrap();
        r.set_i8_clamp(true);
        let first: Vec<_> = (0..s.batch as i32).flat_map(|i| {
            let piece = (i % 45) * 1629 + i % 1629;
            match i % 7 {
                0 => [73305 + i, piece, 290025, -1],
                1 => [-1; 4],
                _ => [piece, 73305 + i, 290025, 73304],
            }
        }).collect();
        let mut second = first.clone();
        second.rotate_left(4);
        let sums = F32Buffer::new(&ctx, s.width * 256).unwrap();
        for norm in [None, Some(&sums)] {
            unsafe { r.forward_validated_packed24(&ctx, &first, &second, 4, None, false, norm, false, true) }.unwrap();
            let reference = F32Buffer::new(&ctx, s.batch * s.width).unwrap();
            for (ids, pre) in [(&r.first_indices, &r.first), (&r.second_indices, &r.second)] {
                ft_accumulate_mode(&ctx, ids, &r.weights, &r.bias, &reference, s, 3, true).unwrap();
                assert_eq!(pre.download(&ctx).unwrap(), reference.download(&ctx).unwrap());
            }
            let output = r.output.download(&ctx).unwrap();
            activate(&ctx, &r.first, &r.second, &r.output, s.batch, s.width, false).unwrap();
            assert_eq!(output, r.output.download(&ctx).unwrap());
            r.discard_pending();
        }
        // Start QAT with a freshly allocated int8 cache. Compare against the
        // same kernel without permutation scratch, including the final partial block.
        r.set_fake_quant(true).unwrap();
        let words = ((s.piece_rows + s.ek_rows) * s.width + 216720 * s.threat_width) / 4;
        for bytes in [false, true] {
            r.byte_pre_enabled = bytes;
            let mut snapshot = |grouped: bool| {
                r.clipped_cache = if grouped { None } else { Some(F32Buffer::new(&ctx, words).unwrap()) };
                unsafe { r.forward_validated_packed24(&ctx, &first, &second, 4, None, false, Some(&sums), bytes, false) }.unwrap();
                assert_eq!(r.clipped_cache.as_ref().unwrap().len(), if grouped { words + s.batch + 46 } else { words });
                let result = [&r.first, &r.second, &r.output].map(|buf| {
                    let mut host = vec![0.0f32; s.batch * s.width / if bytes { 4 } else { 1 }];
                    buf.download_prefix(&ctx, &mut host).unwrap();
                    host.into_iter().map(f32::to_bits).collect::<Vec<_>>()
                });
                r.discard_pending();
                result
            };
            assert!(snapshot(true) == snapshot(false));
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn delayed_ft_qat_half_cache_rounds_only_merged_weights() {
        let ctx = Context::new(0).unwrap();
        let s = PackedFtShape { batch: 4096, active: 2, width: 128, threat_width: 8, piece_rows: 1,
            ek_rows: 0, shared_piece_rows: 1, threat_factorizer: true, threat_square_factorize: false, fake_quant: false };
        let mut w = vec![0.; s.weight_elements().unwrap()];
        let shared = 128 + 216720*8;
        // 0.25 plus 0.625 ulp rounds up after merging. 0.75 is clipped.
        w[0] = 0.25;
        w[shared] = 0.625/4096.;
        w[1] = 0.75;
        w[128] = -0.125;
        w[shared+128] = -0.625/8192.;
        w[128+4] = 0.25;
        let mut r = PackedFtRunner::new(&ctx, s, &w, &[0.00001;128]).unwrap();
        r.set_i8_clamp(true);
        r.half_forward = true;
        r.set_half_gradients(true);
        let rows = [0,1].repeat(s.batch);
        let sums = F32Buffer::new(&ctx, 128*256).unwrap();
        for norm in [None, Some(&sums)] {
            unsafe { r.forward_validated_packed24(&ctx,&rows,&rows,2,None,false,norm,false,true) }.unwrap();
            let pre = r.first.download(&ctx).unwrap();
            assert_eq!(pre[0], (0.00001f32+(0.25+1./4096.))-(0.125+1./8192.));
            assert_eq!(pre[1], 0.00001f32+127./256.);
            assert_eq!(pre[64], 0.00001f32+0.25);
            assert_eq!(pre[4], 0.00001f32);
            r.discard_pending();
        }
        assert_eq!(r.weights.download(&ctx).unwrap(),w);
        r.set_half_gradients(false);
        unsafe { r.forward_validated_packed24(&ctx,&rows,&rows,2,None,false,None,false,true) }.unwrap();
        assert_eq!(r.first.download(&ctx).unwrap()[0], (0.00001f32+(0.25+0.625/4096.))-(0.125+0.625/8192.));
        r.discard_pending();
        r.set_fake_quant(true).unwrap();
        r.forward(&ctx,&rows,&rows).unwrap();
        assert!(r.uses_i8_pack());
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn delayed_ft_qat_clips_merged_weights_without_rounding() {
        let ctx = Context::new(0).unwrap();
        for tw in [8, 16] {
            let shape = PackedFtShape { batch: 1, active: 1, width: 16, threat_width: tw,
                piece_rows: 1, ek_rows: 0, shared_piece_rows: 1, threat_factorizer: false, threat_square_factorize: false, fake_quant: false };
            let mut w = vec![0.0; shape.weight_elements().unwrap()];
            w[0] = 0.3;
            w[1] = 0.001;
            w[16] = -0.7;
            w[17] = -0.001;
            w[16 + 216720 * tw] = 0.3;
            let mut r = PackedFtRunner::new(&ctx, shape, &w, &[0.0001; 16]).unwrap();
            r.set_i8_clamp(true);
            unsafe { r.forward_validated_packed24(&ctx, &[0], &[1], 1, None, false, None, false, true) }.unwrap();
            let limit = 127.0 / 256.0;
            assert_eq!(&r.first.download(&ctx).unwrap()[..2], &[limit + 0.0001, 0.001 + 0.0001]);
            assert_eq!(&r.second.download(&ctx).unwrap()[..2], &[-limit + 0.0001, -0.001 + 0.0001]);
            r.discard_pending();
            r.set_fake_quant(true).unwrap();
            r.forward(&ctx, &[0], &[1]).unwrap();
            assert!(r.uses_i8_pack());
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn tiled_i8_piece_prefix_matches_integer_with_mixed_tails() {
        let ctx = Context::new(0).unwrap();
        // A warp covers 256 units. Include a full-width tile, a boundary
        // inside the second tile, and tiles with no Threat columns.
        for (width, threat_width) in [(256, 256), (1024, 264), (1024, 8), (1536, 8), (2048, 8), (2304, 8)] {
            let shape = PackedFtShape { batch: 8, active: 97, width, threat_width,
                piece_rows: 40, ek_rows: 1, shared_piece_rows: 0, threat_factorizer: false, threat_square_factorize: false, fake_quant: true };
            let mut weights = vec![0.; shape.weight_elements().unwrap()];
            for (i, x) in weights.iter_mut().enumerate() {
                *x = ((i * 37 % 253) as f32 - 126.) / 256.;
            }
            let mut rows = vec![-1; shape.batch * shape.active];
            for (j, row) in rows.chunks_mut(shape.active).enumerate() {
                for i in 0..[31, 32, 33, 40, 40, 40, 40, 40][j] { row[i] = i as i32; }
                if j >= 3 { row[40..42].copy_from_slice(&[40, 216760]); }
                if j == 4 { row.swap(0, 40); }
                if j >= 5 {
                    // A Threat-only group followed by EK and piece rows.
                    // Cover a terminator at lane 0 and a final one-lane group.
                    row[40..96].fill(40);
                    if j >= 6 { row[96] = 216760; }
                    if j == 7 { row.swap(0, 65); }
                }
            }
            let mut other = rows.clone();
            other.rotate_left(shape.active);
            let mut ft = PackedFtRunner::new(&ctx, shape, &weights, &vec![0.25; width]).unwrap();
            let expected = ft.forward_integer(&ctx, &rows, &other).unwrap().download(&ctx).unwrap();
            let pre = ft.first.download(&ctx).unwrap();
            ft.set_i8_clamp(true);
            for bytes in [false, true] {
                ft.byte_pre_enabled = bytes;
                let actual = ft.forward(&ctx, &rows, &other).unwrap().download(&ctx).unwrap();
                assert_eq!(actual, expected);
                if !bytes { assert_eq!(ft.first.download(&ctx).unwrap(), pre); }
                ft.discard_pending();
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn updated_ft_pack_matches_rebuild_after_ranger_and_lookahead() {
        let ctx = Context::new(0).unwrap();
        for (half, factor, tw, bits) in [
            (true, true, 128, 0), (false, false, 256, 0),
            (true, true, 128, 32), (false, false, 128, 32), (true, true, 128, 16),
        ] {
            let batch = if bits == 0 { 1024 } else { 4096 };
            let shape = PackedFtShape { batch, active: 2, width: 256, threat_width: tw,
                piece_rows: 513, ek_rows: 1, shared_piece_rows: if factor { 2 } else { 0 },
                threat_factorizer: factor, threat_square_factorize: false, fake_quant: bits == 0 };
            let host: Vec<_> = (0..shape.weight_elements().unwrap())
                .map(|i| (i%37) as f32 * 0.001 - 0.015).collect();
            let mut ft = PackedFtRunner::new(&ctx, shape, &host, &[0.25; 256]).unwrap();
            ft.set_i8_clamp(true);
            ft.set_half_moments(&ctx, half).unwrap();
            let mut reference = PackedFtRunner::new(&ctx, shape, &host, &[0.25; 256]).unwrap();
            reference.set_i8_clamp(true);
            reference.set_half_moments(&ctx, half).unwrap();
            let norm = F32Buffer::new(&ctx, shape.width * 256).unwrap();
            for runner in [&mut ft,&mut reference] {
                runner.half_forward = bits == 16;
                runner.set_half_gradients(bits == 16);
            }
            let ref_norm = F32Buffer::new(&ctx, shape.width * 256).unwrap();
            let mut grad = vec![0.0; batch*shape.width];
            grad[..shape.width].fill(0.00001);
            let dy = F32Buffer::from_host(&ctx, &grad).unwrap();
            let a = [0,513].repeat(batch);
            let b = [217232,217233].repeat(batch);
            let groups = PackedFtOptimizerGroups { piece_lr_mult: 0.25, threat_lr_mult: 0.5,
                physical_decay: 0.02, shared_decay: 0.01 };
            let forward = |ft: &mut PackedFtRunner| unsafe {
                ft.forward_validated_packed24(&ctx, &a, &b, 2,
                    None, false, Some(&norm), false, bits != 0).unwrap().download(&ctx).unwrap()
            };
            forward(&mut ft);
            for step in 1..=9 {
                if step == 4 {
                    for runner in [&mut ft, &mut reference] {
                        runner.set_gradient_sampling(&ctx, 0.5, 42).unwrap();
                        runner.set_update_interval(3, false).unwrap();
                    }
                }
                ft.backward(&ctx, &dy).unwrap();
                let partial = (step >= 4).then_some(&ref_norm);
                unsafe { reference.forward_validated_packed24(&ctx, &a, &b, 2, None, false, partial, false, bits != 0) }.unwrap();
                reference.backward(&ctx, &dy).unwrap();
                let params = RangerUpdateParams { radam: RAdamUpdateParams { step,
                    learning_rate: 0.005, ..Default::default() },
                    lookahead_period: if step <= 3 { 2 } else { 6 }, ..Default::default() };
                // Keep the same norm reduction for sampled updates, but force a separate pack.
                reference.window.cache = None;
                reference.step_with_norm(&ctx, params, groups, false, 0.001, partial).unwrap();
                ft.step_with_norm(&ctx, params, groups, false, 0.001, Some(&norm)).unwrap();
                if matches!(step, 7 | 8) {
                    assert!(ft.window.updated_pack.is_none());
                    forward(&mut ft);
                    continue;
                }
                {
                    let a = ft.snapshot(&ctx).unwrap();
                    let b = reference.snapshot(&ctx).unwrap();
                    assert!(a == b, "optimizer state differs at {step}, half={half}, bits={bits}");
                }
                if std::env::var_os("BULLETOU_FT_UPDATE_PACK_REFERENCE").is_none()
                    && std::env::var_os("BULLETOU_FT_NORM_REFERENCE").is_none()
                    && std::env::var_os("BULLETOU_FT_MOMENT_REFERENCE").is_none() {
                    assert_eq!(ft.window.updated_pack.map(|k| k.0), Some(bits));
                }
                if step == 3 {
                    ft.clip_weights(&ctx).unwrap();
                    reference.clip_weights(&ctx).unwrap();
                    assert!(ft.window.updated_pack.is_none());
                }
                let actual = forward(&mut ft);
                let sums = norm.download(&ctx).unwrap();
                let bytes = ft.clipped_cache.as_ref().unwrap().download(&ctx).unwrap();
                ft.discard_pending();
                assert_eq!(actual, forward(&mut ft));
                assert!(sums.iter().zip(norm.download(&ctx).unwrap()).all(|(a,b)| a.to_bits() == b.to_bits()));
                assert!(bytes.iter().zip(ft.clipped_cache.as_ref().unwrap().download(&ctx).unwrap())
                    .all(|(a,b)| a.to_bits() == b.to_bits()));
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn packed_ranger_fused_norm_matches_separate_steps() {
        compare_packed_norm(false, true);
        compare_packed_norm(true, true);
        compare_packed_norm(true, false);
    }

    fn compare_packed_norm(pack: bool, factor: bool) {
        let ctx = Context::new(0).unwrap();
        let shape = PackedFtShape { batch: 1, active: 2, width: 16, threat_width: if factor { 8 } else { 16 },
            piece_rows: if pack { 513 } else { 512 }, ek_rows: 1, shared_piece_rows: if factor { 2 } else { 0 },
            threat_factorizer: factor, threat_square_factorize: false, fake_quant: pack };
        let sums = pack.then(|| F32Buffer::new(&ctx, shape.width * 256).unwrap());
        let groups = PackedFtOptimizerGroups { piece_lr_mult: 0.25, threat_lr_mult: 0.5,
            physical_decay: 0.02, shared_decay: 0.01 };
        let host: Vec<_> = (0..shape.weight_elements().unwrap()).map(|i| (i%37) as f32 * 0.001 - 0.015).collect();
        for half in [false, true] {
            let mut a = PackedFtRunner::new(&ctx, shape, &host, &[0.; 16]).unwrap();
            let mut b = PackedFtRunner::new(&ctx, shape, &host, &[0.; 16]).unwrap();
            for ft in [&mut a, &mut b] { ft.set_half_moments(&ctx, half).unwrap(); }
            for step in 1..=7 {
                if pack {
                    a.set_i8_clamp(true);
                    b.set_i8_clamp(true);
                    let first = [0, 513];
                    let second = [217232, 217233]; // last Threat and EK
                    let reference = a.forward(&ctx, &first, &second).unwrap().download(&ctx).unwrap();
                    let actual = unsafe { b.forward_validated_packed24(&ctx, &first, &second, 2,
                        None, false, sums.as_ref(), false, false) }.unwrap().download(&ctx).unwrap();
                    assert_eq!(reference, actual);
                    assert!(a.clipped_cache.as_ref().unwrap().download(&ctx).unwrap().iter().map(|v| v.to_bits())
                        .eq(b.clipped_cache.as_ref().unwrap().download(&ctx).unwrap().iter().map(|v| v.to_bits())));
                    a.discard_pending();
                    b.discard_pending();
                }
                let params = RangerUpdateParams { radam: RAdamUpdateParams { step,
                    learning_rate: 0.0005, beta1: 0.99, ..Default::default() }, ..Default::default() };
                // Include untouched rows and rows whose previous momentum
                // still matters after the gradient becomes zero.
                let mut gradients = host.clone();
                gradients[..128].fill(0.);
                // The first warp starts empty, then one lane becomes live.
                // Exercise an independent mask word in the Threat range too.
                let start = shape.piece_rows * shape.width;
                gradients[start..start+128].fill(0.);
                if half && step == 1 {
                    // FP32 updates are nonzero, but the scaled FP16 values
                    // round to +0 and -0. Only the latter needs a live bit.
                    gradients[4] = 1.0e-16;
                    gradients[8] = -1.0e-16;
                }
                if step == 3 {
                    gradients[36] = 0.001;
                    gradients[start+124] = -0.001;
                }
                let mut active = vec![1; shape.piece_rows + 216720 + shape.ek_rows];
                if step > 2 {
                    gradients[128..256].fill(0.);
                    active[128/shape.width..256/shape.width].fill(0);
                }
                if step != 3 {
                    active[..128/shape.width].fill(0);
                    if half && step == 1 { active[0] = 1; }
                    active[shape.piece_rows..shape.piece_rows + 128/shape.threat_width].fill(0);
                }
                b.active_rows = Some(I32Buffer::from_host(&ctx, &active).unwrap());
                gradients[256..260].fill(-0.0);
                for ft in [&mut a, &mut b] {
                    ft.gradients.upload(&ctx, &gradients).unwrap();
                    ft.bias_gradient.upload(&ctx, &[0.; 16]).unwrap();
                    ft.gradient_ready = true;
                }
                // During warmup the norm multiplier can round to one. With no
                // decay, untouched vectors must then retain their exact bits.
                let (rate, groups) = if step == 2 {
                    (7e-9, PackedFtOptimizerGroups { physical_decay: 0., shared_decay: 0., ..groups })
                } else { (0.001, groups) };
                a.regularize(&ctx, rate).unwrap();
                a.step_with_params(&ctx, params, groups, false).unwrap();
                b.step_with_norm(&ctx, params, groups, false, rate, sums.as_ref()).unwrap();
                if !pack && std::env::var_os("BULLETOU_FT_MOMENT_REFERENCE").is_none()
                    && std::env::var_os("BULLETOU_FT_NORM_REFERENCE").is_none() {
                    let bits = b.live_moments.as_ref().unwrap().download(&ctx).unwrap();
                    let first = if half && step == 1 { 1 << 2 } else if step < 3 { 0 } else { 1 << 9 };
                    assert_eq!(bits[0], first);
                    assert_eq!(bits[start/128], if step < 3 { 0 } else { i32::MIN });
                    if !half && step == 4 {
                        let saved = b.snapshot(&ctx).unwrap();
                        assert!(saved == a.snapshot(&ctx).unwrap());
                        b.restore_snapshot(&ctx, &saved).unwrap();
                        assert!(b.live_moments.is_none());
                    }
                }
                assert!(b.gradients.download(&ctx).unwrap().iter().all(|x| x.to_bits() == 0));
                for (left, right) in [(&a.weights, &b.weights),
                    (&a.weight_optimizer.slow_params, &b.weight_optimizer.slow_params)] {
                    let x = left.download(&ctx).unwrap();
                    let y = right.download(&ctx).unwrap();
                    if let Some(i) = x.iter().zip(&y).position(|(u,v)| u != v) {
                        panic!("half={half} step={step} i={i}: {} != {}", x[i], y[i]);
                    }
                }
            }
            assert!(a.snapshot(&ctx).unwrap() == b.snapshot(&ctx).unwrap(),
                "packed Ranger state differs after seven updates (half={half})");
            if !pack && !half {
                b.set_half_moments(&ctx, true).unwrap();
                assert!(b.live_moments.is_none());
                b.set_half_moments(&ctx, false).unwrap();
                assert!(b.live_moments.is_none());
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn packed_ranger_and_norm_match_scalar_reference() {
        let ctx = Context::new(0).unwrap();
        let shape = PackedFtShape { batch: 1, active: 2, width: 4, threat_width: 2,
            piece_rows: 1, ek_rows: 1, shared_piece_rows: 1, threat_factorizer: true, threat_square_factorize: false, fake_quant: false };
        // Five input rows contributing to the same output column.
        let ek = 4 + 216720 * 2;
        let indices = [0, 4, ek, ek + 4, ek + 8];
        let mut host = vec![0.; shape.weight_elements().unwrap()];
        let mut w = [0.1_f64, -0.2, 0.3, -0.4, 0.5];
        for (&i, &x) in indices.iter().zip(&w) { host[i] = x as f32; }
        let mut ft = PackedFtRunner::new(&ctx, shape, &host, &[0.; 4]).unwrap();
        let groups = PackedFtOptimizerGroups { piece_lr_mult: 0.25, threat_lr_mult: 0.5,
            physical_decay: 0., shared_decay: 0. };
        let mut slow = w;
        let mut m = [0_f64; 5];
        let mut v = [0_f64; 5];
        let mut g = vec![0.; host.len()];
        for step in 1..=12_i32 {
            let lr = 0.0002 + 0.00005 * f64::from(step);
            let norm = w.iter().map(|x| x*x).sum::<f64>().sqrt();
            let b1 = 0.99_f64;
            let b2 = 0.999_f64;
            let t = f64::from(step);
            let limit = 2. / (1. - b2) - 1.;
            let rho = limit - 2. * t / (b2.powi(-step) - 1.);
            for (j, &i) in indices.iter().enumerate() {
                let grad = 0.13 * (j+1) as f64 - 0.025 * t;
                g[i] = grad as f32;
                m[j] = b1 * m[j] + (1. - b1) * grad;
                v[j] = b2 * v[j] + (1. - b2) * grad * grad;
                let mut direction = m[j] / (1. - b1.powi(step));
                if rho > 5. {
                    let r = (rho-4.) * (rho-2.) * limit / ((limit-4.) * (limit-2.) * rho);
                    direction *= (r * (1. - b2.powi(step))).sqrt() / (v[j].sqrt() + 1e-8);
                }
                w[j] *= 1. - lr * 0.2 * (1. - 1. / (norm + 1e-8));
                w[j] -= lr * [0.25, 0.5, 1., 1., 1.][j] * direction;
                if step % 6 == 0 {
                    slow[j] = (slow[j] + w[j]) / 2.;
                    w[j] = slow[j];
                }
            }
            ft.gradients.upload(&ctx, &g).unwrap();
            ft.bias_gradient.upload(&ctx, &[0.; 4]).unwrap();
            ft.gradient_ready = true;
            ft.regularize(&ctx, 0.2 * lr as f32).unwrap();
            let params = RangerUpdateParams { radam: RAdamUpdateParams { step: step as u64,
                learning_rate: lr as f32, beta1: 0.99, ..Default::default() }, ..Default::default() };
            ft.step_with_params(&ctx, params, groups, false).unwrap();
            let actual = ft.weights.download(&ctx).unwrap();
            let actual_slow = ft.weight_optimizer.slow_params.download(&ctx).unwrap();
            for (j, &i) in indices.iter().enumerate() {
                for (got, expected) in [(actual[i], w[j]), (actual_slow[i], slow[j])] {
                    assert!((f64::from(got) - expected).abs() < 1e-6,
                        "step {step}, group {j}: {got} vs {expected}");
                }
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn norm_loss_uses_output_groups_including_compact_and_shared_rows() {
        let ctx = Context::new(0).unwrap();
        let shape = PackedFtShape { batch: 1, active: 2, width: 4, threat_width: 2,
            piece_rows: 1, ek_rows: 1, shared_piece_rows: 1, threat_factorizer: true, threat_square_factorize: false, fake_quant: false };
        let mut w = vec![0.; shape.weight_elements().unwrap()];
        w[..6].copy_from_slice(&[3., 2., 0., 0., 4., 3.]);
        let ek = 4 + 216720 * 2;
        w[ek + 3] = 0.5;
        w[ek + 4 + 2] = 4.;
        w[ek + 8] = 12.;
        let p = PackedFtRunner::new(&ctx, shape, &w, &[3., 4., 0., 0.]).unwrap();
        p.regularize(&ctx, 0.1).unwrap();
        let got = p.weights.download(&ctx).unwrap();
        for (i, norm) in [(0,13.), (1,2.), (4,13.), (5,5.), (ek+3,0.5), (ek+6,5.), (ek+8,13.)] {
            assert!((got[i] - w[i] * (0.9 + 0.1 / norm)).abs() < 2e-6);
        }
        assert!((p.bias.download(&ctx).unwrap()[0] - 2.76).abs() < 1e-6);
        let d = F32Buffer::from_host(&ctx, &[3.,4.,0.,0.5]).unwrap();
        regularize_dense(&ctx, &d, 2, 0.1).unwrap();
        let rows = d.download(&ctx).unwrap();
        assert!((rows[0] - 2.76).abs() < 1e-6 && (rows[3] - 0.55).abs() < 1e-6);
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn grouped_dense_norm_matches_individual_rows_and_biases() {
        let ctx = Context::new(0).unwrap();
        for width in [128, 1024, 1536, 2048, 2304] {
            let lengths = [width, 256, 32, 1024, 160, 16, width, 16, width, 128];
            let rows = [256, 1, 1024, 1, 16, 1, 16, 1, 128, 1];
            let mut groups = Vec::new();
            let mut reference = Vec::new();
            for (i, (&len, n)) in lengths.iter().zip(rows).enumerate() {
                let data: Vec<_> = (0..len*n).map(|j| ((j*17+i)%97) as f32 / 101. - 0.5).collect();
                groups.push(F32Buffer::from_host(&ctx, &data).unwrap());
                reference.push(F32Buffer::from_host(&ctx, &data).unwrap());
            }
            for count in [6, 8, 10] {
                regularize_dense_groups(&ctx, &groups[..count], &lengths[..count], 0.001, |_| false).unwrap();
                for i in 0..count {
                    regularize_dense(&ctx, &reference[i], lengths[i], 0.001).unwrap();
                }
                for (i, (a,b)) in groups.iter().zip(&reference).enumerate() {
                    assert!(a.download(&ctx).unwrap() == b.download(&ctx).unwrap(), "width={width} group={i}");
                }
            }
            let deferred = |i| matches!(i, 0 | 8);
            regularize_dense_groups(&ctx, &groups, &lengths, 0.001, deferred).unwrap();
            for (i, (a,b)) in groups.iter().zip(&reference).enumerate() {
                if !deferred(i) { regularize_dense(&ctx, b, lengths[i], 0.001).unwrap(); }
                assert!(a.download(&ctx).unwrap() == b.download(&ctx).unwrap(), "deferred width={width} group={i}");
            }
            assert!(regularize_dense_groups(&ctx, &groups, &lengths[..8], 0.001, |_| false).is_err());
            assert!(regularize_dense_groups(&ctx, &groups[..1], &[0], 0.001, |_| false).is_err());
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn deferred_l1_sampling_matches_materialized_gradients() {
        let ctx = Context::new(0).unwrap();
        let batch = 128;
        for width in [1024usize, 1536, 2048, 2304] {
            let n = batch*width;
            let upload = |x: &[f32]| F32Buffer::from_host(&ctx,x).unwrap();
            let bytes = |k: usize| upload(&(0..n).map(|i|
                f32::from_bits((i as u32).wrapping_mul(k as u32))).collect::<Vec<_>>());
            let first = bytes(271828183);
            let second = bytes(1597334677);
            let mut packed = vec![0.0; n];
            let mut materialized = vec![0.0; n];
            for (i,x) in packed[batch..].iter_mut().enumerate() {
                *x = ((i*17%47) as f32-23.0)/2317.0;
            }
            for sample in 0..batch {
                if sample % 17 == 0 { continue; }
                let bucket = sample%3;
                packed[sample] = (bucket+1) as f32;
                for col in 0..width {
                    let g = &mut materialized[sample*width+col];
                    for j in 0..16 {
                        *g = packed[batch+16*sample+j].mul_add(packed[17*batch+(16*bucket+j)*width+col],*g);
                    }
                }
            }
            let run = |gx: &[f32], stacks: i32| {
                let upstream = upload(gx);
                let a = F32Buffer::new(&ctx,n).unwrap();
                let b = F32Buffer::new(&ctx,n).unwrap();
                let bias = upload(&vec![0.0;width]);
                let factors = F32Buffer::new(&ctx,batch).unwrap();
                let state = I32Buffer::new(&ctx,520).unwrap();
                let ia = I32Buffer::from_host(&ctx,&vec![0;batch]).unwrap();
                let ib = I32Buffer::from_host(&ctx,&vec![0;batch]).unwrap();
                check(unsafe { bulletou_sfnn2_sample_ft_gradients(ctx.as_ptr(),a.as_ptr(),b.as_ptr(),
                    bias.as_ptr(),factors.as_ptr(),state.as_ptr(),ia.as_ptr(),ib.as_ptr(),batch,width,1,0.5,42,3,1,
                    first.as_ptr(),second.as_ptr(),upstream.as_ptr(), std::ptr::null_mut(),0,0,0,std::ptr::null_mut(),1,
                    std::ptr::null_mut(),0,0,0,stacks) }).unwrap();
                (factors.download(&ctx).unwrap(),a.download(&ctx).unwrap(),b.download(&ctx).unwrap(),bias.download(&ctx).unwrap())
            };
            let x = run(&materialized,0);
            let y = run(&packed,3);
            assert!(x.0 == y.0 && x.1 == y.1 && x.2 == y.2);
            for (a,b) in x.3.iter().zip(y.3) { assert!((a-b).abs() < 1e-6); }
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn deferred_l1_paired_gather_preserves_half_moment_clipping() {
        check_deferred_ft_update(true, true);
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn direct_l1_product_matches_materialized_in_both_precisions() {
        check_deferred_ft_update(false, false);
        check_deferred_ft_update(false, true);
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn direct_l1_byte_derivatives_cover_clipping_and_partial_groups() {
        let ctx = Context::new(0).unwrap();
        for batch in [1025, 1026] {
            let s = PackedFtShape { batch, active: 1, width: 384, threat_width: 8,
                piece_rows: batch, ek_rows: 0, shared_piece_rows: 0, threat_factorizer: false, threat_square_factorize: false, fake_quant: true };
            let bias: Vec<_> = (0..s.width).map(|c| [0., 1., 127., 254., 255.][c%5] / 256.).collect();
            let ids: Vec<_> = (0..batch as i32).collect();
            let mut packed = vec![0.0; batch*s.width];
            let mut plain = packed.clone();
            for i in 0..batch {
                if i%7 == 0 { continue; }
                packed[i] = 1.;
                for k in 0..16 {
                    let d = ((i+k)%13) as f32 / 64.;
                    packed[batch+16*i+k] = d;
                    for c in 0..s.width {
                        let w = (((k*7+c)%19) as f32 - 9.) / 128.;
                        packed[17*batch+k*s.width+c] = w;
                        plain[i*s.width+c] += d*w;
                    }
                }
            }
            let run = |data: &[f32], stacks| {
                let mut ft = PackedFtRunner::new(&ctx,s,&vec![0.;s.weight_elements().unwrap()],&bias).unwrap();
                ft.set_i8_clamp(true);
                ft.set_half_gradients(false);
                ft.forward(&ctx,&ids,&ids).unwrap();
                assert!(ft.byte_pre);
                let gx = F32Buffer::from_host(&ctx,data).unwrap();
                ft.backward_gx(&ctx,&gx,false,false,stacks).unwrap();
                let gradients = ft.gradients.download(&ctx).unwrap();
                gradients[..batch*s.width].to_vec()
            };
            let expected = run(&plain,0);
            let actual = run(&packed,1);
            assert!(expected.iter().any(|&x| x != 0.));
            for (i, (&x, &y)) in expected.iter().zip(&actual).enumerate() {
                assert_eq!(x, y, "batch={batch}, gradient={i}");
            }
        }
    }

    fn check_deferred_ft_update(sampled: bool, half: bool) {
        let ctx = Context::new(0).unwrap();
        let s = PackedFtShape { batch: 32768, active: 2, width: 1536, threat_width: 8,
            piece_rows: 256, ek_rows: 0, shared_piece_rows: 0, threat_factorizer: false, threat_square_factorize: false, fake_quant: true };
        let groups = PackedFtOptimizerGroups { piece_lr_mult: 0.25, threat_lr_mult: 0.5,
            physical_decay: 0.0, shared_decay: 0.0 };
        let a: Vec<i32> = (0..s.batch as i32).flat_map(|i| [i%256,256+i]).collect();
        let b: Vec<i32> = (0..s.batch as i32).flat_map(|i| [(i*13+5)%256,65536+i]).collect();
        // Two buckets with different gradient directions but identical norms.
        // Repeated pieces exceed the moment limit; unique Threat rows do not.
        let value = |bucket: usize, col: usize| {
            let sign = if (col+bucket)%3 == 0 { -1.0 } else { 1.0 };
            sign * (1 + col%4) as f32 / 32768.0
        };
        let run = |defer: bool| {
            let mut ft = PackedFtRunner::new(&ctx,s,&vec![0.;s.weight_elements().unwrap()],&vec![0.5;s.width]).unwrap();
            ft.set_i8_clamp(true);
            ft.set_half_gradients(half);
            ft.set_half_moments(&ctx,half).unwrap();
            ft.set_gradient_sampling(&ctx,if sampled { 0.5 } else { 1.0 },42).unwrap();
            ft.forward(&ctx,&a,&b).unwrap();
            assert!(ft.byte_pre);
            let mut data = vec![0.0f32; s.batch*s.width];
            if defer {
                for i in 0..s.batch {
                    data[i] = (i%2+1) as f32;
                    data[s.batch+i*16+i%16] = 1.0;
                }
                for i in 0..32*s.width {
                    data[17*s.batch+i] = value(i/(16*s.width),i%s.width);
                }
            } else {
                for (i,x) in data.iter_mut().enumerate() { *x = value(i/s.width%2,i%s.width); }
            }
            let gx = F32Buffer::from_host(&ctx,&data).unwrap();
            // Masked gather leaves inactive rows untouched. Initialize them for a whole-buffer comparison.
            ft.gradients.fill(&ctx,0.0).unwrap();
            ft.backward_gx(&ctx,&gx,false,true,if defer { 2 } else { 0 }).unwrap();
            assert!(ft.masked_gradients);
            let factors = ft.sampling.as_ref().map_or_else(|| vec![1.0;s.batch], |v| v.2.download(&ctx).unwrap());
            let packed_grad = if sampled { ft.first_gradient.download(&ctx).unwrap() } else { Vec::new() };
            let grad = ft.gradients.download(&ctx).unwrap();
            let bias = ft.bias_gradient.download(&ctx).unwrap();
            let clipped = ctx.take_ft_half_grad_counts().unwrap();
            let params = RangerUpdateParams { radam: RAdamUpdateParams { step: 1, learning_rate: 0.0004,
                ..Default::default() }, ..Default::default() };
            ft.step_with_norm(&ctx,params,groups,false,0.0001,None).unwrap();
            let moments = ft.take_half_moment_counts(&ctx).unwrap();
            (factors,grad,bias,clipped,moments,packed_grad)
        };
        let old = run(false);
        let new = run(true);
        if sampled { assert!(old.0.contains(&0.) && old.0.iter().any(|&v| v > 1.)); }
        assert!(old.0 == new.0);
        // Both views share the first gradient buffer. Compare the half
        // bits before the order-dependent reduction over repeated rows.
        assert!(old.5.iter().zip(&new.5).all(|(a,b)| a.to_bits() == b.to_bits()));
        let piece_len = s.piece_rows*s.width;
        assert!(old.1[piece_len..] == new.1[piece_len..]);
        // Atomic insertion into the inverse index may permute the 256
        // terms per piece even on repeat runs of the same kernel. Check
        // both against an independent FP64 sum, including cancellation.
        // The two FT halves have the same derivative and period 12 here.
        let mut sums = vec![[0.0f64;12];s.piece_rows];
        let mut abs = sums.clone();
        for (i,&factor) in old.0.iter().enumerate() {
            for row in [a[i*2] as usize,b[i*2] as usize] {
                for c in 0..12 {
                    let x = 0.5*f64::from(value(i%2,c))*f64::from(factor);
                    sums[row][c] += x;
                    abs[row][c] += x.abs();
                }
            }
        }
        for g in [&old.1,&new.1] {
            for (r,row) in g[..piece_len].chunks_exact(s.width).enumerate() {
                for (c,&v) in row.iter().enumerate() {
                    let bound = 256.0*f64::from(f32::EPSILON)*abs[r][c%12];
                    assert!((f64::from(v)-sums[r][c%12]).abs() <= bound, "row={r} col={c}");
                }
            }
        }
        assert!(old.2 == new.2);
        assert_eq!(old.3,new.3);
        if half { assert!(old.4[0] > 0); }
        assert_eq!(old.4,new.4);
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn sampled_activation_matches_separate_steps() {
        let ctx = Context::new(0).unwrap();
        for width in [1024usize,1536,2048,2304] {
        let batch = 521usize;
        let input = |k: usize| F32Buffer::from_host(&ctx, &(0..batch*width)
            .map(|i| ((i*k%379) as f32-45.0)/256.0).collect::<Vec<_>>()).unwrap();
        let first=input(59); let second=input(113); let upstream=input(27);
        let run = |fused: bool, half: i32| {
            let a = F32Buffer::new(&ctx,batch*width).unwrap();
            let b = F32Buffer::new(&ctx,batch*width).unwrap();
            if !fused { activation_backward(&ctx,&first,&second,&upstream,&a,&b,batch,width).unwrap(); }
            let bias = F32Buffer::from_host(&ctx,&vec![0.0;width]).unwrap();
            let factors = F32Buffer::new(&ctx,batch).unwrap();
            let state = I32Buffer::new(&ctx,520).unwrap();
            let ia = I32Buffer::from_host(&ctx,&vec![0;batch]).unwrap();
            let ib = I32Buffer::from_host(&ctx,&vec![0;batch]).unwrap();
            check(unsafe { bulletou_sfnn2_sample_ft_gradients(ctx.as_ptr(),a.as_ptr(),b.as_ptr(),
                bias.as_ptr(),factors.as_ptr(),state.as_ptr(),ia.as_ptr(),ib.as_ptr(),batch,width,1,0.5,42,3,half,
                if fused { first.as_ptr() } else { std::ptr::null_mut() },second.as_ptr(),upstream.as_ptr(), std::ptr::null_mut(), 0, 0, 0, std::ptr::null_mut(), 0, std::ptr::null_mut(), 0, 0, 0, 0) }).unwrap();
            (factors.download(&ctx).unwrap(),a.download(&ctx).unwrap(),b.download(&ctx).unwrap(),bias.download(&ctx).unwrap())
        };
        for half in [0,1] {
            let x=run(false,half); let y=run(true,half);
            assert!(x.0==y.0 && x.1==y.1 && x.2==y.2);
            for (a,b) in x.3.iter().zip(y.3) { assert!((a-b).abs()<0.001); }
        }
        }
    }

    #[test]
    #[ignore = "CUDA prototype: exact half piece cache equivalence"]
    fn packed_half_piece_cache_matches_direct_qat() {
        let ctx = Context::new(0).unwrap();
        for (shared, width, threat_width) in [(false,16,4),(true,16,4),(false,16,8),(true,16,8),(false,32,16),(true,32,16)] {
            let s = PackedFtShape { batch: if width == 32 { 1031 } else { 3 }, active: 4, width, threat_width,
                piece_rows: 2, ek_rows: 1, shared_piece_rows: usize::from(shared), threat_factorizer: shared, threat_square_factorize: false, fake_quant: true };
            let mut host: Vec<f32> = (0..s.weight_elements().unwrap()).map(|i| ((i % 271) as f32-135.0)/173.0).collect();
            host[0] = 9.00390625; host[1] = 1e8; host[2] = f32::NAN; host[3] = f32::INFINITY;
            host[4] = -0.0;
            let threat = s.piece_rows*s.width + 5*s.threat_width;
            host[threat] = 9.00390625; host[threat+1] = 1e8;
            host[threat+2] = f32::NAN; host[threat+3] = f32::NEG_INFINITY;
            let weights = F32Buffer::from_host(&ctx,&host).unwrap();
            let biases: Vec<f32> = (0..width).map(|i| [0.1,-0.2,0.3,-0.4,-0.0,-0.6,0.7,-0.8][i%8]).collect();
            let bias = F32Buffer::from_host(&ctx,&biases).unwrap();
            let patterns = [[0,1,7,216722], [0,-1,-1,-1], [7,0,216722,-1]];
            let inputs: Vec<i32> = (0..s.batch).flat_map(|i| patterns[i % patterns.len()]).collect();
            let indices = I32Buffer::from_host(&ctx,&inputs).unwrap();
            let cache = F32Buffer::new(&ctx,(s.piece_rows*s.width+1)/2).unwrap();
            let threat_cache = F32Buffer::new(&ctx,(216720*s.threat_width+1)/2).unwrap();
            let reference = F32Buffer::new(&ctx,s.batch*s.width).unwrap();
            let actual = F32Buffer::new(&ctx,s.batch*s.width).unwrap();
            ft_accumulate_mode(&ctx,&indices,&weights,&bias,&reference,s,1,true).unwrap();
            check(unsafe { bulletou_test_packed_half_piece_cache(ctx.as_ptr(),weights.as_ptr(),cache.as_ptr(),
                s.piece_rows,s.width,s.threat_width,s.ek_rows,s.shared_piece_rows) }).unwrap();
            check(unsafe { bulletou_test_packed_ft_half_cached(ctx.as_ptr(),indices.as_ptr(),weights.as_ptr(),bias.as_ptr(),
                cache.as_ptr(),actual.as_ptr(),s.batch,s.active,s.width,s.threat_width,s.piece_rows,s.ek_rows,
                s.shared_piece_rows,i32::from(shared)) }).unwrap();
            for (a,b) in actual.download(&ctx).unwrap().iter().zip(reference.download(&ctx).unwrap()) {
                assert!((a.is_nan() && b.is_nan()) || a.to_bits()==b.to_bits(),"shared={shared} {a} != {b}");
            }
            check(unsafe { bulletou_test_packed_half_threat_cache(ctx.as_ptr(),weights.as_ptr(),threat_cache.as_ptr(),
                s.piece_rows,s.width,s.threat_width,s.ek_rows,s.shared_piece_rows,i32::from(shared)) }).unwrap();
            check(unsafe { bulletou_test_packed_ft_both_cached(ctx.as_ptr(),indices.as_ptr(),weights.as_ptr(),bias.as_ptr(),
                cache.as_ptr(),threat_cache.as_ptr(),actual.as_ptr(),s.batch,s.active,s.width,s.threat_width,
                s.piece_rows,s.ek_rows,s.shared_piece_rows,i32::from(shared)) }).unwrap();
            for (a,b) in actual.download(&ctx).unwrap().iter().zip(reference.download(&ctx).unwrap()) {
                assert!((a.is_nan() && b.is_nan()) || a.to_bits()==b.to_bits(),"threat shared={shared} {a} != {b}");
            }
            unsafe { std::env::set_var("BULLETOU_PACKED_FORWARD8", "1"); }
            check(unsafe { bulletou_test_packed_ft_both_cached(ctx.as_ptr(),indices.as_ptr(),weights.as_ptr(),bias.as_ptr(),
                cache.as_ptr(),threat_cache.as_ptr(),actual.as_ptr(),s.batch,s.active,s.width,s.threat_width,
                s.piece_rows,s.ek_rows,s.shared_piece_rows,i32::from(shared)) }).unwrap();
            unsafe { std::env::remove_var("BULLETOU_PACKED_FORWARD8"); }
            for (a,b) in actual.download(&ctx).unwrap().iter().zip(reference.download(&ctx).unwrap()) {
                assert!((a.is_nan() && b.is_nan()) || a.to_bits()==b.to_bits(),"eight-column shared={shared} {a} != {b}");
            }
            ft_accumulate_mode(&ctx,&indices,&weights,&bias,&reference,s,0,true).unwrap();
            unsafe { std::env::set_var("BULLETOU_PACKED_FORWARD8", "1"); }
            ft_accumulate_mode(&ctx,&indices,&weights,&bias,&actual,s,0,true).unwrap();
            unsafe { std::env::remove_var("BULLETOU_PACKED_FORWARD8"); }
            for (a,b) in actual.download(&ctx).unwrap().iter().zip(reference.download(&ctx).unwrap()) {
                assert!((a.is_nan() && b.is_nan()) || a.to_bits()==b.to_bits(),"eight-column non-QAT shared={shared} {a} != {b}");
            }
            if width % 16 == 0 && threat_width % 16 == 0 {
                let f32_cache = F32Buffer::new(&ctx,s.piece_rows*s.width).unwrap();
                check(unsafe { bulletou_test_packed_ft_f32_cached(ctx.as_ptr(),indices.as_ptr(),weights.as_ptr(),bias.as_ptr(),
                    f32_cache.as_ptr(),actual.as_ptr(),s.batch,s.active,s.width,s.threat_width,s.piece_rows,s.ek_rows,
                    s.shared_piece_rows,i32::from(shared)) }).unwrap();
                for (a,b) in actual.download(&ctx).unwrap().iter().zip(reference.download(&ctx).unwrap()) {
                    assert!((a.is_nan() && b.is_nan()) || a.to_bits()==b.to_bits(),"FP32 cache shared={shared} {a} != {b}");
                }
            }
        }
    }

    #[test]
    #[ignore = "CUDA throughput experiment: full-size exact half piece cache"]
    fn packed_half_piece_cache_timing() {
        let ctx = Context::new(0).unwrap();
        let width = std::env::var("BULLETOU_PACKED_PROFILE_FT").ok().map(|v| v.parse().unwrap()).unwrap_or(1536);
        let s = PackedFtShape { batch: 65536, active: 80, width, threat_width: 512,
            piece_rows: 73305, ek_rows: 1296, shared_piece_rows: 1629, threat_factorizer: true, threat_square_factorize: false, fake_quant: true };
        let mut host = vec![0; s.batch*s.active];
        for (sample,row) in host.chunks_exact_mut(s.active).enumerate() {
            for (i,entry) in row[..40].iter_mut().enumerate() { *entry = ((sample*37 + i*97) % s.piece_rows) as i32; }
            for (i,entry) in row[40..].iter_mut().enumerate() { *entry = (s.piece_rows + (sample*43 + i*113) % 216720) as i32; }
        }
        let indices = I32Buffer::from_host(&ctx,&host).unwrap();
        let mut host_weights = vec![0.001; s.weight_elements().unwrap()];
        let weights = F32Buffer::from_host(&ctx,&host_weights).unwrap();
        let bias = F32Buffer::from_host(&ctx,&vec![0.1; s.width]).unwrap();
        let cache = F32Buffer::new(&ctx,(s.piece_rows*s.width+1)/2).unwrap();
        let threat_cache = F32Buffer::new(&ctx,(216720*s.threat_width+1)/2).unwrap();
        let reference = F32Buffer::new(&ctx,s.batch*s.width).unwrap();
        let actual = F32Buffer::new(&ctx,s.batch*s.width).unwrap();
        let direct = || ft_accumulate_mode(&ctx,&indices,&weights,&bias,&reference,s,1,true).unwrap();
        let prepare = || check(unsafe { bulletou_test_packed_half_piece_cache(ctx.as_ptr(),weights.as_ptr(),cache.as_ptr(),
            s.piece_rows,s.width,s.threat_width,s.ek_rows,s.shared_piece_rows) }).unwrap();
        let cached = || check(unsafe { bulletou_test_packed_ft_half_cached(ctx.as_ptr(),indices.as_ptr(),weights.as_ptr(),bias.as_ptr(),
            cache.as_ptr(),actual.as_ptr(),s.batch,s.active,s.width,s.threat_width,s.piece_rows,s.ek_rows,
            s.shared_piece_rows,1) }).unwrap();
        let prepare_threat = || check(unsafe { bulletou_test_packed_half_threat_cache(ctx.as_ptr(),weights.as_ptr(),threat_cache.as_ptr(),
            s.piece_rows,s.width,s.threat_width,s.ek_rows,s.shared_piece_rows,1) }).unwrap();
        let both_cached = || check(unsafe { bulletou_test_packed_ft_both_cached(ctx.as_ptr(),indices.as_ptr(),weights.as_ptr(),bias.as_ptr(),
            cache.as_ptr(),threat_cache.as_ptr(),actual.as_ptr(),s.batch,s.active,s.width,s.threat_width,s.piece_rows,s.ek_rows,
            s.shared_piece_rows,1) }).unwrap();
        direct(); prepare(); cached(); ctx.synchronize().unwrap();
        let start=std::time::Instant::now(); direct(); direct(); ctx.synchronize().unwrap(); let direct_time=start.elapsed();
        let start=std::time::Instant::now(); prepare(); cached(); cached(); ctx.synchronize().unwrap(); let cache_time=start.elapsed();
        prepare_threat(); both_cached(); ctx.synchronize().unwrap();
        let start=std::time::Instant::now(); prepare(); prepare_threat(); both_cached(); both_cached(); ctx.synchronize().unwrap(); let both_time=start.elapsed();
        let mut expected=vec![0.0;s.width*8]; let mut got=expected.clone();
        reference.download_prefix(&ctx,&mut expected).unwrap(); actual.download_prefix(&ctx,&mut got).unwrap();
        assert_eq!(expected,got);
        eprintln!("half caches: direct two perspectives={direct_time:?}, piece cache={cache_time:?}, piece+threat caches={both_time:?}");
        let mut enabled=0;
        check(unsafe { bulletou_sfnn2_packed_prepare_piece_cache(ctx.as_ptr(),weights.as_ptr(),s.batch,
            s.piece_rows,s.width,s.threat_width,s.ek_rows,s.shared_piece_rows,1,&mut enabled) }).unwrap();
        assert_eq!(enabled,3);
        ft_accumulate_mode_cached(&ctx,&indices,&weights,&bias,&actual,s,1,true,enabled).unwrap();
        actual.download_prefix(&ctx,&mut got).unwrap(); assert_eq!(expected,got);
        host_weights[0]=0.4; host_weights[s.piece_rows*s.width]=0.5;
        weights.upload(&ctx,&host_weights).unwrap();
        direct();
        check(unsafe { bulletou_sfnn2_packed_prepare_piece_cache(ctx.as_ptr(),weights.as_ptr(),s.batch,
            s.piece_rows,s.width,s.threat_width,s.ek_rows,s.shared_piece_rows,1,&mut enabled) }).unwrap();
        ft_accumulate_mode_cached(&ctx,&indices,&weights,&bias,&actual,s,1,true,enabled).unwrap();
        let before = expected[0];
        reference.download_prefix(&ctx,&mut expected).unwrap(); actual.download_prefix(&ctx,&mut got).unwrap();
        assert_eq!(expected,got); assert_ne!(before,expected[0]);
        set_native_test_env("BULLETOU_PACKED_THREAT_CACHE_REFERENCE",true);
        check(unsafe { bulletou_sfnn2_packed_prepare_piece_cache(ctx.as_ptr(),weights.as_ptr(),s.batch,
            s.piece_rows,s.width,s.threat_width,s.ek_rows,s.shared_piece_rows,1,&mut enabled) }).unwrap();
        set_native_test_env("BULLETOU_PACKED_THREAT_CACHE_REFERENCE",false);
        assert_eq!(enabled,1);
        ft_accumulate_mode_cached(&ctx,&indices,&weights,&bias,&actual,s,1,true,enabled).unwrap();
        actual.download_prefix(&ctx,&mut got).unwrap(); assert_eq!(expected,got);
        set_native_test_env("BULLETOU_PACKED_PIECE_CACHE_REFERENCE",true);
        check(unsafe { bulletou_sfnn2_packed_prepare_piece_cache(ctx.as_ptr(),weights.as_ptr(),s.batch,
            s.piece_rows,s.width,s.threat_width,s.ek_rows,s.shared_piece_rows,1,&mut enabled) }).unwrap();
        set_native_test_env("BULLETOU_PACKED_PIECE_CACHE_REFERENCE",false);
        assert_eq!(enabled,0);
    }

    #[test]
    fn sparse_row_validation_matches_scalar_for_boundaries_and_invalid_rows() {
        for len in 0..=260 {
            for count in 0..=len {
                let mut row = vec![-1; len];
                for (i, x) in row[..count].iter_mut().enumerate() { *x = (i % 97) as i32; }
                assert_eq!(validate_sparse_row(&row, 97), Some(count));
                for index in [0, count.saturating_sub(1), count, len.saturating_sub(1)] {
                    if index >= len { continue; }
                    for value in [-2, 97, i32::MIN, i32::MAX, 0, -1] {
                        let saved = row[index]; row[index] = value;
                        assert_eq!(validate_sparse_row(&row, 97), validate_sparse_row_scalar(&row, 97),
                            "len={len} count={count} index={index} value={value}");
                        row[index] = saved;
                    }
                }
            }
        }
        assert_eq!(validate_sparse_row(&[-1, -1], 0), Some(0));
        assert_eq!(validate_sparse_row(&[0, -1], 0), None);
    }

    #[test]
    #[ignore = "CUDA experiment: full-sized packed piece gradient comparison"]
    fn packed_piece_inverse_gather_matches_scatter() {
        check_packed_gather(4, 2);
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn packed_threat_inverse_gather_matches_scatter() {
        check_packed_gather(0, 512);
    }

    fn check_packed_gather(ek_rows: usize, default_threat_width: usize) {
        let ctx = Context::new(0).unwrap();
        let batch = std::env::var("BULLETOU_PACKED_GATHER_TEST_BATCH").ok().map(|v| v.parse().unwrap()).unwrap_or(1024);
        let width = std::env::var("BULLETOU_PACKED_GATHER_TEST_WIDTH").ok().map(|v| v.parse().unwrap()).unwrap_or(1536);
        assert!((1024..=65536).contains(&batch));
        assert!([1024, 1536, 2048, 2304].contains(&width));
        let threat_width = if std::env::var_os("BULLETOU_SPLIT_TEST_THREAT512").is_some() { 512 } else { default_threat_width };
        let s = PackedFtShape { batch, active: 5, width, threat_width,
            piece_rows: 73305, ek_rows, shared_piece_rows: 1629, threat_factorizer: true, threat_square_factorize: false, fake_quant: false };
        let mut indices = Vec::with_capacity(s.batch * s.active);
        let mut upstream = Vec::with_capacity(s.batch * s.width);
        for sample in 0..s.batch {
            if batch == 1024 {
                let ek = if ek_rows == 0 { 290024 - (sample % 4) as i32 } else { 290025 + (sample % 4) as i32 };
                let threat = 73305 + (sample % 101) as i32;
                let row = if sample % 2 == 0 { [0, 1, 0, threat, ek] } else { [2, 1, ek, -1, -1] };
                indices.extend_from_slice(&row);
            } else {
                let a = ((sample * 37) % 8192) as i32; let b = ((sample * 181 + 3) % 8192) as i32;
                let ek = if ek_rows == 0 { 290024 - (sample % 4) as i32 } else { 290025 + (sample % 4) as i32 };
                let threat = 73305 + (sample % 101) as i32;
                let row = if sample % 2 == 0 { [a, b, a, threat, ek] } else { [a, b, ek, -1, -1] };
                indices.extend_from_slice(&row);
            }
            for col in 0..s.width {
                upstream.push(((sample % 17) as f32 - 8.0) * 1e-6 + (col % 7) as f32 * 1e-7);
            }
        }
        upstream[0] = 1.0; // FP16 scaled gradient clips; its counter must remain identical.
        upstream[1] = f32::NAN; // Non-finite propagation and its counter must also match.
        let indices = I32Buffer::from_host(&ctx, &indices).unwrap();
        let upstream = F32Buffer::from_host(&ctx, &upstream).unwrap();
        let gradients = F32Buffer::new(&ctx, s.weight_elements().unwrap()).unwrap();
        let bias = F32Buffer::new(&ctx, s.width).unwrap();
        let pre = F32Buffer::new(&ctx, batch*width).unwrap();
        let dx = F32Buffer::new(&ctx, batch*width).unwrap();
        let dy = F32Buffer::new(&ctx, batch*width).unwrap();
        pre.fill(&ctx, 0.5).unwrap();
        for half in [false, true] {
            let _ = ctx.take_ft_half_grad_counts().unwrap();
            if ek_rows == 0 {
                activation_backward(&ctx, &pre, &pre, &upstream, &dx, &dy, batch, width).unwrap();
            }
            gradients.fill(&ctx, 0.0).unwrap(); bias.fill(&ctx, 0.0).unwrap();
            set_native_test_env("BULLETOU_PACKED_PIECE_SCATTER",true);
            ft_backward_mode(&ctx, &indices, if ek_rows == 0 { &dx } else { &upstream }, &gradients, &bias, s, half, true, true, true).unwrap();
            check(unsafe { bulletou_sfnn2_packed_shared_gradient(ctx.as_ptr(), gradients.as_ptr(), s.width,
                s.threat_width, s.piece_rows, s.ek_rows, s.shared_piece_rows, 1, std::ptr::null_mut()) }).unwrap();
            let expected = gradients.download(&ctx).unwrap();
            let expected_bias = bias.download(&ctx).unwrap();
            let expected_counts = ctx.take_ft_half_grad_counts().unwrap();
            gradients.fill(&ctx, 0.0).unwrap(); bias.fill(&ctx, 0.0).unwrap();
            set_native_test_env("BULLETOU_PACKED_PIECE_SCATTER",false);
            ft_backward_pre(&ctx, &indices, if ek_rows == 0 { &dy } else { &upstream }, &gradients, &bias,
                s, half, true, true, true, None, (ek_rows == 0).then_some((&pre, &upstream, 0, false)), false, 0).unwrap();
            check(unsafe { bulletou_sfnn2_packed_shared_gradient(ctx.as_ptr(), gradients.as_ptr(), s.width,
                s.threat_width, s.piece_rows, s.ek_rows, s.shared_piece_rows, 1, std::ptr::null_mut()) }).unwrap();
            let actual = gradients.download(&ctx).unwrap();
            let actual_bias = bias.download(&ctx).unwrap();
            assert_eq!(ctx.take_ft_half_grad_counts().unwrap(), expected_counts, "half={half}");
            if half { assert_eq!(expected_counts, if ek_rows == 0 { [2, 2] } else { [1, 1] }); }
            let max_diff = |a: &[f32], b: &[f32]| a.iter().zip(b).filter_map(|(x,y)| {
                let d = (x-y).abs(); d.is_finite().then_some(d)
            }).fold(0.0_f32, f32::max);
            eprintln!("piece gather batch={} half={half}: gradient max abs diff={} bias max abs diff={}",
                s.batch, max_diff(&actual, &expected), max_diff(&actual_bias, &expected_bias));
            let same = |a: &f32, b: &f32| (a.is_nan() && b.is_nan()) || (a-b).abs() < 1e-7 + b.abs()*1e-5;
            for (a,b) in actual.iter().zip(&expected) { assert!(same(a,b), "half={half} {a} != {b}"); }
            for (a,b) in actual_bias.iter().zip(&expected_bias) {
                assert!((a.is_nan() && b.is_nan()) || (a-b).abs() < 2e-7 + b.abs()*2e-5, "bias half={half} {a} != {b}");
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA; packed shared-gradient reduction"]
    fn packed_shared_reduction_covers_every_threat_pair() {
        let ctx = Context::new(0).unwrap();
        let s = PackedFtShape { batch: 1, active: 1, width: 4, threat_width: 2,
            piece_rows: 7, ek_rows: 1, shared_piece_rows: 3, threat_factorizer: true, threat_square_factorize: false, fake_quant: false };
        let threat_offset = s.piece_rows * s.width;
        let shared_piece = threat_offset + 216720 * s.threat_width + s.ek_rows * s.width;
        let shared_threat = shared_piece + s.shared_piece_rows * s.width;
        let mut values = vec![0.0; s.weight_elements().unwrap()];
        for row in 0..s.piece_rows { for col in 0..s.width { values[row*s.width+col] = (row+col+1) as f32; } }
        let counts = [72usize,324,112,328,416,816,1296,1104,1552];
        let mut first = 0;
        for side in 0..2 {
            for &count in &counts {
                for _target in 0..18 {
                    let pair = (first / 108360) * 162 + {
                        let mut remain = first % 108360; let mut class = 0;
                        while remain >= counts[class]*18 { remain -= counts[class]*18; class += 1; }
                        class*18 + remain/counts[class]
                    };
                    assert_eq!(pair / 162, side);
                    for col in 0..s.threat_width {
                        values[threat_offset + first*s.threat_width+col] = (pair+col+1) as f32;
                        values[threat_offset + (first+count-1)*s.threat_width+col] = 0.5;
                    }
                    first += count;
                }
            }
        }
        assert_eq!(first, 216720);
        let grad = F32Buffer::from_host(&ctx, &values).unwrap();
        check(unsafe { bulletou_sfnn2_packed_shared_gradient(ctx.as_ptr(), grad.as_ptr(), s.width,
            s.threat_width, s.piece_rows, s.ek_rows, s.shared_piece_rows, 1, std::ptr::null_mut()) }).unwrap();
        let actual = grad.download(&ctx).unwrap();
        for row in 0..s.shared_piece_rows { for col in 0..s.width {
            let expected: f32 = (row..s.piece_rows).step_by(s.shared_piece_rows).map(|r| values[r*s.width+col]).sum();
            assert_eq!(actual[shared_piece+row*s.width+col], expected);
        }}
        for pair in 0..324 { for col in 0..s.threat_width {
            assert_eq!(actual[shared_threat+pair*s.threat_width+col], (pair+col+1) as f32 + 0.5);
        }}
        assert_eq!(&actual[..shared_piece], &values[..shared_piece]);
    }

    #[test]
    #[ignore = "requires CUDA; compact sparse batches"]
    fn compact_sparse_batch_matches_unpadded_forward_and_backward() {
        let ctx = Context::new(0).unwrap();
        let s = PackedFtShape { batch: 2, active: 6, width: 4, threat_width: 2,
            piece_rows: 1, ek_rows: 0, shared_piece_rows: 1, threat_factorizer: true, threat_square_factorize: false, fake_quant: true };
        let mut weights = vec![0.0; s.weight_elements().unwrap()];
        weights[..4].fill(0.1); weights[4..6].fill(0.05);
        let mut wide = PackedFtRunner::new(&ctx, s, &weights, &[0.2; 4]).unwrap();
        let mut narrow = PackedFtRunner::new(&ctx, PackedFtShape { active: 2, ..s }, &weights, &[0.2; 4]).unwrap();
        let a = [0,1,-1,-1,-1,-1, 0,-1,-1,-1,-1,-1];
        let b = [0,-1,-1,-1,-1,-1, 0,1,-1,-1,-1,-1];
        let na = [0,1, 0,-1]; let nb = [0,-1, 0,1];
        let x = wide.forward(&ctx, &a, &b).unwrap().download(&ctx).unwrap();
        assert_eq!(wide.last_active, 2);
        let y = narrow.forward(&ctx, &na, &nb).unwrap().download(&ctx).unwrap();
        assert_eq!(x, y);
        let upstream = F32Buffer::from_host(&ctx, &[0.1; 8]).unwrap();
        let (wg, wb) = wide.backward(&ctx, &upstream).unwrap();
        let wg = wg.download(&ctx).unwrap(); let wb = wb.download(&ctx).unwrap();
        let (ng, nbias) = narrow.backward(&ctx, &upstream).unwrap();
        assert_eq!(wg, ng.download(&ctx).unwrap());
        assert_eq!(wb, nbias.download(&ctx).unwrap());
        wide.discard_pending(); narrow.discard_pending();
        assert_eq!(wide.forward_integer(&ctx, &a, &b).unwrap().download(&ctx).unwrap(),
            narrow.forward_integer(&ctx, &na, &nb).unwrap().download(&ctx).unwrap());
        wide.discard_pending();
        wide.forward(&ctx, &[-1; 12], &[-1; 12]).unwrap();
        assert_eq!(wide.last_active, 1);
        let (empty_grad, empty_bias) = wide.backward(&ctx, &upstream).unwrap();
        assert!(empty_grad.download(&ctx).unwrap().iter().all(|&value| value == 0.0));
        assert!(empty_bias.download(&ctx).unwrap().iter().any(|&value| value != 0.0));
        wide.discard_pending();
        let a3 = [0,1,2,-1,-1,-1, 0,2,-1,-1,-1,-1];
        let b3 = [0,2,-1,-1,-1,-1, 0,1,2,-1,-1,-1];
        let compact_a3 = [0,1,2, 0,2,-1]; let compact_b3 = [0,2,-1, 0,1,2];
        let mut three = PackedFtRunner::new(&ctx, PackedFtShape { active: 3, ..s }, &weights, &[0.2; 4]).unwrap();
        assert_eq!(wide.forward_integer(&ctx, &a3, &b3).unwrap().download(&ctx).unwrap(),
            three.forward_integer(&ctx, &compact_a3, &compact_b3).unwrap().download(&ctx).unwrap());
        assert_eq!(wide.last_active, 3);
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn sparse24_gpu_decode_preserves_indices() {
        let ctx = Context::new(0).unwrap();
        for count in 1..65 {
            let values: Vec<i32> = (0..count).map(|i| match i % 5 {
                0 => -1, 1 => 0, 2 => 73_305, 3 => 291_320, _ => (1 << 23) - 1,
            }).collect();
            let mut bytes = Vec::with_capacity(count * 3);
            for &v in &values { let b = v.to_le_bytes(); bytes.extend_from_slice(&b[..3]); }
            let staging = I32Buffer::new(&ctx, (bytes.len() + 3) / 4).unwrap();
            let output = I32Buffer::new(&ctx, count).unwrap();
            check(unsafe { bulletou_sfnn2_packed_upload24(ctx.as_ptr(), staging.as_ptr(), output.as_ptr(), bytes.as_ptr(), count) }).unwrap();
            ctx.synchronize().unwrap();
            let actual = output.download(&ctx).unwrap();
            ctx.synchronize().unwrap();
            assert_eq!(actual, values);
        }
    }

    #[test]
    #[ignore = "GPU performance measurement; allocates temporary buffers"]
    fn packed_trailing_padding_forward_timing() {
        let ctx = Context::new(0).unwrap();
        let s = PackedFtShape { batch: 256, active: 1602, width: 1024, threat_width: 32,
            piece_rows: 1, ek_rows: 0, shared_piece_rows: 0, threat_factorizer: true, threat_square_factorize: false, fake_quant: false };
        let mut host = vec![-1; s.batch * s.active];
        for sample in host.chunks_exact_mut(s.active) {
            for (i, value) in sample[..80].iter_mut().enumerate() { *value = (i % 70) as i32; }
        }
        let indices = I32Buffer::from_host(&ctx, &host).unwrap();
        let weights = F32Buffer::from_host(&ctx, &vec![0.001; s.weight_elements().unwrap()]).unwrap();
        let bias = F32Buffer::from_host(&ctx, &vec![0.1; s.width]).unwrap();
        let fast = F32Buffer::new(&ctx, s.batch * s.width).unwrap();
        let reference = F32Buffer::new(&ctx, s.batch * s.width).unwrap();
        ft_accumulate_mode(&ctx, &indices, &weights, &bias, &fast, s, 0, true).unwrap();
        ctx.synchronize().unwrap();
        let start = std::time::Instant::now();
        ft_accumulate_mode(&ctx, &indices, &weights, &bias, &fast, s, 0, true).unwrap();
        ctx.synchronize().unwrap();
        let fast_time = start.elapsed();
        let start = std::time::Instant::now();
        ft_accumulate_mode(&ctx, &indices, &weights, &bias, &reference, s, 0, false).unwrap();
        ctx.synchronize().unwrap();
        let reference_time = start.elapsed();
        assert_eq!(fast.download(&ctx).unwrap(), reference.download(&ctx).unwrap());
        eprintln!("packed FT forward: trailing-padding={fast_time:?}, full scan={reference_time:?}");
    }

    #[test]
    #[ignore = "GPU timing: allocates a full-size compact FT and training buffers"]
    fn packed_ft_phase_timing() {
        let ctx = Context::new(0).unwrap();
        let batch = std::env::var("BULLETOU_PACKED_PROFILE_BATCH").ok().map(|v| v.parse().unwrap()).unwrap_or(65536);
        let width = std::env::var("BULLETOU_PACKED_PROFILE_FT").ok().map(|v| v.parse().unwrap()).unwrap_or(1024);
        let threat_width = std::env::var("BULLETOU_PACKED_PROFILE_THREAT").ok().map(|v| v.parse().unwrap()).unwrap_or(256);
        let half = std::env::var("BULLETOU_PACKED_PROFILE_HALF").map_or(true, |v| v != "false");
        let s = PackedFtShape { batch, active: 1602, width, threat_width,
            piece_rows: 73305, ek_rows: 1296, shared_piece_rows: 1629, threat_factorizer: true, threat_square_factorize: false, fake_quant: true };
        let input_active = std::env::var("BULLETOU_PACKED_PROFILE_INPUT_ACTIVE").ok()
            .map(|v| v.parse().unwrap()).unwrap_or(256);
        let pieces = std::env::var("BULLETOU_PACKED_PROFILE_PIECES").ok().map(|v| v.parse().unwrap()).unwrap_or(40);
        let threats = std::env::var("BULLETOU_PACKED_PROFILE_THREATS").ok().map(|v| v.parse().unwrap()).unwrap_or(40);
        assert!((1..=s.active).contains(&input_active));
        let mut indices = vec![-1; batch * input_active];
        // Optional one-view capture: batch x input_active little-endian i32
        // indices, padded with -1. Use the same input for both perspectives.
        if let Some(path) = std::env::var_os("BULLETOU_PACKED_PROFILE_INDICES") {
            let raw = std::fs::read(path).unwrap();
            assert_eq!(raw.len(), indices.len() * 4);
            for (dst, bytes) in indices.iter_mut().zip(raw.chunks_exact(4)) {
                *dst = i32::from_le_bytes(bytes.try_into().unwrap());
            }
        } else {
            assert!(pieces + threats > 0 && pieces + threats <= input_active);
            for (sample, row) in indices.chunks_exact_mut(input_active).enumerate() {
                for (i, entry) in row[..pieces].iter_mut().enumerate() { *entry = ((sample*37 + i*97) % s.piece_rows) as i32; }
                for (i, entry) in row[pieces..pieces+threats].iter_mut().enumerate() { *entry = (s.piece_rows + (sample*43 + i*113) % 216720) as i32; }
            }
        }
        let weights = vec![0.001; s.weight_elements().unwrap()];
        let mixed_bias = std::env::var("BULLETOU_PACKED_PROFILE_MIXED_BIAS").is_ok();
        let bias: Vec<f32> = (0..s.width).map(|i| if mixed_bias && i % (s.width / 2) % 2 == 0 { -1.0 } else { 0.1 }).collect();
        let mut runner = PackedFtRunner::new(&ctx, s, &weights, &bias).unwrap();
        runner.set_half_moments(&ctx, half).unwrap(); runner.set_half_gradients(half);
        let upstream = F32Buffer::from_host(&ctx, &vec![0.000001; batch*s.width]).unwrap();
        ctx.synchronize().unwrap();
        let start = std::time::Instant::now();
        let active = runner.validate_indices(&indices, &indices).unwrap();
        let validation = start.elapsed();
        let mut uploads = Vec::new();
        for _ in 0..9 {
            let start = std::time::Instant::now();
            runner.upload_indices(&ctx, &indices, &indices, active).unwrap(); ctx.synchronize().unwrap();
            uploads.push(start.elapsed());
        }
        uploads.sort_unstable();
        eprintln!("packed FT indices: validation={validation:?}, compact+upload median={:?}, active={active}", uploads[4]);
        // Isolate the training kernels with the uploaded indices held fixed.
        // Warm up allocations and the moment mask before reporting step times.
        if let Ok(keep) = std::env::var("BULLETOU_PACKED_PROFILE_KEEP") {
            runner.set_i8_clamp(true);
            let warmup = std::env::var_os("BULLETOU_PACKED_PROFILE_WARMUP").is_some();
            runner.set_fake_quant(!warmup).unwrap();
            assert!(runner.i8_forward_available(), "Ranger timing requires an int8-compatible FT and Threat width");
            let packed = runner.uses_i8_pack() || runner.prepare_float_pack(&ctx, warmup);
            let fused_norm = packed && width >= 512 && (width >= 1024 || threat_width >= 256)
                && std::env::var_os("BULLETOU_FT_NORM_REFERENCE").is_none();
            let byte_rows = runner.uses_i8_pack() && active <= 257
                && std::env::var_os("BULLETOU_FT_OUTPUT_REFERENCE").is_none();
            eprintln!("packed FT profile: warmup={warmup} packed={packed} fused_norm={fused_norm} byte_rows={byte_rows}");
            runner.set_gradient_sampling(&ctx, keep.parse().unwrap(), 42).unwrap();
            let norm = fused_norm.then(|| F32Buffer::new(&ctx, width * 256).unwrap());
            let groups = PackedFtOptimizerGroups { piece_lr_mult: 0.25, threat_lr_mult: 0.5,
                physical_decay: 0., shared_decay: 0. };
            for step in 1..=12 {
                // Sampling masks both index buffers in place during backward.
                runner.upload_indices(&ctx, &indices, &indices, active).unwrap();
                let start = std::time::Instant::now();
                runner.forward_uploaded(&ctx, norm.as_ref(), byte_rows, warmup).unwrap();
                ctx.synchronize().unwrap();
                let forward = start.elapsed();
                let start = std::time::Instant::now();
                runner.backward(&ctx, &upstream).unwrap();
                ctx.synchronize().unwrap();
                let backward = start.elapsed();
                let start = std::time::Instant::now();
                let params = RangerUpdateParams { radam: RAdamUpdateParams {
                    step, learning_rate: 0.0005, ..Default::default() }, ..Default::default() };
                runner.step_with_norm(&ctx, params, groups, false, 0.0001, norm.as_ref()).unwrap();
                ctx.synchronize().unwrap();
                if step > 6 {
                    eprintln!("packed FT {width}/{threat_width} half={half} keep={keep} step={step} forward={forward:?} backward={backward:?} ranger={:?}", start.elapsed());
                }
            }
            return;
        }
        let start = std::time::Instant::now();
        runner.forward(&ctx, &indices, &indices).unwrap(); ctx.synchronize().unwrap();
        let forward = start.elapsed();
        let measure = |f: &mut dyn FnMut()| {
            let start = std::time::Instant::now(); f(); ctx.synchronize().unwrap(); start.elapsed()
        };
        let shape = PackedFtShape { active, ..s };
        let forward_first = measure(&mut || ft_accumulate_mode(&ctx, &runner.first_indices, &runner.weights,
            &runner.bias, &runner.first, shape, i32::from(shape.fake_quant), true).unwrap());
        let forward_second = measure(&mut || ft_accumulate_mode(&ctx, &runner.second_indices, &runner.weights,
            &runner.bias, &runner.second, shape, i32::from(shape.fake_quant), true).unwrap());
        let forward_activation = measure(&mut || activate(&ctx, &runner.first, &runner.second, &runner.output,
            batch, width, shape.fake_quant).unwrap());
        eprintln!("packed FT forward detail: first={forward_first:?} second={forward_second:?} activation={forward_activation:?}");
        let clear = measure(&mut || { runner.gradients.fill(&ctx, 0.0).unwrap(); runner.bias_gradient.fill(&ctx, 0.0).unwrap(); });
        let activation = measure(&mut || activation_backward(&ctx, &runner.first, &runner.second, &upstream,
            &runner.first_gradient, &runner.second_gradient, batch, width).unwrap());
        let mut first_sample = vec![0.0; width];
        runner.first_gradient.download_prefix(&ctx, &mut first_sample).unwrap();
        eprintln!("packed FT first sample zero gradients={}/{}", first_sample.iter().filter(|&&v| v == 0.0).count(), width);
        let first = measure(&mut || ft_backward_mode(&ctx, &runner.first_indices, &runner.first_gradient,
            &runner.gradients, &runner.bias_gradient, shape, half, true, true, true).unwrap());
        let second = measure(&mut || ft_backward_mode(&ctx, &runner.second_indices, &runner.second_gradient,
            &runner.gradients, &runner.bias_gradient, shape, half, true, true, true).unwrap());
        let shared = measure(&mut || check(unsafe { bulletou_sfnn2_packed_shared_gradient(ctx.as_ptr(),
            runner.gradients.as_ptr(), width, threat_width, s.piece_rows, s.ek_rows, s.shared_piece_rows, 1, std::ptr::null_mut()) }).unwrap());
        eprintln!("packed FT backward detail: clear={clear:?} activation={activation:?} first={first:?} second={second:?} shared={shared:?}");
        let start = std::time::Instant::now();
        runner.backward(&ctx, &upstream).unwrap(); ctx.synchronize().unwrap();
        let backward = start.elapsed();
        let start = std::time::Instant::now();
        runner.step(&ctx, RAdamUpdateParams { learning_rate: 0.001, ..Default::default() },
            PackedFtOptimizerGroups { piece_lr_mult: 0.25, threat_lr_mult: 0.5, physical_decay: 0.02, shared_decay: 0.02 }, true).unwrap();
        ctx.synchronize().unwrap();
        eprintln!("packed FT batch={batch} forward={forward:?} backward={backward:?} optimizer={:?}",start.elapsed());
    }

    #[test]
    #[ignore = "requires CUDA; run after the active training process has stopped"]
    fn packed_ft_matches_existing_full_width_ft() {
        let ctx = Context::new(0).unwrap();
        let rows = 2 + 216720 + 1;
        let first = [0, 2, 3, 216722, 1, 74, -1, -1];
        let second = [1, 3, 74, -1, 0, 2, 216722, -1];
        let upstream_values = [0.1, -0.2, 0.3, -0.4, -0.2, 0.1, -0.4, 0.3];
        let indices_a = I32Buffer::from_host(&ctx, &first).unwrap();
        let indices_b = I32Buffer::from_host(&ctx, &second).unwrap();
        let upstream = F32Buffer::from_host(&ctx, &upstream_values).unwrap();
        let bias_values = [0.113, 0.205, 0.311, 0.407];
        let bias = F32Buffer::from_host(&ctx, &bias_values).unwrap();

        for threat_width in [2, 4] {
            for threat_factorizer in [false, true] {
                for fake_quant in [false, true] {
                  for half_grad in [false, true] {
                    let s = PackedFtShape { batch: 2, active: 4, width: 4, threat_width,
                        piece_rows: 2, ek_rows: 1, shared_piece_rows: 1, threat_factorizer, threat_square_factorize: false, fake_quant };
                    let threat_offset = 8;
                    let ek_offset = threat_offset + 216720 * threat_width;
                    let piece_shared_offset = ek_offset + 4;
                    let shared_offset = piece_shared_offset + 4;
                    let mut packed = vec![0.0; s.weight_elements().unwrap()];
                    let mut full = vec![0.0; rows * 4];
                    packed[piece_shared_offset..piece_shared_offset + 4].copy_from_slice(&[0.003, -0.004, 0.005, -0.006]);
                    for row in [0usize, 1, 2, 3, 74, 216722] {
                        for col in 0..4 {
                            let value = 0.01 * (1 + (row + col) % 7) as f32;
                            if row < 2 {
                                packed[row * 4 + col] = value;
                                full[row * 4 + col] = value + packed[piece_shared_offset + col];
                            } else if row == 216722 {
                                packed[ek_offset + col] = value;
                                full[row * 4 + col] = value;
                            } else {
                                let compact = if col < threat_width / 2 { Some(col) }
                                    else if col >= 2 && col < 2 + threat_width / 2 { Some(col - 2 + threat_width / 2) }
                                    else { None };
                                if let Some(c) = compact {
                                    packed[threat_offset + (row - 2) * threat_width + c] = value;
                                }
                            }
                        }
                    }
                    // Threat rows 0 and 1 share pair 0; row 72 uses pair 1.
                    if threat_factorizer {
                        for (pair, value) in [(0, 0.007), (1, -0.011)] {
                            packed[shared_offset + pair * threat_width..shared_offset + (pair + 1) * threat_width].fill(value);
                        }
                    }
                    for row in [2usize, 3, 74] {
                        let pair = if row == 74 { 1 } else { 0 };
                        for compact in 0..threat_width {
                            let col = if compact < threat_width / 2 { compact } else { 2 + compact - threat_width / 2 };
                            full[row * 4 + col] = packed[threat_offset + (row - 2) * threat_width + compact]
                                + if threat_factorizer { packed[shared_offset + pair * threat_width + compact] } else { 0.0 };
                        }
                    }
                    let mut runner = PackedFtRunner::new(&ctx, s, &packed, &bias_values).unwrap();
                    runner.set_half_gradients(half_grad);
                    let packed_out = runner.forward(&ctx, &first, &second).unwrap().download(&ctx).unwrap();
                    let full_weights = F32Buffer::from_host(&ctx, &full).unwrap();
                    let full_out = F32Buffer::new(&ctx, 8).unwrap();
                    let full_grad = F32Buffer::new(&ctx, rows * 4).unwrap();
                    let full_bias_grad = F32Buffer::new(&ctx, 4).unwrap();
                    let mode = if fake_quant { 2 } else { 0 };
                    sfnn2_ft::forward_backward_factorized_mode(&ctx, &indices_a, &indices_b, &full_weights,
                        &bias, &full_out, None, 2, 4, rows, 4, mode, None, None, None, false).unwrap();
                    let expected_out = full_out.download(&ctx).unwrap();
                    for (actual, expected) in packed_out.iter().zip(&expected_out) {
                        assert!((actual - expected).abs() < 1e-6, "forward {s:?}: {actual} != {expected}");
                    }
                    sfnn2_ft::forward_backward_factorized_mode(&ctx, &indices_a, &indices_b, &full_weights,
                        &bias, &full_out, Some(sfnn2_ft::Gradients { upstream: &upstream, weights: &full_grad,
                            bias: &full_bias_grad }), 2, 4, rows, 4, mode, None, None, None, half_grad).unwrap();
                    let expected_grad = full_grad.download(&ctx).unwrap();
                    let expected_bias = full_bias_grad.download(&ctx).unwrap();
                    let (packed_grad, packed_bias) = runner.backward(&ctx, &upstream).unwrap();
                    let packed_grad = packed_grad.download(&ctx).unwrap();
                    let packed_bias = packed_bias.download(&ctx).unwrap();
                    for (actual, expected) in packed_bias.iter().zip(&expected_bias) {
                        assert!((actual - expected).abs() < 1e-6, "bias {s:?}: {actual} != {expected}");
                    }
                    for row in [0usize, 1, 216722] {
                        let offset = if row == 216722 { ek_offset } else { row * 4 };
                        for col in 0..4 {
                            assert!((packed_grad[offset + col] - expected_grad[row * 4 + col]).abs() < 1e-6);
                        }
                    }
                    for col in 0..4 {
                        assert!((packed_grad[piece_shared_offset + col] - expected_grad[col]
                            - expected_grad[4 + col]).abs() < 1e-6);
                    }
                    for row in [2usize, 3, 74] {
                        for compact in 0..threat_width {
                            let col = if compact < threat_width / 2 { compact } else { 2 + compact - threat_width / 2 };
                            assert!((packed_grad[threat_offset + (row - 2) * threat_width + compact]
                                - expected_grad[row * 4 + col]).abs() < 1e-6);
                        }
                    }
                    if threat_factorizer {
                        for compact in 0..threat_width {
                            let col = if compact < threat_width / 2 { compact } else { 2 + compact - threat_width / 2 };
                            assert!((packed_grad[shared_offset + compact] - expected_grad[2*4 + col]
                                - expected_grad[3*4 + col]).abs() < 1e-6);
                            assert!((packed_grad[shared_offset + threat_width + compact]
                                - expected_grad[74*4 + col]).abs() < 1e-6);
                        }
                    }
                    assert!(runner.forward_integer(&ctx, &first, &second).is_err());
                    runner.discard_pending();
                    let integer_out = runner.forward_integer(&ctx, &first, &second).unwrap().download(&ctx).unwrap();
                    sfnn2_ft::forward_backward_factorized_mode(&ctx, &indices_a, &indices_b, &full_weights,
                        &bias, &full_out, None, 2, 4, rows, 4, 1, None, None, None, false).unwrap();
                    assert_eq!(integer_out, full_out.download(&ctx).unwrap(), "integer FT {s:?}");
                  }
                }
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA; run after the active training process has stopped"]
    fn packed_i8_byte_derivatives_match_float_cache() {
        let ctx = Context::new(0).unwrap();
        for width in [16, 1024] {
            let s = PackedFtShape { batch: 1024, active: 2, width, threat_width: 8,
                piece_rows: 3, ek_rows: 0, shared_piece_rows: 0, threat_factorizer: false, threat_square_factorize: false, fake_quant: true };
            let mut weights = vec![0.; s.weight_elements().unwrap()];
            for (i, w) in weights[..3*width].iter_mut().enumerate() {
                *w = ((i*13 % 129) as f32 - 64.) / 256.;
            }
            let bias: Vec<_> = (0..width).map(|i| [-1.,0.,1./256.,0.25,0.75,254./256.,255./256.,2.][i%8]).collect();
            let a: Vec<i32> = (0..1024).flat_map(|i| [i%3, -1]).collect();
            let b: Vec<i32> = (0..1024).flat_map(|i| [(i+1)%3, 3]).collect();
            let encode = |v: &[i32]| v.iter().flat_map(|x| x.to_le_bytes().into_iter().take(3)).collect::<Vec<_>>();
            let (pa, pb) = (encode(&a), encode(&b));
            let g = F32Buffer::from_host(&ctx, &(0..width*s.batch).map(|i| ((i%13) as f32-6.) / 1048576.).collect::<Vec<_>>()).unwrap();
            for half in [true, false] {
                for keep in [0.5, 1.] {
                    let run = |bytes: bool| {
                        let mut r = PackedFtRunner::new(&ctx,s,&weights,&bias).unwrap();
                        r.set_i8_clamp(true);
                        r.byte_pre_enabled = bytes;
                        r.set_half_gradients(half);
                        r.set_gradient_sampling(&ctx, keep, 42).unwrap();
                        let out = unsafe { r.forward_validated_packed24(&ctx,&a,&b,2,
                            Some((&pa,&pb)),false,None,bytes,false) }.unwrap().download(&ctx).unwrap();
                        let out = if bytes {
                            out[..width*s.batch/4].iter().flat_map(|v| v.to_bits().to_le_bytes())
                                .map(|v| f32::from(v)/128.).collect()
                        } else { out };
                        assert_eq!(r.byte_pre, bytes);
                        let (dw, db) = r.backward(&ctx,&g).unwrap();
                        (out,dw.download(&ctx).unwrap(),db.download(&ctx).unwrap(),
                         r.sampling.as_ref().map(|v| v.2.download(&ctx).unwrap()))
                    };
                    let (o,w,bias_grad,f) = run(false);
                    let (x,y,z,t) = run(true);
                    assert!(o == x && f == t, "width={width} half={half} keep={keep}");
                    for (a,b) in w.iter().chain(&bias_grad).zip(y.iter().chain(&z)) {
                        assert!((a-b).abs()<1.0e-7, "width={width} half={half} keep={keep} {a} vs {b}");
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn offset_binary_pack_matches_integer_at_accumulator_boundary() {
        let ctx = Context::new(0).unwrap();
        for active in [257,258,300] {
            let s = PackedFtShape { batch: 2, active, width: 16, threat_width: 8,
                piece_rows: 1, ek_rows: 0, shared_piece_rows: 0, threat_factorizer: false, threat_square_factorize: false, fake_quant: true };
            let mut w = vec![0.; s.weight_elements().unwrap()];
            for (i,x) in w[..24].iter_mut().enumerate() {
                *x = [-1.,-0.25,0.,0.125,1.,0.25,0.0625,-0.125][i%8];
            }
            let mut runner = PackedFtRunner::new(&ctx,s,&w,&[0.;16]).unwrap();
            let mut a = vec![0; 2*active];
            a[active..].fill(1);
            let mut b = a.clone();
            b.rotate_left(active);
            let expected = runner.forward_integer(&ctx,&a,&b).unwrap().download(&ctx).unwrap();
            let pre = runner.first.download(&ctx).unwrap();
            runner.set_i8_clamp(true);
            runner.byte_pre_enabled = false;
            assert_eq!(expected,runner.forward(&ctx,&a,&b).unwrap().download(&ctx).unwrap());
            assert_eq!(pre,runner.first.download(&ctx).unwrap());
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn packed_training_i8_pairs_match_integer_reference() {
        let ctx = Context::new(0).unwrap();
        let s = PackedFtShape {batch: 5, active: 257, width:1536, threat_width:512, piece_rows:73305,
            ek_rows:1296, shared_piece_rows:1629, threat_factorizer:true, threat_square_factorize: false, fake_quant:true};
        let mut w = vec![0.0; s.weight_elements().unwrap()];
        for i in 0..4*1536 { w[i] = ((i*73%521) as f32-260.0)/256.0; }
        for i in 0..6*512 { w[73305*1536+i]=((i*17%355) as f32-177.0)/256.0; }
        w[73305*1536+216720*512..].fill(0.03125);
        let bias:Vec<_>=(0..1536).map(|i| (i%193) as f32/256.0).collect();
        let mut r=PackedFtRunner::new(&ctx,s,&w,&bias).unwrap();
        let mut a = vec![-1; s.batch*s.active];
        a[0..6].copy_from_slice(&[0,1,73305,73306,290025,73308]);
        a[257..514].fill(1);
        a[514..771].fill(73306);
        a[771..774].copy_from_slice(&[290025,2,73307]);
        // Eight live tail rows outside the Threat prefix followed by
        // interleaved Threat, piece and EK rows, then padding.
        a[1028..1068].fill(2);
        a[1068..1072].copy_from_slice(&[73305,1,73306,290025]);
        let mut b=a.clone(); b.rotate_left(257);
        let reference=r.forward_integer(&ctx,&a,&b).unwrap().download(&ctx).unwrap();
        let pre=r.first.download(&ctx).unwrap();
        r.set_i8_clamp(true);
        r.byte_pre_enabled = false;
        let y=r.forward(&ctx,&a,&b).unwrap().download(&ctx).unwrap();
        assert_eq!(pre,r.first.download(&ctx).unwrap());
        assert_eq!(reference,y);
        r.discard_pending();
        r.byte_pre_enabled = true;
        let packed = r.forward(&ctx,&a,&b).unwrap().download(&ctx).unwrap();
        assert!(r.byte_pre);
        assert_eq!(reference, packed);
        let raw = r.first.download(&ctx).unwrap();
        let bytes = raw.iter().flat_map(|x| x.to_ne_bytes()).take(pre.len());
        assert!(bytes.eq(pre.iter().map(|x| (x*256.).clamp(0.,255.) as u8)));
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn packed_training_i8_matches_engine_and_preserves_master() {
        let ctx = Context::new(0).unwrap();
        // A partial Threat width can split a warp in the tiled int8 path.
        for (width, tw) in [(16, 8), (16, 6), (16, 16), (256, 24)] {
            let s = PackedFtShape { batch: 2, active: 4, width, threat_width: tw, piece_rows: 3,
                ek_rows: 1, shared_piece_rows: 1, threat_factorizer: true, threat_square_factorize: false, fake_quant: true };
            let mut weights = vec![0.0; s.weight_elements().unwrap()];
            let ek = 3 * width + 216720 * tw;
            weights[..width].fill(0.75);
            weights[width..2*width].fill(-0.125);
            weights[2*width..3*width].fill(0.125);
            weights[3*width..3*width+tw].fill(-0.90);
            weights[ek..ek+width].fill(0.125);
            weights[ek+width..ek+2*width].fill(0.05);
            weights[ek+2*width..].fill(0.1);
            let first = [0, 1, 3, -1, 0, 216723, 216722, -1];
            let second = [2, 1, 4, -1, 2, -1, -1, -1];
            let mut r = PackedFtRunner::new(&ctx, s, &weights, &vec![0.25; width]).unwrap();
            let expected = r.forward_integer(&ctx, &first, &second).unwrap().download(&ctx).unwrap();
            let old = r.forward(&ctx, &first, &second).unwrap().download(&ctx).unwrap();
            assert_ne!(old, expected);
            r.discard_pending();
            // Reuse compacted indices, including the scalar fallback for
            // unaligned Threat widths. Both sides have trailing padding.
            r.set_i8_clamp(true);
            r.set_fake_quant(false).unwrap();
            r.forward(&ctx, &first, &second).unwrap();
            r.discard_pending();
            let fast = r.i8_forward_available();
            assert_eq!(r.repeat_integer(&ctx, fast).unwrap().download(&ctx).unwrap(), expected);
            r.discard_pending();
            r.set_fake_quant(true).unwrap();
            let got = r.forward(&ctx, &first, &second).unwrap().download(&ctx).unwrap();
            assert_eq!(got, expected);
            let upstream = F32Buffer::from_host(&ctx, &vec![1.0; width*2]).unwrap();
            let (g, _) = r.backward(&ctx, &upstream).unwrap();
            assert!(g.download(&ctx).unwrap().iter().any(|&x| x != 0.0));
            assert_eq!(r.weights.download(&ctx).unwrap(), weights);
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn packed_integer_ft_matches_weight_clip_and_accumulator_wrap() {
        let ctx = Context::new(0).unwrap();
        let s = PackedFtShape { batch: 1, active: 300, width: 4, threat_width: 2,
            piece_rows: 1, ek_rows: 0, shared_piece_rows: 0, threat_factorizer: false, threat_square_factorize: false, fake_quant: false };
        let mut packed = vec![0.0; s.weight_elements().unwrap()];
        packed[..4].copy_from_slice(&[1.0, -1.0, 0.75, -0.75]);
        let mut full = vec![0.0; (1 + 216720) * 4];
        full[..4].copy_from_slice(&packed[..4]);
        let first = vec![0; 300];
        let second = vec![-1; 300];
        let mut runner = PackedFtRunner::new(&ctx, s, &packed, &[0.0; 4]).unwrap();
        let got = runner.forward_integer(&ctx, &first, &second).unwrap().download(&ctx).unwrap();
        let stm = I32Buffer::from_host(&ctx, &first).unwrap();
        let nstm = I32Buffer::from_host(&ctx, &second).unwrap();
        let weights = F32Buffer::from_host(&ctx, &full).unwrap();
        let bias = F32Buffer::from_host(&ctx, &[0.0; 4]).unwrap();
        let output = F32Buffer::new(&ctx, 4).unwrap();
        sfnn2_ft::forward_backward_factorized_mode(&ctx, &stm, &nstm, &weights, &bias,
            &output, None, 1, 300, 1 + 216720, 4, 1, None, None, None, false).unwrap();
        assert_eq!(got, output.download(&ctx).unwrap());
        // The positive and negative accumulators wrap to opposite signs.
        assert_eq!(got, [0.0, 127.0 / 128.0, 0.0, 0.0]);
    }

    #[test]
    #[ignore = "requires CUDA; run after the active training process has stopped"]
    fn packed_ft_and_dense_loss_train_together() {
        let ctx = Context::new(0).unwrap();
        let s = PackedFtShape { batch: 1, active: 2, width: 4, threat_width: 2,
            piece_rows: 1, ek_rows: 0, shared_piece_rows: 1, threat_factorizer: true, threat_square_factorize: false, fake_quant: false };
        let mut ft = vec![0.0; s.weight_elements().unwrap()];
        ft[..4].copy_from_slice(&[0.1, 0.05, 0.15, 0.05]);
        ft[4..6].copy_from_slice(&[0.05, 0.1]);
        let mut runner = PackedFtRunner::new(&ctx, s, &ft, &[0.2, 0.3, 0.25, 0.2]).unwrap();
        let dense = [vec![0.01; 64], vec![0.15; 16], vec![0.02; 1024], vec![0.1; 32],
            vec![0.01; 96], vec![0.0; 1]];
        let weights = dense.iter().map(|v| F32Buffer::from_host(&ctx, v).unwrap()).collect::<Vec<_>>();
        let gradients = dense.iter().map(|v| F32Buffer::new(&ctx, v.len()).unwrap()).collect::<Vec<_>>();
        let optimizers = dense.iter().map(|v| RangerParamState::from_host_weights(&ctx, v).unwrap()).collect::<Vec<_>>();
        let dense_weights = || sfnn2_dense::Weights { w1: &weights[0], b1: &weights[1], w2: &weights[2],
            b2: &weights[3], w3: &weights[4], b3: &weights[5] };
        let buckets = I32Buffer::from_host(&ctx, &[0]).unwrap();
        let target = F32Buffer::from_host(&ctx, &[0.8]).unwrap();
        let entry = F32Buffer::from_host(&ctx, &[1.0]).unwrap();
        let output = F32Buffer::new(&ctx, 1).unwrap();
        let ft_gradient = F32Buffer::new(&ctx, 4).unwrap();
        let loss = ScalarLossWorkspace::new(&ctx, ScalarLossWorkspaceLayout::new(1)).unwrap();
        let mut loss_history = Vec::new();
        let groups = PackedFtOptimizerGroups { piece_lr_mult: 1.0, threat_lr_mult: 1.0,
            physical_decay: 0.0, shared_decay: 0.0 };
        for step in 1..=32 {
            let ft_output = runner.forward(&ctx, &[0, 1], &[0, -1]).unwrap();
            sfnn2_dense::forward_backward(&ctx, ft_output, &buckets, dense_weights(), &output,
                None, 1, 4, 1).unwrap();
            scalar_loss_device_from_buffers(&ctx, ScalarLossKind::BceWithLogits, 1.0, 1,
                &output, &target, &entry, &loss).unwrap();
            loss_history.push(loss.download(&ctx).unwrap().mean);
            sfnn2_dense::forward_backward(&ctx, ft_output, &buckets, dense_weights(), &output,
                Some(sfnn2_dense::Gradients { upstream: &loss.mean_output_gradients, input: &ft_gradient,
                    w1: &gradients[0], b1: &gradients[1], w2: &gradients[2], b2: &gradients[3],
                    w3: &gradients[4], b3: &gradients[5] }), 1, 4, 1).unwrap();
            runner.backward(&ctx, &ft_gradient).unwrap();
            runner.step(&ctx, RAdamUpdateParams { step, learning_rate: 0.01, ..Default::default() },
                groups, false).unwrap();
            for i in 0..weights.len() {
                ranger_update_device(&ctx, RangerUpdateParams {
                    radam: RAdamUpdateParams { step, learning_rate: 0.01, ..Default::default() },
                    ..Default::default()
                }, RangerDeviceStateMut { gradients: &gradients[i], weights: &weights[i],
                    momentum: &optimizers[i].momentum, velocity: &optimizers[i].velocity,
                    slow_params: &optimizers[i].slow_params }).unwrap();
            }
        }
        assert!(loss_history[31] < loss_history[0], "{} -> {}", loss_history[0], loss_history[31]);
        let after = runner.snapshot(&ctx).unwrap();
        assert_ne!(&after.weights[..4], &ft[..4]);
        assert_ne!(&after.weights[4..6], &ft[4..6]);
        let shared_piece = 4 + 216720 * 2;
        let shared_threat = shared_piece + 4;
        assert!(after.weights[shared_piece..shared_piece + 4].iter().any(|&v| v != 0.0));
        assert!(after.weights[shared_threat..shared_threat + 2].iter().any(|&v| v != 0.0));
        for i in [0, 2, 4] {
            let after = weights[i].download(&ctx).unwrap();
            assert!(after.iter().zip(&dense[i]).any(|(a, b)| (a - b).abs() > 1e-7), "dense group {i}");
        }
    }

    #[test]
    #[ignore = "requires CUDA; run after the active training process has stopped"]
    fn compact_rows_expand_and_accumulate_across_pair_boundary() {
        let ctx = Context::new(0).unwrap();
        // Rows 70, 71 belong to pair 0; 72, 73 belong to pair 1.
        let physical = F32Buffer::from_host(&ctx, &[1.0; 16]).unwrap();
        let mut shared_values = vec![0.0; 324 * 4];
        shared_values[..4].fill(2.0);
        shared_values[4..8].fill(3.0);
        let shared = F32Buffer::from_host(&ctx, &shared_values).unwrap();
        let output = F32Buffer::new(&ctx, 32).unwrap();
        expand(&ctx, &physical, Some(&shared), &output, 70, 4, 8, 4).unwrap();
        let actual = output.download(&ctx).unwrap();
        for row in 0..4 {
            let value = if row < 2 { 3.0 } else { 4.0 };
            assert_eq!(&actual[row*8..row*8+8], &[value,value,0.0,0.0,value,value,0.0,0.0]);
        }
        let upstream = F32Buffer::from_host(&ctx, &[1.0; 32]).unwrap();
        let physical_grad = F32Buffer::from_host(&ctx, &[0.0; 16]).unwrap();
        let shared_grad = F32Buffer::from_host(&ctx, &vec![0.0; 324*4]).unwrap();
        accumulate(&ctx, &upstream, &physical_grad, Some(&shared_grad), 70, 4, 8, 4).unwrap();
        assert_eq!(physical_grad.download(&ctx).unwrap(), vec![1.0; 16]);
        let shared_actual = shared_grad.download(&ctx).unwrap();
        assert_eq!(&shared_actual[..8], &[2.0; 8]);
        assert!(shared_actual[8..].iter().all(|&v| v == 0.0));
        expand(&ctx, &physical, None, &output, 70, 4, 8, 4).unwrap();
        assert_eq!(&output.download(&ctx).unwrap()[..8], &[1.0,1.0,0.0,0.0,1.0,1.0,0.0,0.0]);
        accumulate(&ctx, &upstream, &physical_grad, None, 70, 4, 8, 4).unwrap();
        assert_eq!(physical_grad.download(&ctx).unwrap(), vec![2.0; 16]);
        assert!(expand(&ctx, &physical, None, &output, 70, 4, 8, 3).is_err());
        assert!(expand(&ctx, &physical, Some(&shared), &output, 216719, 4, 8, 4).is_err());
        clip(&ctx, &physical, Some(&shared), 70, 4, 8, 4).unwrap();
        expand(&ctx, &physical, Some(&shared), &output, 70, 4, 8, 4).unwrap();
        let limit = 127.0 / 256.0;
        assert_eq!(&output.download(&ctx).unwrap()[..8], &[limit,limit,0.0,0.0,limit,limit,0.0,0.0]);
        assert_eq!(shared.download(&ctx).unwrap(), shared_values);
    }

    #[test]
    #[ignore = "requires CUDA; run after the active training process has stopped"]
    fn packed_rows_support_shared_offsets_and_reject_overlap() {
        let ctx = Context::new(0).unwrap();
        let shape = PackedRows { first: 70, rows: 4, width: 8, threat_width: 4,
            physical_offset: 3, shared_offset: Some(19) };
        let mut host = vec![0.0; 19 + 324*4];
        host[3..19].fill(1.0);
        host[19..27].fill(2.0);
        let weights = F32Buffer::from_host(&ctx, &host).unwrap();
        let output = F32Buffer::new(&ctx, 32).unwrap();
        expand_packed(&ctx, &weights, &output, shape).unwrap();
        assert_eq!(&output.download(&ctx).unwrap()[..8], &[3.0,3.0,0.0,0.0,3.0,3.0,0.0,0.0]);
        let upstream = F32Buffer::from_host(&ctx, &[1.0; 32]).unwrap();
        let grads = F32Buffer::from_host(&ctx, &vec![0.0; host.len()]).unwrap();
        accumulate_packed(&ctx, &upstream, &grads, shape).unwrap();
        let got = grads.download(&ctx).unwrap();
        assert_eq!(&got[3..19], &[1.0; 16]);
        assert_eq!(&got[19..27], &[2.0; 8]);
        assert!(expand_packed(&ctx, &weights, &output, PackedRows { shared_offset: Some(18), ..shape }).is_err());
        assert!(expand_packed(&ctx, &weights, &output, PackedRows { physical_offset: usize::MAX, ..shape }).is_err());
        clip_packed(&ctx, &weights, shape).unwrap();
        expand_packed(&ctx, &weights, &output, shape).unwrap();
        assert_eq!(output.download(&ctx).unwrap()[0], 127.0 / 256.0);
    }

    #[test]
    #[ignore = "requires CUDA; run after the active training process has stopped"]
    fn packed_ft_accumulates_piece_threat_and_ek() {
        let ctx = Context::new(0).unwrap();
        let s = PackedFtShape { batch: 1, active: 6, width: 4, threat_width: 2,
            piece_rows: 2, ek_rows: 1, shared_piece_rows: 1, threat_factorizer: true, threat_square_factorize: false, fake_quant: false };
        let threat = 8;
        let ek = threat + 216720*2;
        let shared_piece = ek + 4;
        let shared_threat = shared_piece + 4;
        let mut host = vec![0.0; shared_threat + 324*2];
        host[..8].fill(1.0);
        host[threat..threat+4].fill(3.0);
        host[ek..ek+4].fill(5.0);
        host[shared_piece..shared_piece+4].fill(2.0);
        host[shared_threat..shared_threat+2].fill(4.0);
        let weights = F32Buffer::from_host(&ctx, &host).unwrap();
        let indices = I32Buffer::from_host(&ctx, &[0,1,2,3,216722,-1]).unwrap();
        let bias = F32Buffer::from_host(&ctx, &[1.0; 4]).unwrap();
        let out = F32Buffer::new(&ctx, 4).unwrap();
        ft_accumulate(&ctx, &indices, &weights, &bias, &out, s).unwrap();
        assert_eq!(out.download(&ctx).unwrap(), vec![26.0,12.0,26.0,12.0]);
        let upstream = F32Buffer::from_host(&ctx, &[1.0,2.0,3.0,4.0]).unwrap();
        let gradients = F32Buffer::from_host(&ctx, &vec![0.0; host.len()]).unwrap();
        let bias_gradient = F32Buffer::from_host(&ctx, &[0.0; 4]).unwrap();
        ft_backward(&ctx, &indices, &upstream, &gradients, &bias_gradient, s).unwrap();
        let got = gradients.download(&ctx).unwrap();
        assert_eq!(bias_gradient.download(&ctx).unwrap(), vec![1.0,2.0,3.0,4.0]);
        assert_eq!(&got[shared_piece..shared_piece+4], &[2.0,4.0,6.0,8.0]);
        assert_eq!(&got[shared_threat..shared_threat+2], &[2.0,6.0]);
        assert_eq!(&got[ek..ek+4], &[1.0,2.0,3.0,4.0]);
        indices.upload(&ctx, &[0,1,2,3,216723,-1]).unwrap();
        ft_accumulate(&ctx, &indices, &weights, &bias, &out, s).unwrap();
        assert!(out.download(&ctx).unwrap().iter().all(|x| x.is_nan()));
        host.fill(0.0);
        host[0] = 1.0;
        host[shared_piece] = 1.5 / 256.0;
        host[threat] = 0.5 / 256.0;
        host[shared_threat] = 1.0 / 256.0;
        weights.upload(&ctx, &host).unwrap();
        indices.upload(&ctx, &[0,2,-1,-1,-1,-1]).unwrap();
        bias.upload(&ctx, &[0.5/256.0,0.0,0.0,0.0]).unwrap();
        ft_accumulate(&ctx, &indices, &weights, &bias, &out, PackedFtShape { fake_quant: true, ..s }).unwrap();
        assert_eq!(out.download(&ctx).unwrap(), vec![1.0 + 4.0/256.0,0.0,0.0,0.0]);
    }

    #[test]
    #[ignore = "requires CUDA; run after the active training process has stopped"]
    fn packed_ft_activation_matches_reference_at_clamps() {
        let ctx = Context::new(0).unwrap();
        let first = F32Buffer::from_host(&ctx, &[0.5,-1.0,0.25,2.0]).unwrap();
        let second = F32Buffer::from_host(&ctx, &[0.25,0.5,0.5,0.25]).unwrap();
        let output = F32Buffer::new(&ctx, 4).unwrap();
        activate(&ctx, &first, &second, &output, 1, 4, true).unwrap();
        assert_eq!(output.download(&ctx).unwrap(), vec![0.125,0.0,0.125,0.125]);
        let upstream = F32Buffer::from_host(&ctx, &[1.0,2.0,3.0,4.0]).unwrap();
        let first_grad = F32Buffer::new(&ctx, 4).unwrap();
        let second_grad = F32Buffer::new(&ctx, 4).unwrap();
        activation_backward(&ctx, &first, &second, &upstream, &first_grad, &second_grad, 1, 4).unwrap();
        assert_eq!(first_grad.download(&ctx).unwrap(), vec![0.25,0.0,0.5,0.0]);
        assert_eq!(second_grad.download(&ctx).unwrap(), vec![1.5,1.0,0.75,2.0]);
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn sampled_ft_gradients_preserve_bias_and_reproduce_draws() {
        let ctx = Context::new(0).unwrap();
        let batch = 512usize;
        let width = 4usize;
        let active = 2usize;
        for half in [false, true] {
            let run = |step: u64| {
                let a = F32Buffer::from_host(&ctx, &vec![0.0001; batch * width]).unwrap();
                let b = F32Buffer::from_host(&ctx, &vec![0.0001; batch * width]).unwrap();
                let bias = F32Buffer::from_host(&ctx, &[0.0; 4]).unwrap();
                let factors = F32Buffer::new(&ctx, batch).unwrap();
                let state = I32Buffer::new(&ctx, 520).unwrap();
                let ia = I32Buffer::from_host(&ctx, &vec![0; batch * active]).unwrap();
                let ib = I32Buffer::from_host(&ctx, &vec![0; batch * active]).unwrap();
                check(unsafe { bulletou_sfnn2_sample_ft_gradients(ctx.as_ptr(), a.as_ptr(), b.as_ptr(),
                    bias.as_ptr(), factors.as_ptr(), state.as_ptr(), ia.as_ptr(), ib.as_ptr(),
                    batch, width, active, 0.5, 42, step, i32::from(half), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), 0, 0, 0, std::ptr::null_mut(), 0, std::ptr::null_mut(), 0, 0, 0, 0) }).unwrap();
                let factors = factors.download(&ctx).unwrap();
                let indices = ia.download(&ctx).unwrap();
                assert_eq!(indices, ib.download(&ctx).unwrap());
                let grad = a.download(&ctx).unwrap();
                assert_eq!(grad, b.download(&ctx).unwrap());
                let kept = factors.iter().filter(|&&x| x != 0.0).count();
                assert!((180..330).contains(&kept), "kept={kept}");
                for (i, &factor) in factors.iter().enumerate() {
                    assert!(factor == 0.0 || (factor - 2.0).abs() < 0.001);
                    assert_eq!(indices[i * active], if factor == 0.0 { -1 } else { 0 });
                    assert!((grad[i * width] - factor * 0.0001).abs() < 0.000001);
                }
                for v in bias.download(&ctx).unwrap() { assert!((v - 0.1024).abs() < 0.00001, "bias={v}"); }
                factors
            };
            assert_eq!(run(1), run(1));
            assert_ne!(run(1), run(2));
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn sampled_ranger_windows_keep_early_rows_and_flush_before_save() {
        check_ranger_window(false);
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn square_factors_window_gradients() {
        check_ranger_window(true);
    }

    fn test_square_map() -> Vec<[i32; 3]> {
        (0..216720).map(|i| [i%24948, 24948+i%24948, 49896+i%5688]).collect::<Vec<_>>()
    }

    fn check_ranger_window(square: bool) {
        let ctx = Context::new(0).unwrap();
        let s = PackedFtShape { batch: 1024, active: 2, width: 1024, threat_width: 8,
            piece_rows: 16, ek_rows: 0, shared_piece_rows: 1, threat_factorizer: true, threat_square_factorize: square, fake_quant: true };
        let groups = PackedFtOptimizerGroups { piece_lr_mult: 0.25, threat_lr_mult: 0.5,
            physical_decay: 0.02, shared_decay: 0.01 };
        let dy = F32Buffer::from_host(&ctx, &vec![1.0 / 65536.0; s.batch * s.width]).unwrap();
        for half in [false, true] {
            let mut ft = PackedFtRunner::new(&ctx, s, &vec![0.; s.weight_elements().unwrap()], &[0.25; 1024]).unwrap();
            if square { ft.configure_threat_factors(&ctx, Some(&test_square_map()), 1.0, 0.15).unwrap(); }
            ft.set_i8_clamp(true);
            ft.set_half_gradients(half);
            ft.set_half_moments(&ctx, half).unwrap();
            ft.set_gradient_sampling(&ctx, 0.5, 42).unwrap();
            let mut last_bias = 0.25;
            let mut old = Vec::new();
            for step in 1..=11 {
                ft.set_update_interval(3, step == 11).unwrap();
                let row = if step == 7 { 3 } else { 1 };
                let x = [row, 16 + row].repeat(s.batch);
                ft.forward(&ctx, &x, &x).unwrap();
                ft.backward(&ctx, &dy).unwrap();
                let params = RangerUpdateParams { radam: RAdamUpdateParams {
                    step, learning_rate: 0.0005, ..Default::default() }, lookahead_period: 6, ..Default::default() };
                ft.step_with_norm(&ctx, params, groups, false, if half { 0.0001 } else { 0. }, None).unwrap();
                let bias = ft.bias.download(&ctx).unwrap()[0];
                assert_ne!(bias, last_bias, "step {step}");
                last_bias = bias;
                let weights = ft.weights.download(&ctx).unwrap();
                if matches!(step, 7 | 8 | 10) {
                    assert!(ft.snapshot(&ctx).is_err());
                    assert!(ft.clip_weights(&ctx).is_err());
                    assert!(weights == old);
                }
                if step == 9 && square {
                    let start = weights.len() - 55584*s.threat_width;
                    for group in [3, 24948+3, 49896+3] {
                        let i = start + group*s.threat_width;
                        assert_ne!(weights[i], old[i], "missing square update at {i}, half={half}");
                    }
                }
                if step == 9 {
                    for i in [3*s.width, 16*s.width + 3*s.threat_width, (16*s.width + 216720*s.threat_width)] {
                        assert_ne!(weights[i], old[i], "missing update at {i}, half={half}");
                    }
                }
                if step == 11 {
                    assert!(weights != old);
                    assert_eq!(ft.snapshot(&ctx).unwrap().optimizer_step, 11);
                    assert!(ft.gradients.download(&ctx).unwrap().iter().all(|&x| x == 0.));
                }
                old = weights;
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn direct_gradient_reuse_handles_second_only_rows_and_scatter() {
        check_second_view_reuse(128, 1.0);
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn sampled_gradient_reuse_handles_second_only_rows_and_scatter() {
        check_second_view_reuse(1024, 0.5);
    }

    fn check_second_view_reuse(width: usize, keep: f32) {
        let ctx = Context::new(0).unwrap();
        let s = PackedFtShape { batch: 1024, active: 257, width, threat_width: 8,
            piece_rows: 16, ek_rows: 2, shared_piece_rows: 1, threat_factorizer: true, threat_square_factorize: false, fake_quant: true };
        let groups = PackedFtOptimizerGroups { piece_lr_mult: 0.25, threat_lr_mult: 0.5,
            physical_decay: 0., shared_decay: 0. };
        let dy = F32Buffer::from_host(&ctx, &vec![1.0 / 65536.0; s.batch * s.width]).unwrap();
        let a = [0,1,16,17,216736].repeat(s.batch);
        let b = [1,2,17,18,216737].repeat(s.batch);
        let c = [3,4,19,20,-1].repeat(s.batch);
        // Force scatter once, then return to gather with stale nonzero rows.
        let mut row = vec![-1; 257];
        row[..5].copy_from_slice(&a[..5]);
        let wide = row.repeat(s.batch);
        for half in [false, true] {
            let new = || PackedFtRunner::new(&ctx, s, &vec![0.; s.weight_elements().unwrap()], &vec![0.25;width]).unwrap();
            let (mut ft, mut reference) = (new(), new());
            for runner in [&mut ft, &mut reference] {
                runner.set_half_gradients(half);
                runner.set_gradient_sampling(&ctx,keep,42).unwrap();
                runner.set_half_moments(&ctx, half).unwrap();
            }
            ft.gradients.fill(&ctx, f32::NAN).unwrap();
            for (index, (first,second)) in [(&a,&b),(&c,&a),(&wide,&wide),(&b,&a),(&a,&c),(&b,&b),(&c,&b)].into_iter().enumerate() {
                let params = RangerUpdateParams { radam: RAdamUpdateParams {
                    step: (index+1) as _, learning_rate: 0.0005, ..Default::default() }, ..Default::default() };
                for (runner, reuse) in [(&mut ft,true), (&mut reference,false)] {
                    unsafe { runner.forward_validated_packed24(&ctx,first,second,first.len()/s.batch,None,false,None,false,false) }.unwrap();
                    if reuse { runner.backward_selected(&ctx, &dy, false, true).unwrap(); }
                    else { runner.backward(&ctx, &dy).unwrap(); }
                    if reuse && keep < 1.0 && index == 0 {
                        assert!(runner.masked_gradients);
                        let grad = runner.gradients.download(&ctx).unwrap();
                        assert!(grad[2*width] > 0.0 && grad[2*width].is_finite());
                        assert!(grad[3*width].is_nan());
                    }
                    runner.step_with_norm(&ctx, params, groups, false, 0.0001, None).unwrap();
                }
                assert!(ft.snapshot(&ctx).unwrap() == reference.snapshot(&ctx).unwrap(), "half={half} update {}", index+1);
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn paired_gradient_reuse_is_safe_across_inactive_rows_and_unpaired_fallback() {
        // Exercise unsplit, inline long-row and partitioned long-row gathers.
        for (interval, threat_width) in [(1, 8), (3, 64), (6, 256)] {
            check_reused_window(interval, threat_width);
        }
    }

    fn check_reused_window(interval: u64, threat_width: usize) {
        let ctx = Context::new(0).unwrap();
        let s = PackedFtShape { batch: 32768, active: 256, width: 1024, threat_width,
            piece_rows: 16, ek_rows: 0, shared_piece_rows: 1, threat_factorizer: true, threat_square_factorize: false, fake_quant: true };
        let groups = PackedFtOptimizerGroups { piece_lr_mult: 0.25, threat_lr_mult: 0.5,
            physical_decay: 0., shared_decay: 0. };
        let dy = F32Buffer::from_host(&ctx, &vec![1.0 / 65536.0; s.batch * s.width]).unwrap();
        let mut ft = PackedFtRunner::new(&ctx, s, &vec![0.; s.weight_elements().unwrap()], &[0.25; 1024]).unwrap();
        let mut reference = PackedFtRunner::new(&ctx, s, &vec![0.; s.weight_elements().unwrap()], &[0.25; 1024]).unwrap();
        for runner in [&mut ft, &mut reference] {
            runner.set_half_gradients(true);
            runner.set_half_moments(&ctx, true).unwrap();
            runner.set_gradient_sampling(&ctx, 0.5, 42).unwrap();
        }
        ft.gradients.fill(&ctx, f32::NAN).unwrap();
        for (index, active) in [2, 2, 256, 2, 2, 2, 2, 256, 2, 2, 2, 2].into_iter().enumerate() {
            ft.set_update_interval(interval, index == 11).unwrap();
            reference.set_update_interval(interval, index == 11).unwrap();
            let piece = index % 2;
            let mut row = vec![-1; active];
            row[..2].copy_from_slice(&[piece as i32, (16+piece) as i32]);
            let rows = row.repeat(s.batch);
            unsafe { ft.forward_validated_packed24(&ctx,&rows,&rows,active,None,false,None,false,false) }.unwrap();
            // A stride of 256 no longer leaves enough space to pair the views.
            // Step 9 exposes public gradients inside an open multi-batch window.
            if index == 6 || index == 8 { ft.backward(&ctx, &dy).unwrap(); }
            else { ft.backward_selected(&ctx, &dy, false, true).unwrap(); }
            let grad = ft.gradients.download(&ctx).unwrap();
            assert!(grad[piece*s.width] > 0.);
            if index == 6 {
                assert!(!ft.masked_gradients);
                assert_eq!(grad[(1-piece)*s.width], 0.);
                assert!(grad.iter().all(|x| x.is_finite()));
            }
            if index == 0 && ft.masked_gradients { assert!(grad[s.width].is_nan()); }
            let params = RangerUpdateParams { radam: RAdamUpdateParams {
                step: (index+1) as _, learning_rate: 0.0005, ..Default::default() }, ..Default::default() };
            ft.step_with_norm(&ctx, params, groups, false, 0.0001, None).unwrap();
            unsafe { reference.forward_validated_packed24(&ctx,&rows,&rows,active,None,false,None,false,false) }.unwrap();
            reference.backward(&ctx, &dy).unwrap();
            reference.step_with_norm(&ctx, params, groups, false, 0.0001, None).unwrap();
            assert_eq!(ft.window.steps, reference.window.steps);
            if ft.window.steps == 0 {
                assert!(ft.snapshot(&ctx).unwrap() == reference.snapshot(&ctx).unwrap(), "interval {interval}, update {}", index + 1);
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn packed_gather_reuses_ranger_gradients_across_view_changes() {
        let ctx = Context::new(0).unwrap();
        let s = PackedFtShape { batch: 1024, active: 4, width: 1024, threat_width: 8,
            piece_rows: 16, ek_rows: 0, shared_piece_rows: 1, threat_factorizer: true, threat_square_factorize: false, fake_quant: true };
        let groups = PackedFtOptimizerGroups { piece_lr_mult: 0.25, threat_lr_mult: 0.5,
            physical_decay: 0., shared_decay: 0. };
        let dy = F32Buffer::from_host(&ctx, &vec![1.0 / 65536.0; s.batch * s.width]).unwrap();
        let a = [0, 1, 16, 17].repeat(s.batch);
        let b = [1, 2, 17, 216735].repeat(s.batch);
        let c = [3, 4, 18, 19].repeat(s.batch);
        for half in [false, true] {
            for keep in [1., 0.5] {
                let mut ft = PackedFtRunner::new(&ctx, s, &vec![0.; s.weight_elements().unwrap()], &[0.25; 1024]).unwrap();
                ft.set_half_gradients(half);
                ft.set_half_moments(&ctx, half).unwrap();
                ft.set_gradient_sampling(&ctx, keep, 42).unwrap();
                for (i, (first, second)) in [(&a, &b), (&c, &a), (&b, &c)].into_iter().enumerate() {
                    ft.forward(&ctx, first, second).unwrap();
                    let actual = ft.backward(&ctx, &dy).unwrap().0.download(&ctx).unwrap();
                    assert!(actual[..s.width * s.piece_rows].iter().any(|&x| x != 0.));
                    assert!(actual[s.width * s.piece_rows..s.width * s.piece_rows + 216720 * s.threat_width]
                        .iter().any(|&x| x != 0.));
                    // Repeat the same sampling step with an explicit clear. Rows
                    // switch sides or disappear entirely between optimizer steps.
                    ft.discard_pending();
                    ft.forward(&ctx, first, second).unwrap();
                    let expected = ft.backward(&ctx, &dy).unwrap().0.download(&ctx).unwrap();
                    assert!(actual == expected, "step {} half={half} keep={keep}", i + 1);
                    let params = RangerUpdateParams { radam: RAdamUpdateParams {
                        step: (i + 1) as _, learning_rate: 0.0005, ..Default::default() }, ..Default::default() };
                    ft.step_with_norm(&ctx, params, groups, false, 0.0001, None).unwrap();
                    assert!(ft.gradients.download(&ctx).unwrap().iter().all(|x| x.to_bits() == 0));
                }
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn packed_gather_accumulates_overlapping_views_and_clears_abandoned_gradients() {
        // Cover both a full batch and a partial final bias group.
        check_overlapping_views(65536);
        check_overlapping_views(1025);
    }

    fn check_overlapping_views(batch: usize) {
        let ctx = Context::new(0).unwrap();
        let s = PackedFtShape { batch, active: 4, width: 8, threat_width: 4,
            piece_rows: 5, ek_rows: 0, shared_piece_rows: 0, threat_factorizer: false, threat_square_factorize: false, fake_quant: false };
        let mut runner = PackedFtRunner::new(&ctx, s, &vec![0.; s.weight_elements().unwrap()], &[0.5; 8]).unwrap();
        // Power-of-two inputs make each FP32 bias sum exact.
        let g = 1.0 / 65536.0;
        let total = g * batch as f32;
        let dy = F32Buffer::from_host(&ctx, &[g,g,g,g,2.*g,2.*g,2.*g,2.*g].repeat(s.batch)).unwrap();
        // Also exercise one-sided sparse rows, including the last Threat row.
        let a = [0, 1, 5, 7].repeat(s.batch);
        let b = [1, 2, 5, 216724].repeat(s.batch);
        for half in [false, true] {
            runner.set_half_gradients(half);
            runner.forward(&ctx, &[3, 4, 6, 8].repeat(s.batch), &b).unwrap();
            runner.backward(&ctx, &dy).unwrap();
            runner.discard_pending();
            runner.forward(&ctx, &a, &b).unwrap();
            let (grad, bias) = runner.backward(&ctx, &dy).unwrap();
            let values = grad.download(&ctx).unwrap();
            assert_eq!(bias.download(&ctx).unwrap(), vec![1.5*total; 8]);
            if std::env::var_os("BULLETOU_FT_ACTIVE_REFERENCE").is_none()
                && std::env::var_os("BULLETOU_SEPARATE_FT_ACTIVATION").is_none()
                && std::env::var_os("BULLETOU_PACKED_PIECE_SCATTER").is_none()
                && std::env::var_os("BULLETOU_THREAT_SCATTER").is_none() {
                let rows = runner.active_rows.as_ref().unwrap().download(&ctx).unwrap();
                assert_eq!(&rows[..7], &[1,1,1,0,0,1,0]);
            }
            // Allow FP16 roundoff only for the non-power-of-two batch.
            let close = |x: f32, expected: f32| {
                let error = (x - total * expected).abs();
                assert!(error == 0.0 || (batch == 1025 && half && expected != 0.0 && error < 1e-7), "{x} != {total} * {expected}");
            };
            // First only, both, second only, then two abandoned rows.
            for (row, expected) in [0.5, 1.5, 1.0, 0.0, 0.0].into_iter().enumerate() {
                for &value in &values[row*8..row*8+8] { close(value, expected); }
            }
            for &value in &values[40..44] { close(value, 1.5); }
            assert!(values[44..48].iter().all(|&v| v == 0.0));
            for &value in &values[48..52] { close(value, 0.5); }
            let last = values.len()-4;
            assert!(values[52..last].iter().all(|&v| v == 0.0));
            for &value in &values[last..] { close(value, 1.0); }
            runner.discard_pending();
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn packed_gather_reuses_blocks_for_long_threat_rows() {
        let ctx = Context::new(0).unwrap();
        let s = PackedFtShape { batch: 32768, active: 6, width: 128, threat_width: 64,
            piece_rows: 1, ek_rows: 0, shared_piece_rows: 0, threat_factorizer: false, threat_square_factorize: false, fake_quant: false };
        let mut r = PackedFtRunner::new(&ctx, s, &vec![0.; s.weight_elements().unwrap()], &[0.5; 128]).unwrap();
        // Five groups of 256 rows with 128 hits each exceed the 1024-block
        // launch cap. The last slot exercises both sides of the threshold.
        let mut a = vec![-1; s.batch * s.active];
        let mut hits = vec![0; 1285];
        for (i, row) in a.chunks_exact_mut(s.active).enumerate() {
            for j in 0..5 {
                let id = 256*j + i%256;
                row[j] = (1 + id) as i32;
                hits[id] += 1;
            }
            let tail = i / 256;
            if tail < 5 && i%256 < 127 + tail {
                row[5] = (1 + 1280 + tail) as i32;
                hits[1280 + tail] += 1;
            }
        }
        let mut b = a.clone();
        b.rotate_left(s.active * 7);
        let g = 1. / 65536.;
        let dy = F32Buffer::from_host(&ctx, &vec![g; s.batch*s.width]).unwrap();
        for half in [false, true] {
            r.set_half_gradients(half);
            r.forward(&ctx, &a, &b).unwrap();
            let values = r.backward(&ctx, &dy).unwrap().0.download(&ctx).unwrap();
            for (i, &n) in hits.iter().enumerate() {
                let start = s.width + i*s.threat_width;
                assert!(values[start..start+s.threat_width].iter().all(|&x| x == n as f32 * g),
                    "half={half} row={i} hits={n}");
            }
            r.discard_pending();
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn packed_threat_lists_cover_short_long_and_empty_rows() {
        let ctx = Context::new(0).unwrap();
        let s = PackedFtShape { batch: 32768, active: 4, width: 256, threat_width: 256,
            piece_rows: 1024, ek_rows: 0, shared_piece_rows: 0, threat_factorizer: false, threat_square_factorize: false, fake_quant: false };
        let mut r = PackedFtRunner::new(&ctx, s, &vec![0.; s.weight_elements().unwrap()], &[0.5; 256]).unwrap();
        let g = 1. / 65536.;
        let dy = F32Buffer::from_host(&ctx, &vec![g; s.batch*s.width]).unwrap();
        let mut a = vec![-1; s.batch*s.active];
        // More short rows than the compact grid covers in a single pass.
        // Also fill the piece ordering scratch before both counters are reset.
        for (i, row) in a.chunks_exact_mut(s.active).enumerate() {
            row[0] = (i % s.piece_rows) as i32;
            row[1] = (s.piece_rows + 2*i) as i32;
            row[2] = row[1]+1;
            row[3] = (s.piece_rows + 216719) as i32;
        }
        let mut b = a.clone();
        for row in b.chunks_exact_mut(s.active) { row[1] += 1; row[2] += 1; }
        for half in [true, false] {
            r.set_half_gradients(half);
            r.forward(&ctx, &a, &b).unwrap();
            let values = r.backward(&ctx, &dy).unwrap().0.download(&ctx).unwrap();
            for (i, row) in values[s.width*s.piece_rows..].chunks_exact(s.width).enumerate() {
                let expected = match i {
                    0 | 65536 => 0.5*g,
                    1..=65535 => g,
                    216719 => s.batch as f32*g,
                    _ => 0.,
                };
                assert!(row.iter().all(|&x| x == expected), "half={half} row={i}");
            }
            r.discard_pending();
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn packed_gather_handles_long_threat_tails_in_both_views() {
        let ctx = Context::new(0).unwrap();
        let s = PackedFtShape { batch: 8192, active: 7, width: 1024, threat_width: 64,
            piece_rows: 1, ek_rows: 0, shared_piece_rows: 0, threat_factorizer: false, threat_square_factorize: false, fake_quant: false };
        let mut r = PackedFtRunner::new(&ctx, s, &vec![0.; s.weight_elements().unwrap()], &[0.5; 1024]).unwrap();
        let mut a = vec![-1; s.batch * s.active];
        // The first row stays on the ordinary path. The remaining four
        // exercise all tail lengths after groups of four contributions.
        for (i, row) in a.chunks_mut(s.active).enumerate() {
            row[0] = 0;
            row[1] = 6;
            for j in 0..5 {
                if i < 2051 - j { row[j+2] = 1 + j as i32; }
            }
        }
        let mut b = a.clone();
        b.rotate_left(s.active * 7);
        let g = 1.0 / 65536.0;
        let mut data = vec![g; s.batch * s.width];
        for row in data.chunks_mut(s.width) { row[s.width/2..].fill(2. * g); }
        let dy = F32Buffer::from_host(&ctx, &data).unwrap();
        for half in [true, false] {
            r.set_gradient_sampling(&ctx, 1., 42).unwrap();
            r.set_half_gradients(half);
            r.forward(&ctx, &a, &b).unwrap();
            let (grad, _) = r.backward(&ctx, &dy).unwrap();
            let values = grad.download(&ctx).unwrap();
            for (j, row) in values[s.width..].chunks_exact(64).take(5).enumerate() {
                let expected = (2051 - j) as f32 * 1.5 * g;
                assert!(row.iter().all(|&x| x == expected), "half={half} row={j}");
            }
            r.discard_pending();

            // Feature 6 occurs once per view on every sample. Compute its
            // expected gradient from the actual draw in double precision.
            r.set_gradient_sampling(&ctx, 0.5, 42).unwrap();
            r.forward(&ctx, &a, &b).unwrap();
            let (grad, _) = r.backward(&ctx, &dy).unwrap();
            let values = grad.download(&ctx).unwrap();
            let factors = r.sampling.as_ref().unwrap().2.download(&ctx).unwrap();
            assert!(factors.iter().filter(|&&x| x > 0.).count() >= 2048);
            let expected = factors.iter().map(|&x| f64::from(x)).sum::<f64>() * 1.5 * f64::from(g);
            for &value in &values[s.width+5*64..s.width+6*64] {
                assert!((f64::from(value) - expected).abs() < 2e-7, "half={half} {value} != {expected}");
            }
            r.discard_pending();
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn packed_gather_preserves_piece_and_partial_threat_columns_in_both_precisions() {
        for half_gradients in [false, true] {
            check_gather_columns(half_gradients);
        }
    }

    fn check_gather_columns(half_gradients: bool) {
        let ctx = Context::new(0).unwrap();
        let s = PackedFtShape { batch: 32768, active: 2, width: 384, threat_width: 128,
            piece_rows: 2, ek_rows: 0, shared_piece_rows: 0, threat_factorizer: false, threat_square_factorize: false, fake_quant: false };
        let mut r = PackedFtRunner::new(&ctx, s, &vec![0.; s.weight_elements().unwrap()], &[0.5; 384]).unwrap();
        r.set_half_gradients(half_gradients);
        let first = [0, 2].repeat(s.batch);
        let second = [1, 2].repeat(s.batch);
        // Exact binary fractions give a distinct sum for each column, even
        // across the 64-column tile boundaries and between perspectives.
        // Keep scaled gradients below the FP16 limit (384 * 4096 / 32).
        let divisor = if half_gradients { 32. } else { 1. };
        let row: Vec<_> = (1..=s.width).map(|i| i as f32 / (65536. * divisor)).collect();
        let dy = F32Buffer::from_host(&ctx, &row.repeat(s.batch)).unwrap();
        r.forward(&ctx, &first, &second).unwrap();
        let (grad, _) = r.backward(&ctx, &dy).unwrap();
        let values = grad.download(&ctx).unwrap();
        let half = s.width / 2;
        for i in 0..s.width {
            let first_sum = (1 + i % half) as f32 * 0.25 / divisor;
            let second_sum = (1 + i % half + half) as f32 * 0.25 / divisor;
            assert_eq!(values[i], first_sum);
            assert_eq!(values[s.width + i], second_sum);
            if i % half < s.threat_width / 2 {
                let col = (i / half) * (s.threat_width / 2) + i % half;
                assert_eq!(values[2 * s.width + col], first_sum + second_sum);
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn packed_gather_preserves_rows_across_length_groups() {
        let ctx = Context::new(0).unwrap();
        // Two complete groups and a partial group, including empty rows.
        // A long Threat row also reuses the same inverse-count workspace.
        let s = PackedFtShape { batch: 65536, active: 2, width: 128, threat_width: 64,
            piece_rows: 2051, ek_rows: 0, shared_piece_rows: 0, threat_factorizer: false, threat_square_factorize: false, fake_quant: false };
        let mut ft = PackedFtRunner::new(&ctx, s, &vec![0.; s.weight_elements().unwrap()], &[0.5; 128]).unwrap();
        let a: Vec<i32> = (0..s.batch).flat_map(|i| {
            let row = if i < 8192 { 1023 } else if i % 3 == 0 { 2050 } else { i % 2049 };
            [row as i32, 2051]
        }).collect();
        // Straddle each quarter boundary in 128..256 and saturate the
        // top bin. Exercise both halves of the bin scan in the same group.
        let mut b = Vec::with_capacity(2 * s.batch);
        for (row, n) in [1, 127, 128, 159, 160, 191, 192, 223, 224, 255, 256].into_iter().enumerate() {
            for _ in 0..n { b.extend([1024 + row as i32, -1]); }
        }
        while b.len() < 2 * s.batch { b.extend([2047, -1]); }
        let g = 1.0 / 65536.0;
        let mut row = [g; 128];
        row[64..].fill(2. * g);
        let dy = F32Buffer::from_host(&ctx, &row.repeat(s.batch)).unwrap();
        for half in [false, true] {
            ft.set_half_gradients(half);
            for keep in [1., 0.5] {
                ft.set_gradient_sampling(&ctx, keep, 42).unwrap();
                ft.forward(&ctx, &a, &b).unwrap();
                let actual = ft.backward(&ctx, &dy).unwrap().0.download(&ctx).unwrap();
                let factors = ft.sampling.as_ref().map(|x| x.2.download(&ctx).unwrap()).unwrap_or_else(|| vec![1.; s.batch]);
                let mut expected = vec![0_f64; s.piece_rows + 1];
                for (i, f) in factors.iter().enumerate() {
                    let delta = f64::from(g) * f64::from(*f);
                    expected[a[2*i] as usize] += 0.5 * delta;
                    expected[b[2*i] as usize] += delta;
                    expected[s.piece_rows] += 0.5 * delta;
                }
                for (i, value) in expected.into_iter().enumerate() {
                    let n = if i == s.piece_rows { s.threat_width } else { s.width };
                    let start = i * s.width;
                    assert!(actual[start..start+n].iter().all(|&x| (f64::from(x)-value).abs() <= 2e-5 * value),
                        "row={i} half={half} keep={keep} got={} expected={value}", actual[start]);
                }
                ft.discard_pending();
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn sampled_l1_norm_ignores_ft_activation_and_corrects_bias() {
        let ctx = Context::new(0).unwrap();
        for (batch, half) in [(128, false), (1024, false), (32768, true)] {
            let s = PackedFtShape { batch, active: 1, width: 1024, threat_width: 8,
                piece_rows: 2, ek_rows: 0, shared_piece_rows: 0, threat_factorizer: false, threat_square_factorize: false, fake_quant: true };
            let mut ft = PackedFtRunner::new(&ctx, s, &vec![0.; s.weight_elements().unwrap()], &[0.5; 1024]).unwrap();
            ft.set_i8_clamp(true);
            ft.set_half_gradients(half);
            ft.sample_from_l1 = true;
            ft.set_gradient_sampling(&ctx, 0.5, 42).unwrap();
            let mut g = vec![0.; batch*s.width];
            for (i, row) in g.chunks_mut(s.width).enumerate() {
                row.fill(if i%2 == 0 { 1./65536. } else { 3./65536. });
            }
            let dy = F32Buffer::from_host(&ctx, &g).unwrap();
            let a = vec![0; batch];
            let b = vec![1; batch];
            ft.forward(&ctx, &a, &b).unwrap();
            ft.backward(&ctx, &dy).unwrap();
            let factors = ft.sampling.as_ref().unwrap().2.download(&ctx).unwrap();
            let mut expected = 0.;
            for (i, &f) in factors.iter().enumerate() {
                if f == 0. { continue; }
                let target = if i%2 == 0 { 4. } else { 4./3. };
                assert!((f-target).abs() < 1e-4, "sample {i}, factor {f}");
                expected += f64::from(f*g[i*s.width]);
            }
            assert!(expected > 0.);
            for v in ft.bias_gradient.download(&ctx).unwrap() {
                assert!((f64::from(v)-expected).abs() < 2e-5*expected);
            }
            for &v in &ft.gradients.download(&ctx).unwrap()[..2*s.width] {
                assert!((2.*f64::from(v)-expected).abs() < 2e-5*expected);
            }
            ft.discard_pending();
            ft.bias.fill(&ctx, 0.).unwrap();
            ft.forward(&ctx, &a, &b).unwrap();
            ft.backward(&ctx, &dy).unwrap();
            assert_eq!(factors, ft.sampling.as_ref().unwrap().2.download(&ctx).unwrap());
            assert!(ft.bias_gradient.download(&ctx).unwrap().iter().all(|&v| v == 0.));
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn sampled_fp16_piece_factors_follow_both_inverse_indices() {
        // Unsplit, inline long-row list, and separate row partition.
        // Stride 129 puts the last valid index on either side of the
        // paired inverse-index kernel's 128-thread loop boundary.
        for (width, active) in [(8, 2), (64, 35), (256, 97), (64, 129)] {
            check_sampled_fp16_inverse_factors(width, active);
        }
    }

    fn check_sampled_fp16_inverse_factors(threat_width: usize, active: usize) {
        let ctx = Context::new(0).unwrap();
        let s = PackedFtShape { batch: 32768, active, width: 1024, threat_width,
            piece_rows: 1025, ek_rows: 0, shared_piece_rows: 0, threat_factorizer: false, threat_square_factorize: false, fake_quant: true };
        let mut ft = PackedFtRunner::new(&ctx, s, &vec![0.; s.weight_elements().unwrap()], &[0.5; 1024]).unwrap();
        ft.set_i8_clamp(true);
        ft.set_half_gradients(true);
        // Put the monitored Threat index beyond the first warp on wide
        // rows. Alternate full and padded rows, keeping padding at the end.
        let indices = |other: bool| {
            let mut rows = vec![-1; s.batch * active];
            for (i, row) in rows.chunks_exact_mut(active).enumerate() {
                // Include long piece lists with several full warps and a tail
                // even at keep=0.25, alongside the ordinary sparse rows.
                row[0] = if i < 511 { 0 } else if other { (i * 37 + 3) % 1025 } else { i % 1025 } as i32;
                let last = active - 1 - usize::from(active > 2 && i % 2 == 0);
                for (j, x) in row[1..last].iter_mut().enumerate() {
                    *x = 1027 + j as i32;
                }
                // Keep one active Threat row short even before sampling.
                if active > 3 && i < 63 { row[1] = 1027 + active as i32; }
                row[last] = if other { 1026 } else { 1025 };
            }
            rows
        };
        let (a, b) = (indices(false), indices(true));
        // Exact FP16 derivatives with varying norms and different perspectives.
        let g = |i: usize| (1 + i % 7) as f32 / 1048576.;
        let mut data = vec![0.; s.batch*s.width];
        for (i, row) in data.chunks_mut(s.width).enumerate() {
            for (col, x) in row.iter_mut().enumerate() {
                *x = g(i) * (1 + col / 64) as f32;
            }
        }
        let dy = F32Buffer::from_host(&ctx, &data).unwrap();
        for keep in [0.25, 0.5] {
            ft.set_gradient_sampling(&ctx, keep, 42).unwrap();
            ft.forward(&ctx, &a, &b).unwrap();
            let actual = ft.backward(&ctx, &dy).unwrap().0.download(&ctx).unwrap();
            let factors = ft.sampling.as_ref().unwrap().2.download(&ctx).unwrap();
            assert!(factors.contains(&0.) && factors.iter().any(|&x| x > 1.));
            // Check the view, tile and sampling-factor offsets independently.
            let mut expected = vec![[0_f64; 8]; s.piece_rows];
            let mut threat = [[0_f64; 2]; 2];
            let mut short = [0_f64; 2];
            for (i, &factor) in factors.iter().enumerate() {
                let delta = 0.5 * f64::from(g(i)) * f64::from(factor);
                for tile in 0..8 {
                    expected[a[active*i] as usize][tile] += delta * (1 + tile) as f64;
                    expected[b[active*i] as usize][tile] += delta * (9 + tile) as f64;
                }
                for tile in 0..2 {
                    threat[0][tile] += (1 + tile) as f64 * delta;
                    threat[1][tile] += (9 + tile) as f64 * delta;
                    if i < 63 { short[tile] += (10 + 2*tile) as f64 * delta; }
                }
            }
            for (i, values) in expected.iter().enumerate() {
                for (col, &x) in actual[i*s.width..(i+1)*s.width].iter().enumerate() {
                    let value = values[col % 512 / 64];
                    assert!((f64::from(x)-value).abs() <= 2e-5 * value,
                        "keep={keep} row={i} col={col} expected={value} got={x}");
                }
            }
            if active > 3 {
                let start = s.piece_rows*s.width + (2+active)*s.threat_width;
                for (col, &x) in actual[start..start+s.threat_width].iter().enumerate() {
                    let value = short[col % (s.threat_width / 2) / 64];
                    assert!((f64::from(x)-value).abs() <= 5e-5*value, "short threat col={col} expected={value} got={x}");
                }
            }
            for (row, values) in threat.into_iter().enumerate() {
                let start = s.piece_rows*s.width + row*s.threat_width;
                for (col, &x) in actual[start..start+s.threat_width].iter().enumerate() {
                    let value = values[col % (s.threat_width / 2) / 64];
                    assert!((f64::from(x)-value).abs() <= 5e-5*value, "threat {row} expected={value} got={x}");
                }
            }
            ft.discard_pending();
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn sampled_gather_fp32_prescaled_threat_pairs() {
        // Exercise both sides of the retained-row layout switch.
        for batch in [16384, 32768] {
            check_prescaled_pairs(batch, false);
            check_prescaled_pairs(batch, true);
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn fp32_piece_gather_handles_full_warps_and_tails() {
        let ctx = Context::new(0).unwrap();
        let s = PackedFtShape { batch: 32768, active: 1, width: 512, threat_width: 128,
            piece_rows: 1025, ek_rows: 0, shared_piece_rows: 0, threat_factorizer: false, threat_square_factorize: false, fake_quant: true };
        let mut r = PackedFtRunner::new(&ctx, s, &vec![0.; s.weight_elements().unwrap()], &[0.5; 512]).unwrap();
        r.set_i8_clamp(true);
        r.set_half_gradients(false);
        let mut a = Vec::new();
        for (row, n) in (1..=97).enumerate() {
            a.resize(a.len() + n, row as i32);
        }
        a.resize(s.batch, 1024);
        let b: Vec<_> = a.iter().rev().map(|&x| (x + 1) % 1025).collect();
        // Dyadic derivatives keep sums exact despite inverse-index insertion order.
        let dy: Vec<_> = (0..s.batch * s.width).map(|i| (1 + (i * 7) % 101) as f32 / 1048576.).collect();
        let mut expected = vec![0.; s.piece_rows * s.width];
        for (i, d) in dy.chunks_exact(s.width).enumerate() {
            for col in 0..s.width {
                let x = col % (s.width / 2);
                expected[a[i] as usize * s.width + col] += 0.5 * d[x];
                expected[b[i] as usize * s.width + col] += 0.5 * d[x + s.width / 2];
            }
        }
        let dy = F32Buffer::from_host(&ctx, &dy).unwrap();
        r.forward(&ctx, &a, &b).unwrap();
        let grad = r.backward(&ctx, &dy).unwrap().0.download(&ctx).unwrap();
        for (i, &x) in expected.iter().enumerate() {
            assert_eq!(grad[i], x, "piece gradient {i}");
        }
    }

    fn check_prescaled_pairs(batch: usize, from_l1: bool) {
        // Distinct upstream derivatives for each tile and perspective.
        // Include both a long row and a sparse row in the Threat section.
        let ctx = Context::new(0).unwrap();
        // Exercise the second iteration of the direct inverse scan.
        let active = if from_l1 && batch >= 32768 { 129 } else { 2 };
        let s = PackedFtShape { batch, active, width: 1024, threat_width: 256,
            piece_rows: 1025, ek_rows: 0, shared_piece_rows: 0, threat_factorizer: false, threat_square_factorize: false, fake_quant: true };
        let mut r = PackedFtRunner::new(&ctx, s, &vec![0.; s.weight_elements().unwrap()], &[0.5; 1024]).unwrap();
        let bytes = vec![0; batch*3];
        assert_eq!(r.sparse24_count(0, &bytes, &bytes).unwrap(), batch);
        assert!(r.sparse24_count(0, &[], &[]).is_err());
        assert!(r.sparse24_count(0, &bytes, &bytes[1..]).is_err());
        assert!(r.sparse24_count(0, &bytes[1..], &bytes[1..]).is_err());
        let oversized = vec![0; batch*(active+1)*3];
        assert!(r.sparse24_count(0, &oversized, &oversized).is_err());
        r.set_i8_clamp(true);
        r.set_half_gradients(false);
        r.sample_from_l1 = from_l1;
        r.set_gradient_sampling(&ctx, 0.5, 42).unwrap();
        // Place the piece in a partial final block after a full row-order group.
        let last = (s.piece_rows - 1) as i32;
        let mut a = vec![-1; batch*active];
        let mut b = vec![-1; batch*active];
        for i in 0..batch {
            let start = i*active;
            a[start] = last;
            b[start] = last;
            for j in 1..active-1 { a[start+j] = last + 1 + j as i32; }
            a[start+active-1] = last + 1;
            if i < 257 { b[start+1] = last + 216720; }
        }
        let row: Vec<f32> = (0..s.width).map(|i| (1 + i / 64 + i % 4) as f32 / 65536.).collect();
        let dy = F32Buffer::from_host(&ctx, &row.repeat(s.batch)).unwrap();
        r.forward(&ctx, &a, &b).unwrap();
        // Skipped rows must not contribute even if their buffers are stale.
        r.first_gradient.fill(&ctx, f32::NAN).unwrap();
        r.second_gradient.fill(&ctx, f32::NAN).unwrap();
        let grad = r.backward(&ctx, &dy).unwrap().0.download(&ctx).unwrap();
        let factors = r.sampling.as_ref().unwrap().2.download(&ctx).unwrap();
        let half = s.width / 2;
        let total: f64 = factors.iter().map(|&x| f64::from(x)).sum();
        for col in 0..s.width {
            let x = col % half;
            let expected = 0.5 * total * f64::from(row[x] + row[x + half]);
            assert!((f64::from(grad[last as usize * s.width + col]) - expected).abs() <= expected * 2e-5, "piece col={col}");
        }
        for (index, count, view) in [(1, s.batch, 0), (216720, 257, half)] {
            let sum: f64 = factors[..count].iter().map(|&x| f64::from(x)).sum();
            assert!(sum > 0.);
            let start = s.piece_rows * s.width + (index - 1) * s.threat_width;
            for col in 0..s.threat_width {
                let expected = 0.5 * sum * f64::from(row[view + col % (s.threat_width / 2)]);
                let actual = f64::from(grad[start + col]);
                assert!((actual - expected).abs() <= expected * 2e-5, "row={index} col={col}: {actual} != {expected}");
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn sampled_gather_matches_materialized_gradients() {
        let ctx = Context::new(0).unwrap();
        // Cover multiple 64-column tiles and a partial final bias group.
        for (width, batch, bytes) in [
            (128, 1024, false), (1024, 1024, false), (384, 1025, false),
            (1024, 8192, false), (1536, 1025, true), (1024, 1024, true),
        ] {
            for ek_rows in [0, 3] {
                let s = PackedFtShape { batch, active: 5, width, threat_width: 8,
                    piece_rows: 5, ek_rows, shared_piece_rows: 1, threat_factorizer: true, threat_square_factorize: false, fake_quant: bytes };
                let w = vec![0.03125; s.weight_elements().unwrap()];
                let a: Vec<_> = (0..batch as i32).flat_map(|i|
                    [0, 1, 5+i%109, 5, if ek_rows == 0 { -1 } else { 216725+i%3 }]).collect();
                let b: Vec<_> = (0..batch as i32).flat_map(|i|
                    [1, 2, 5+i%37, 216724, if ek_rows == 0 { 2 } else { 216727 }]).collect();
                let dy: Vec<_> = (0..s.width*s.batch).map(|i| ((i%17) as f32-8.)*0.00001).collect();
                for half in [false, true] {
                    let mut upstream = dy.clone();
                    // Exercise a retained row that clips before the draw.
                    let clipped = bytes && half && batch.is_power_of_two();
                    if clipped { upstream[0] = 0.03125; }
                    let dy = F32Buffer::from_host(&ctx, &upstream).unwrap();
                    let keeps: &[f32] = if bytes { &[0.25, 0.5, 0.75, 1.0] } else { &[0.5, 1.0] };
                    for &keep in keeps {
                        let run = |separate| {
                            let mut r = PackedFtRunner::new(&ctx, s, &w, &vec![0.125; s.width]).unwrap();
                            r.set_half_gradients(half);
                            r.set_i8_clamp(bytes);
                            r.byte_pre_enabled = bytes;
                            r.set_gradient_sampling(&ctx, keep, 42).unwrap();
                            set_native_test_env("BULLETOU_PACKED_PIECE_SCATTER", separate);
                            assert_eq!(std::env::var_os("BULLETOU_PACKED_PIECE_SCATTER").is_some(), separate);
                            r.forward(&ctx, &a, &b).unwrap();
                            assert_eq!(r.byte_pre, bytes);
                            let _ = ctx.take_ft_half_grad_counts().unwrap();
                            let (grad, bias) = r.backward(&ctx, &dy).unwrap();
                            let counts = ctx.take_ft_half_grad_counts().unwrap();
                            if clipped { assert!(counts[0] > 0); }
                            let result = (grad.download(&ctx).unwrap(), bias.download(&ctx).unwrap());
                            if !separate {
                                // Recompute from the same physical gradients without the activity mask.
                                check(unsafe { bulletou_sfnn2_packed_shared_gradient(ctx.as_ptr(), grad.as_ptr(),
                                    s.width, s.threat_width, s.piece_rows, s.ek_rows, s.shared_piece_rows,
                                    1, std::ptr::null_mut()) }).unwrap();
                                let full = grad.download(&ctx).unwrap();
                                let start = (s.piece_rows + s.ek_rows) * width + 216720 * s.threat_width;
                                assert!(result.0[start..].iter().zip(&full[start..]).all(|(x,y)| x.to_bits() == y.to_bits()));
                            }
                            let factors = r.sampling.as_ref().map(|v| v.2.download(&ctx).unwrap());
                            (result, factors, counts)
                        };
                        let ((g0,b0), factors, counts) = run(true);
                        let ((g1,b1), actual, actual_counts) = run(false);
                        assert_eq!(counts, actual_counts);
                        assert_eq!(factors, actual);
                        if let Some(f) = actual { assert!(f.contains(&0.0) && f.iter().any(|&x| x > 1.)); }
                        for (i,(x,y)) in g0.iter().chain(&b0).zip(g1.iter().chain(&b1)).enumerate() {
                            assert!((x-y).abs() < 2e-7 + x.abs()*2e-5,
                                "width={width} ek={ek_rows} half={half} keep={keep} index={i}: {x} != {y}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn sampled_packed_backward_weights_and_bias() {
        let ctx = Context::new(0).unwrap();
        let s = PackedFtShape { batch: 512, active: 3, width: 4, threat_width: 2,
            piece_rows: 1, ek_rows: 1, shared_piece_rows: 1, threat_factorizer: true, threat_square_factorize: false, fake_quant: false };
        let threat = 4; let ek = threat + 216720 * 2; let shared_piece = ek + 4; let shared_threat = shared_piece + 4;
        let mut weights = vec![0.0; s.weight_elements().unwrap()];
        weights[..4].fill(0.125); weights[threat..threat+2].fill(0.125);
        weights[shared_piece..shared_piece+4].fill(0.125); weights[shared_threat..shared_threat+2].fill(0.125);
        let first: Vec<i32> = (0..s.batch).flat_map(|_| [0,1,216721]).collect();
        let second: Vec<i32> = (0..s.batch).flat_map(|_| [0,-1,-1]).collect();
        let upstream = F32Buffer::from_host(&ctx, &vec![0.0001; s.batch * 4]).unwrap();
        for half in [false, true] {
            for qat in [false, true] {
                let mut runner = PackedFtRunner::new(&ctx, PackedFtShape { fake_quant: qat, ..s }, &weights, &[0.125; 4]).unwrap();
                runner.set_half_gradients(half);
                runner.set_gradient_sampling(&ctx, 0.5, 42).unwrap();
                runner.forward(&ctx, &first, &second).unwrap();
                runner.backward(&ctx, &upstream).unwrap();
                let factors = runner.sampling.as_ref().unwrap().2.download(&ctx).unwrap();
                let total: f32 = factors.iter().sum();
                let grads = runner.gradients.download(&ctx).unwrap();
                let bias = runner.bias_gradient.download(&ctx).unwrap();
                for col in 0..4 {
                    let per = if col % 2 == 0 { 0.0001 } else { 0.000075 };
                    assert!((bias[col] - per * s.batch as f32).abs() < 0.00001);
                    assert!((grads[col] - per * total).abs() < 0.00005);
                    assert!((grads[shared_piece + col] - grads[col]).abs() < 0.000001);
                    let ek_per = if col % 2 == 0 { 0.0000625 } else { 0.0000375 };
                    assert!((grads[ek + col] - ek_per * total).abs() < 0.00005);
                }
                for col in 0..2 {
                    assert!((grads[threat + col] - total * 0.0000625).abs() < 0.00005);
                    assert!((grads[shared_threat + col] - grads[threat + col]).abs() < 0.000001);
                }
                let groups = PackedFtOptimizerGroups { piece_lr_mult: 1.0, threat_lr_mult: 1.0,
                    physical_decay: 0.0, shared_decay: 0.0 };
                runner.step(&ctx, RAdamUpdateParams { learning_rate: 0.001, ..Default::default() }, groups, false).unwrap();
                let snapshot = runner.snapshot(&ctx).unwrap();
                let mut resumed = PackedFtRunner::from_snapshot(&ctx, &snapshot).unwrap();
                resumed.set_half_gradients(half);
                resumed.set_gradient_sampling(&ctx, 0.5, 42).unwrap();
                for current in [&mut runner, &mut resumed] {
                    current.forward(&ctx, &first, &second).unwrap();
                    current.backward(&ctx, &upstream).unwrap();
                }
                let continuous_draw = runner.sampling.as_ref().unwrap().2.download(&ctx).unwrap();
                let resumed_draw = resumed.sampling.as_ref().unwrap().2.download(&ctx).unwrap();
                assert_eq!(continuous_draw, resumed_draw);
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn sampled_ft_probabilities_follow_gradient_norm() {
        let ctx = Context::new(0).unwrap();
        let batch = 512usize;
        let width = 4usize;
        let mut values = vec![0.0001; batch * width];
        values[batch * width / 2..].fill(0.0002);
        let a = F32Buffer::from_host(&ctx, &values).unwrap();
        let b = F32Buffer::from_host(&ctx, &values).unwrap();
        let bias = F32Buffer::from_host(&ctx, &[0.0; 4]).unwrap();
        let factors = F32Buffer::new(&ctx, batch).unwrap();
        let state = I32Buffer::new(&ctx, 520).unwrap();
        let ia = I32Buffer::from_host(&ctx, &vec![0; batch]).unwrap();
        let ib = I32Buffer::from_host(&ctx, &vec![0; batch]).unwrap();
        check(unsafe { bulletou_sfnn2_sample_ft_gradients(ctx.as_ptr(), a.as_ptr(), b.as_ptr(),
            bias.as_ptr(), factors.as_ptr(), state.as_ptr(), ia.as_ptr(), ib.as_ptr(),
            batch, width, 1, 0.5, 42, 1, 0, std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), 0, 0, 0, std::ptr::null_mut(), 0, std::ptr::null_mut(), 0, 0, 0, 0) }).unwrap();
        let factors = factors.download(&ctx).unwrap();
        let low: Vec<_> = factors[..batch/2].iter().copied().filter(|&v| v != 0.0).collect();
        let high: Vec<_> = factors[batch/2..].iter().copied().filter(|&v| v != 0.0).collect();
        assert!(high.len() > low.len());
        assert!(low.iter().all(|&v| (v - 3.0).abs() < 0.001));
        assert!(high.iter().all(|&v| (v - 1.5).abs() < 0.001));
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn square_factors_sum_clip_reduce_and_roundtrip() {
        let ctx = Context::new(0).unwrap();
        let s = PackedFtShape { batch: 1, active: 2, width: 8, threat_width: 8,
            piece_rows: 1, ek_rows: 0, shared_piece_rows: 1, threat_factorizer: true,
            threat_square_factorize: true, fake_quant: false };
        let partners = test_square_map();
        let mut weights = vec![0.0; s.weight_elements().unwrap()];
        let pair = 8 + 216720*8 + 8;
        let offsets = partners[0].map(|id| pair + (324+id as usize)*8);
        for i in [8, pair, offsets[0], offsets[1], offsets[2]] {
            weights[i..i+8].fill(0.0625);
        }
        weights[9] = 0.5;
        let mut r = PackedFtRunner::new(&ctx, s, &weights, &[0.0; 8]).unwrap();
        assert!(r.configure_threat_factors(&ctx, None, 1.0, 0.15).is_err());
        r.configure_threat_factors(&ctx, Some(&partners), 1.0, 0.15).unwrap();
        assert_eq!(r.range_stats(&ctx).unwrap().max_abs, 0.75);
        r.optimizer_kind = Some(PackedFtOptimizerKind::Ranger);
        r.weight_optimizer.slow_params.upload(&ctx, &weights).unwrap();
        r.clip_weights(&ctx).unwrap();
        assert_eq!(r.range_stats(&ctx).unwrap().max_abs, 127.0/256.0);
        assert_eq!(r.weight_optimizer.slow_params.download(&ctx).unwrap()[9], 127.0/256.0 - 0.25);
        r.optimizer_kind = None;
        let out = r.forward(&ctx, &[0, 1], &[0, -1]).unwrap().download(&ctx).unwrap();
        assert_eq!(out[0], 0.3125 * 0.3125);
        let up = F32Buffer::from_host(&ctx, &[1.0; 8]).unwrap();
        let g = r.backward(&ctx, &up).unwrap().0.download(&ctx).unwrap();
        assert_eq!(g[8], 0.3125);
        for i in offsets { assert_eq!(&g[i..i+8], &g[8..16]); }
        assert_eq!(g[pair], g[8]);
        r.step(&ctx, RAdamUpdateParams { learning_rate: 0.01, ..Default::default() },
            PackedFtOptimizerGroups { piece_lr_mult: 0.25, threat_lr_mult: 0.5, physical_decay: 0.0, shared_decay: 0.0 }, false).unwrap();
        let saved = r.snapshot(&ctx).unwrap();
        let delta = |i: usize| weights[i] - saved.weights[i];
        assert!(delta(pair) > 0.0);
        assert!((delta(8)/delta(pair)-0.5).abs() < 1e-5);
        for i in offsets { assert!((delta(i)/delta(pair)-0.075).abs() < 1e-5); }
        let mut bytes = vec![];
        crate::sfnn2_threat_checkpoint::write_validated_to(&mut bytes, &saved).unwrap();
        let loaded = crate::sfnn2_threat_checkpoint::read_from(&bytes[..], bytes.len() as u64).unwrap();
        assert_eq!(loaded, saved);
        let mut restored = PackedFtRunner::from_snapshot(&ctx, &loaded).unwrap();
        restored.configure_threat_factors(&ctx, Some(&partners), 1.0, 0.15).unwrap();
        let eval = |r: &mut PackedFtRunner| r.forward_integer(&ctx, &[0,1], &[0,-1]).unwrap().download(&ctx).unwrap();
        assert_eq!(eval(&mut r), eval(&mut restored));
    }

    #[test]
    #[ignore = "requires CUDA; run after the active training process has stopped"]
    fn packed_ft_runner_chains_forward_and_backward() {
        let ctx = Context::new(0).unwrap();
        let s = PackedFtShape { batch: 1, active: 2, width: 4, threat_width: 2,
            piece_rows: 1, ek_rows: 0, shared_piece_rows: 1, threat_factorizer: true, threat_square_factorize: false, fake_quant: false };
        let threat = 4; let shared_piece = threat + 216720 * 2; let shared_threat = shared_piece + 4;
        let mut weights = vec![0.0; s.weight_elements().unwrap()];
        weights[..4].fill(0.125); weights[threat..threat+2].fill(0.125);
        weights[shared_piece..shared_piece+4].fill(0.125); weights[shared_threat..shared_threat+2].fill(0.125);
        let mut runner = PackedFtRunner::new(&ctx, s, &weights, &[0.125; 4]).unwrap();
        let upstream = F32Buffer::from_host(&ctx, &[1.0; 4]).unwrap();
        assert!(runner.backward(&ctx, &upstream).is_err());
        let output = runner.forward(&ctx, &[0,1], &[0,-1]).unwrap().download(&ctx).unwrap();
        assert_eq!(output, vec![0.390625,0.140625,0.140625,0.140625]);
        assert!(runner.forward(&ctx, &[], &[]).is_err());
        assert!(runner.forward(&ctx, &[-1,0], &[0,-1]).is_err());
        let (grad, bias) = runner.backward(&ctx, &upstream).unwrap();
        let values = grad.download(&ctx).unwrap();
        assert_eq!(bias.download(&ctx).unwrap(), vec![1.0,0.75,1.0,0.75]);
        assert_eq!(&values[..4], &[1.0,0.75,1.0,0.75]);
        assert_eq!(&values[shared_piece..shared_piece+4], &[1.0,0.75,1.0,0.75]);
        assert_eq!(&values[threat..threat+2], &[0.625,0.625]);
        assert_eq!(&values[shared_threat..shared_threat+2], &[0.625,0.625]);
        assert!(runner.backward(&ctx, &upstream).is_err());
        assert!(runner.forward(&ctx, &[0,1], &[0,-1]).is_err());
        let groups = PackedFtOptimizerGroups { piece_lr_mult: 0.0, threat_lr_mult: 1.0,
            physical_decay: 0.0, shared_decay: 0.0 };
        let params = RAdamUpdateParams { learning_rate: 0.01, ..Default::default() };
        runner.step(&ctx, params, groups, false).unwrap();
        let after = runner.weights.download(&ctx).unwrap();
        assert_eq!(&after[..4], &weights[..4]);
        assert!(after[threat] < weights[threat]);
        assert!(after[shared_piece] < weights[shared_piece]);
        assert!(after[shared_threat] < weights[shared_threat]);
        assert!(runner.step(&ctx, params, groups, false).is_err());
        let saved = runner.snapshot(&ctx).unwrap();
        assert_eq!(saved.optimizer_step, 1);
        let mut restored = PackedFtRunner::from_snapshot(&ctx, &saved).unwrap();
        assert_eq!(restored.snapshot(&ctx).unwrap(), saved);
        for current in [&mut runner, &mut restored] {
            current.forward(&ctx, &[0,1], &[0,-1]).unwrap();
            current.backward(&ctx, &upstream).unwrap();
            current.step(&ctx, RAdamUpdateParams { step: 2, ..params }, groups, false).unwrap();
        }
        assert_eq!(runner.snapshot(&ctx).unwrap(), restored.snapshot(&ctx).unwrap());
        runner.forward(&ctx, &[0,1], &[0,-1]).unwrap();
        runner.backward(&ctx, &upstream).unwrap();
        let third = RAdamUpdateParams { step: 3, ..params };
        assert!(runner.step(&ctx, third, groups, true).is_err());
        runner.step(&ctx, third, groups, false).unwrap();
        let mut bad = saved.clone();
        bad.weight_optimizer.momentum.pop();
        assert!(PackedFtRunner::from_snapshot(&ctx, &bad).is_err());
        let mut bad_kind = saved.clone();
        bad_kind.optimizer_kind = None;
        assert!(PackedFtRunner::from_snapshot(&ctx, &bad_kind).is_err());
    }

    #[test]
    #[ignore = "requires CUDA; run after the active training process has stopped"]
    fn packed_ft_half_moments_switch_and_resume() {
        let ctx = Context::new(0).unwrap();
        let s = PackedFtShape { batch: 1, active: 2, width: 4, threat_width: 2,
            piece_rows: 1, ek_rows: 0, shared_piece_rows: 1, threat_factorizer: true, threat_square_factorize: false, fake_quant: false };
        let mut weights = vec![0.0; s.weight_elements().unwrap()];
        weights[..4].fill(0.125);
        weights[4..6].fill(0.125);
        let upstream = F32Buffer::from_host(&ctx, &[0.0001; 4]).unwrap();
        let groups = PackedFtOptimizerGroups { piece_lr_mult: 0.25, threat_lr_mult: 0.5,
            physical_decay: 0.02, shared_decay: 0.01 };
        let params = RAdamUpdateParams { learning_rate: 0.001, ..Default::default() };
        for adamw in [false, true] {
            let mut a = PackedFtRunner::new(&ctx, s, &weights, &[0.125; 4]).unwrap();
            a.forward(&ctx, &[0, 1], &[0, -1]).unwrap();
            assert!(a.set_half_moments(&ctx, true).is_err());
            a.backward(&ctx, &upstream).unwrap();
            assert!(a.set_half_moments(&ctx, true).is_err());
            a.step(&ctx, params, groups, adamw).unwrap();
            let before_conversion = a.snapshot(&ctx).unwrap();
            assert!(before_conversion.weight_optimizer.momentum.iter().any(|&v| v != 0.0));
            a.set_half_moments(&ctx, true).unwrap();
            a.forward(&ctx, &[0, 1], &[0, -1]).unwrap();
            a.backward(&ctx, &upstream).unwrap();
            a.step(&ctx, RAdamUpdateParams { step: 2, ..params }, groups, adamw).unwrap();
            let saved = a.snapshot(&ctx).unwrap();
            assert_eq!(saved.optimizer_step, 2);
            let mut b = PackedFtRunner::from_snapshot(&ctx, &saved).unwrap();
            b.set_half_moments(&ctx, true).unwrap();
            for current in [&mut a, &mut b] {
                current.forward(&ctx, &[0, 1], &[0, -1]).unwrap();
                current.backward(&ctx, &upstream).unwrap();
                current.step(&ctx, RAdamUpdateParams { step: 3, ..params }, groups, adamw).unwrap();
            }
            assert_eq!(a.snapshot(&ctx).unwrap(), b.snapshot(&ctx).unwrap());
            a.set_half_moments(&ctx, false).unwrap();
            assert_eq!(a.snapshot(&ctx).unwrap(), b.snapshot(&ctx).unwrap());
            assert_eq!(a.take_half_moment_counts(&ctx).unwrap(), [0, 0]);
        }
        let mut clipped = PackedFtRunner::new(&ctx, s, &weights, &[0.125; 4]).unwrap();
        clipped.set_half_moments(&ctx, true).unwrap();
        clipped.forward(&ctx, &[0, 1], &[0, -1]).unwrap();
        let large_upstream = F32Buffer::from_host(&ctx, &[1.0; 4]).unwrap();
        clipped.backward(&ctx, &large_upstream).unwrap();
        clipped.step(&ctx, params, groups, true).unwrap();
        assert!(clipped.take_half_moment_counts(&ctx).unwrap()[0] > 0);
        assert_eq!(clipped.take_half_moment_counts(&ctx).unwrap(), [0, 0]);
        let unaligned = PackedFtShape { width: 2, threat_width: 2, ..s };
        let mut c = PackedFtRunner::new(&ctx, unaligned,
            &vec![0.0; unaligned.weight_elements().unwrap()], &[0.0; 2]).unwrap();
        assert!(c.set_half_moments(&ctx, true).is_err());
    }

    #[test]
    #[ignore = "requires CUDA; run after the active training process has stopped"]
    fn packed_full_checkpoint_restores_gpu_training_state() {
        use crate::{sfnn2_checkpoint::{Checkpoint, Shape}, sfnn2_packed_checkpoint::PackedCheckpoint,
            sfnn2_runner::Snapshot};
        let ctx = Context::new(0).unwrap();
        let s = PackedFtShape { batch: 1, active: 2, width: 4, threat_width: 2,
            piece_rows: 1, ek_rows: 0, shared_piece_rows: 1, threat_factorizer: true, threat_square_factorize: false, fake_quant: false };
        let mut weights = vec![0.0; s.weight_elements().unwrap()];
        weights[..4].fill(0.125); weights[4..6].fill(0.125);
        let mut original = PackedFtRunner::new(&ctx, s, &weights, &[0.125; 4]).unwrap();
        original.set_half_moments(&ctx, true).unwrap();
        let upstream = F32Buffer::from_host(&ctx, &[0.0001; 4]).unwrap();
        let groups = PackedFtOptimizerGroups { piece_lr_mult: 0.25, threat_lr_mult: 0.5,
            physical_decay: 0.02, shared_decay: 0.01 };
        let params = RAdamUpdateParams { learning_rate: 0.001, ..Default::default() };
        original.forward(&ctx, &[0, 1], &[0, -1]).unwrap();
        original.backward(&ctx, &upstream).unwrap();
        original.step(&ctx, params, groups, true).unwrap();
        let shape = Shape { batch: 1, active: 2, rows: 1, width: 4, stacks: 8 };
        let mut lengths = shape.lengths().unwrap().to_vec(); lengths.extend([16 * shape.width, 16]);
        let dense_weights = lengths.iter().map(|&n| vec![0.0; n]).collect();
        let dense_optimizer = lengths.iter().map(|&n| RangerParamStateReadback {
            momentum: vec![0.0; n], velocity: vec![0.0; n], slow_params: vec![0.0; n] }).collect();
        let dense = Checkpoint { shape, epoch: 2, superbatch: 3, optimizer_step: 1, teacher_cursor: vec![7, 8, 9],
            snapshot: Snapshot { weights: dense_weights, optimizer: dense_optimizer, ft_factorizer: None } };
        let saved = PackedCheckpoint { dense, ft: original.snapshot(&ctx).unwrap() };
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("bulletou-packed-gpu-{}-{nonce}.bin", std::process::id()));
        saved.save_new(&path).unwrap();
        let loaded = PackedCheckpoint::load(&path).unwrap();
        assert_eq!(loaded, saved);
        std::fs::remove_file(path).unwrap();
        let mut restored = PackedFtRunner::from_snapshot(&ctx, &loaded.ft).unwrap();
        restored.set_half_moments(&ctx, true).unwrap();
        for runner in [&mut original, &mut restored] {
            runner.forward(&ctx, &[0, 1], &[0, -1]).unwrap();
            runner.backward(&ctx, &upstream).unwrap();
            runner.step(&ctx, RAdamUpdateParams { step: 2, ..params }, groups, true).unwrap();
        }
        assert_eq!(original.snapshot(&ctx).unwrap(), restored.snapshot(&ctx).unwrap());
    }

    #[test]
    #[ignore = "requires CUDA; run after the active training process has stopped"]
    fn packed_ft_runner_clip_preserves_shared_rows() {
        let ctx = Context::new(0).unwrap();
        let s = PackedFtShape { batch: 1, active: 1, width: 4, threat_width: 2,
            piece_rows: 1, ek_rows: 1, shared_piece_rows: 1, threat_factorizer: true, threat_square_factorize: false, fake_quant: false };
        let threat = 4; let ek = threat + 216720*2; let shared_piece = ek + 4; let shared_threat = shared_piece + 4;
        let mut weights = vec![0.0; s.weight_elements().unwrap()];
        weights[0] = 1.0; weights[threat] = -1.0; weights[ek] = 1.0;
        weights[shared_piece] = 0.25; weights[shared_threat] = -0.25;
        let mut runner = PackedFtRunner::new(&ctx, s, &weights, &[0.0; 4]).unwrap();
        let before = runner.range_stats(&ctx).unwrap();
        assert_eq!(before.raw_exceeded, 3);
        assert_eq!(before.quantized_exceeded, 3);
        assert_eq!(before.max_abs, 1.25);
        assert_eq!(before.total, 2 * 4 + 216720 * 2);
        runner.clip_weights(&ctx).unwrap();
        let after = runner.range_stats(&ctx).unwrap();
        assert_eq!(after.raw_exceeded, 0);
        assert_eq!(after.quantized_exceeded, 0);
        assert_eq!(after.total, before.total);
        let clipped = runner.snapshot(&ctx).unwrap().weights;
        let limit = 127.0/256.0;
        assert_eq!(clipped[0] + clipped[shared_piece], limit);
        assert_eq!(clipped[threat] + clipped[shared_threat], -limit);
        assert_eq!(clipped[ek], limit);
        assert_eq!(clipped[shared_piece], 0.25);
        assert_eq!(clipped[shared_threat], -0.25);
    }
}
