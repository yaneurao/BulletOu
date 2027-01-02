//! SFNNv20 validation metrics.
use rayon::prelude::*;

#[derive(Clone, Copy)]
pub enum ReferenceLoss {
    Legacy,
    Bce { target: bulletou_lib::value::WinRateModelTargetParams, output_inv_scale: f32 },
    Wrm {
        target: bulletou_lib::value::WinRateModelTargetParams,
        output_inv_scale: f32,
        offset: f32,
        power: f32,
    },
    Stockfish2026,
}

pub fn stockfish_teacher_target() -> bulletou_lib::value::WinRateModelTargetParams {
    let p = bulletou_lib::stockfish_2026_loss::Params::default();
    bulletou_lib::value::WinRateModelTargetParams {
        offset: p.out_offset as f32, scaling: p.out_scaling as f32, epsilon: 0.0,
        mate_remap: Some(bulletou_lib::value::StockfishMateRemap {
            base: p.tb_remap_base as f32, scale: p.tb_remap_scale as f32, decay: p.tb_remap_decay as f32,
        }),
    }
}


#[derive(Debug, Clone, Copy)]
pub struct ReferenceValidation {
    pub positions: usize,
    pub decisive: usize,
    pub accuracy: Option<f64>,
    pub quantized_accuracy: Option<f64>,
    pub loss: f64,
    pub quantized_loss: f64,
    pub diagnostics: Option<LossDiagnostics>,
}

#[derive(Debug, Clone, Copy)]
pub struct LossDiagnostics {
    pub target_entropy: f64,
    pub float_mean_abs_logit: f64,
    pub quantized_mean_abs_logit: f64,
    pub quantized_probability_mae: f64,
    pub non_neutral: usize,
    pub sign_disagreement: usize,
    pub sign_disagreement_loss: Option<f64>,
    pub sign_agreement_loss: Option<f64>,
}


pub fn reference_metrics(
    float: &[f32],
    quantized: &[f32],
    scores: &[i16],
    outcomes: &[i8],
    loss_config: ReferenceLoss,
    collect_diagnostics: bool,
) -> Result<ReferenceValidation, String> {
    let n = scores.len();
    if n == 0 || float.len() != n || quantized.len() != n || outcomes.len() != n {
        return Err("invalid SFNNv20 validation output lengths".into());
    }
    let mut loss = 0.0f64;
    let mut qloss = 0.0f64;
    let mut decisive = 0usize;
    let mut correct = 0usize;
    let mut qcorrect = 0usize;
    let mut entropy = 0.0f64;
    let mut float_abs = 0.0f64;
    let mut quantized_abs = 0.0f64;
    let mut probability_error = 0.0f64;
    let mut disagree_count = 0usize;
    let mut agree_count = 0usize;
    let mut disagree_loss = 0.0f64;
    let mut agree_loss = 0.0f64;
    let collect_diagnostics = collect_diagnostics && !matches!(loss_config, ReferenceLoss::Stockfish2026 | ReferenceLoss::Wrm { .. });
    // Expensive transcendental functions are independent. Retain the original
    // serial summation order for bit-identical reported losses.
    let samples = if matches!(loss_config, ReferenceLoss::Stockfish2026) && n >= 4096 {
        let p = bulletou_lib::stockfish_2026_loss::Params::default();
        let same = std::ptr::eq(float, quantized);
        Some((0..n).into_par_iter().map(|i| {
            let sample = |x: f32| p.sample(f64::from(x) * 600.0, f64::from(scores[i])).0;
            let a = sample(float[i]);
            (a, if same { a } else { sample(quantized[i]) })
        }).collect::<Vec<_>>())
    } else { None };
    for i in 0..n {
        if !float[i].is_finite() || !quantized[i].is_finite() {
            return Err(format!("non-finite validation output at position {i}"));
        }
        let (target, scale) = match loss_config {
            ReferenceLoss::Legacy => (1.0 / (1.0 + (-(f32::from(scores[i]) / 400.0)).exp()), 1.0),
            ReferenceLoss::Bce { target, output_inv_scale } | ReferenceLoss::Wrm { target, output_inv_scale, .. } => (target.probability(f32::from(scores[i])), output_inv_scale),
            ReferenceLoss::Stockfish2026 => (stockfish_teacher_target().probability(f32::from(scores[i])), 1.0),
        };
        let (sample_loss, q_sample_loss) = if let Some(values) = &samples {
            values[i]
        } else if let ReferenceLoss::Wrm { offset, power, .. } = loss_config {
            let sample = |x: f32| {
                let p = bulletou_lib::stockfish_2026_loss::Params::probability(
                    f64::from(x * scale), f64::from(offset), 1.0);
                let error = (p - f64::from(target)).abs();
                if power == 2.0 { error * error } else { error.powf(f64::from(power)) }
            };
            (sample(float[i]), sample(quantized[i]))
        } else if matches!(loss_config, ReferenceLoss::Stockfish2026) {
            let p = bulletou_lib::stockfish_2026_loss::Params::default();
            (p.sample(f64::from(float[i]) * 600.0, f64::from(scores[i])).0,
             p.sample(f64::from(quantized[i]) * 600.0, f64::from(scores[i])).0)
        } else {
            (f64::from(bulletou_lib::validate::bce_with_logits(float[i] * scale, target)),
             f64::from(bulletou_lib::validate::bce_with_logits(quantized[i] * scale, target)))
        };
        loss += sample_loss;
        qloss += q_sample_loss;
        if collect_diagnostics {
            let t = f64::from(target);
            if t > 0.0 { entropy -= t * t.ln(); }
            if t < 1.0 { entropy -= (1.0 - t) * (1.0 - t).ln(); }
            let f = f64::from(float[i] * scale);
            let q = f64::from(quantized[i] * scale);
            float_abs += f.abs(); quantized_abs += q.abs();
            let probability = if q >= 0.0 { 1.0 / (1.0 + (-q).exp()) } else { let e = q.exp(); e / (1.0 + e) };
            probability_error += (probability - t).abs();
            if t != 0.5 {
                if (t > 0.5) == (q >= 0.0) { agree_count += 1; agree_loss += q_sample_loss; }
                else { disagree_count += 1; disagree_loss += q_sample_loss; }
            }
        }
        if outcomes[i] != 0 {
            decisive += 1;
            let truth = outcomes[i] > 0;
            correct += usize::from((float[i] >= 0.0) == truth);
            // SFNN2 default engine score truncates network output * 600 toward zero.
            let engine_score = (f64::from(quantized[i]) * 600.0).trunc();
            qcorrect += usize::from((engine_score >= 0.0) == truth);
        }
    }
    Ok(ReferenceValidation {
        positions: n,
        decisive,
        accuracy: (decisive > 0).then(|| correct as f64 / decisive as f64),
        quantized_accuracy: (decisive > 0).then(|| qcorrect as f64 / decisive as f64),
        loss: loss / n as f64,
        quantized_loss: qloss / n as f64,
        diagnostics: collect_diagnostics.then_some(LossDiagnostics {
            target_entropy: entropy / n as f64, float_mean_abs_logit: float_abs / n as f64,
            quantized_mean_abs_logit: quantized_abs / n as f64, quantized_probability_mae: probability_error / n as f64,
            non_neutral: agree_count + disagree_count, sign_disagreement: disagree_count,
            sign_disagreement_loss: (disagree_count > 0).then(|| disagree_loss / disagree_count as f64),
            sign_agreement_loss: (agree_count > 0).then(|| agree_loss / agree_count as f64),
        }),
    })
}


use bulletou_lib::game::inputs::{ShogiHalfKaHm1, ShogiHalfKaHm2, ShogiHalfKaHm2Cyf, ShogiHalfKaHm2CyfOptions, ShogiHalfKa2, ShogiKa2, SparseInputType};
use bulletou_lib::game::outputs::ShogiSfnnProgressQ16Params;
use bulletou_layerstack::LayerStackMode;
use bulletou_sfnn_arch::CudaCppSfnnFeatureKind;

pub fn fill_sparse_validation_features<I>(
    input: I,
    label: &'static str,
    pos: &bulletou_lib::shogi::PackedSfenValue,
    stm: &mut [i32],
    nstm: &mut [i32],
) -> Result<(usize, usize), String>
where
    I: SparseInputType<RequiredDataType = bulletou_lib::shogi::PackedSfenValue>,
{
    let mut stm_count = 0usize;
    let mut nstm_count = 0usize;
    let mut error = None;
    input.map_features_split(pos, |stm_opt, nstm_opt| {
        if error.is_some() {
            return;
        }
        if let Some(feature) = stm_opt {
            if stm_count >= stm.len() {
                error = Some(format!("{} STM active feature count exceeded max_active {}", label, stm.len()));
                return;
            }
            stm[stm_count] = feature as i32;
            stm_count += 1;
        }
        if let Some(feature) = nstm_opt {
            if nstm_count >= nstm.len() {
                error = Some(format!("{} NSTM active feature count exceeded max_active {}", label, nstm.len()));
                return;
            }
            nstm[nstm_count] = feature as i32;
            nstm_count += 1;
        }
    });
    if let Some(error) = error {
        return Err(error);
    }
    Ok((stm_count, nstm_count))
}

pub fn build_sfnn_validation_fast_batch(
    feature_kind: CudaCppSfnnFeatureKind,
    layerstack: LayerStackMode,
    positions: &[bulletou_lib::shogi::PackedSfenValue],
    progress_params: Option<&ShogiSfnnProgressQ16Params>,
) -> Result<bulletou_lib::value::FastBatchHost, String> {
    use bulletou_lib::value::{FastBatchHost, FastBatchLayout};

    let batch_size = positions.len();
    if batch_size == 0 {
        return Err(format!("{} SFNN validation batch must not be empty", feature_kind.source_label()));
    }
    let max_active = feature_kind.max_active();
    let input_size = feature_kind.base_input_size();
    let sparse_len = batch_size
        .checked_mul(max_active)
        .ok_or_else(|| format!("{} SFNN validation sparse batch length overflow", feature_kind.source_label()))?;
    let mut stm = vec![-1_i32; sparse_len];
    let mut nstm = vec![-1_i32; sparse_len];
    let mut buckets = vec![0_i32; batch_size];
    for (sample, pos) in positions.iter().enumerate() {
        let sparse_offset = sample * max_active;
        let (stm_count, nstm_count) = match feature_kind {
            CudaCppSfnnFeatureKind::CyfFull { symdedup } => fill_sparse_validation_features(
                ShogiHalfKaHm2CyfOptions::full_threat(symdedup), feature_kind.source_label(), pos,
                &mut stm[sparse_offset..sparse_offset + max_active], &mut nstm[sparse_offset..sparse_offset + max_active])?,
            CudaCppSfnnFeatureKind::CyfVariant(a) => fill_sparse_validation_features(
                CudaCppSfnnFeatureKind::options(a), feature_kind.source_label(), pos,
                &mut stm[sparse_offset..sparse_offset + max_active], &mut nstm[sparse_offset..sparse_offset + max_active])?,
            CudaCppSfnnFeatureKind::Halfka2hmCyf | CudaCppSfnnFeatureKind::Halfka2hmCyfMixed => fill_sparse_validation_features(
                ShogiHalfKaHm2Cyf, feature_kind.source_label(), pos,
                &mut stm[sparse_offset..sparse_offset + max_active],
                &mut nstm[sparse_offset..sparse_offset + max_active],
            )?,
            CudaCppSfnnFeatureKind::Halfka1hm => fill_sparse_validation_features(
                ShogiHalfKaHm1,
                feature_kind.source_label(),
                pos,
                &mut stm[sparse_offset..sparse_offset + max_active],
                &mut nstm[sparse_offset..sparse_offset + max_active],
            )?,
            CudaCppSfnnFeatureKind::Halfka2hm => fill_sparse_validation_features(
                ShogiHalfKaHm2,
                feature_kind.source_label(),
                pos,
                &mut stm[sparse_offset..sparse_offset + max_active],
                &mut nstm[sparse_offset..sparse_offset + max_active],
            )?,
            CudaCppSfnnFeatureKind::Halfka2 => fill_sparse_validation_features(
                ShogiHalfKa2,
                feature_kind.source_label(),
                pos,
                &mut stm[sparse_offset..sparse_offset + max_active],
                &mut nstm[sparse_offset..sparse_offset + max_active],
            )?,
            CudaCppSfnnFeatureKind::Ka2 => fill_sparse_validation_features(
                ShogiKa2,
                feature_kind.source_label(),
                pos,
                &mut stm[sparse_offset..sparse_offset + max_active],
                &mut nstm[sparse_offset..sparse_offset + max_active],
            )?,
        };
        for &idx in &stm[sparse_offset..sparse_offset + stm_count] {
            if idx < 0 || idx as usize >= input_size {
                return Err(format!(
                    "{} STM feature index {idx} exceeded input size {input_size}",
                    feature_kind.source_label()
                ));
            }
        }
        for &idx in &nstm[sparse_offset..sparse_offset + nstm_count] {
            if idx < 0 || idx as usize >= input_size {
                return Err(format!(
                    "{} NSTM feature index {idx} exceeded input size {input_size}",
                    feature_kind.source_label()
                ));
            }
        }
        let board = pos.decode();
        buckets[sample] =
            layerstack.bucket_kind().bucket_from_board_with_progress_params(&board, progress_params) as i32;
    }

    let batch = FastBatchHost {
        layout: FastBatchLayout { batch_size, max_active, output_size: 1, hand_count_dim: 0 },
        stm,
        nstm,
        buckets,
        targets: vec![0.0; batch_size],
        weights: vec![1.0; batch_size],
        hand_count: None,
        progress: None,
    };
    batch.validate()?;
    Ok(batch)
}


pub fn build_packed_validation_batch(
    feature: CudaCppSfnnFeatureKind, layerstack: LayerStackMode,
    positions: &[bulletou_lib::shogi::PackedSfenValue],
    progress: Option<&ShogiSfnnProgressQ16Params>, limit: usize,
) -> Result<bulletou_lib::value::FastBatchHost, String> {
    use bulletou_lib::value::{FastBatchHost, FastBatchLayout};
    let options = match feature {
        CudaCppSfnnFeatureKind::Halfka2hmCyf | CudaCppSfnnFeatureKind::Halfka2hmCyfMixed =>
            ShogiHalfKaHm2CyfOptions::new(true, true, true),
        CudaCppSfnnFeatureKind::CyfFull { symdedup } => ShogiHalfKaHm2CyfOptions::full_threat(symdedup),
        CudaCppSfnnFeatureKind::CyfVariant(a) => CudaCppSfnnFeatureKind::options(a),
        _ => return build_sfnn_validation_fast_batch(feature, layerstack, positions, progress),
    };
    if positions.is_empty() || limit == 0 { return Err("invalid packed validation batch size".into()); }
    let max_active = limit.min(feature.max_active());
    let sparse_len = positions.len().checked_mul(max_active).ok_or("validation sparse batch length overflow")?;
    let mut stm = vec![-1; sparse_len];
    let mut nstm = vec![-1; sparse_len];
    let mut buckets = vec![0; positions.len()];
    let (largest, overflow, invalid) = positions.par_iter()
        .zip(stm.par_chunks_mut(max_active))
        .zip(nstm.par_chunks_mut(max_active))
        .zip(buckets.par_iter_mut())
        .map(|(((pos, first), second), bucket)| {
            let board = pos.decode();
            let (a, b) = options.fill(&board, first, second);
            if a > max_active || b > max_active { return (0, true, false); }
            let invalid = first[..a].iter().chain(&second[..b])
                .any(|&v| v < 0 || v as usize >= feature.base_input_size());
            *bucket = layerstack.bucket_kind().bucket_from_board_with_progress_params(&board, progress) as i32;
            (a.max(b), false, invalid)
        })
        .reduce(|| (0, false, false), |a, b| (a.0.max(b.0), a.1 || b.1, a.2 || b.2));
    if overflow { return build_sfnn_validation_fast_batch(feature, layerstack, positions, progress); }
    if invalid { return Err("packed validation feature index exceeded input size".into()); }
    let compact_active = largest.max(1);
    if compact_active < max_active {
        for i in 1..positions.len() {
            stm.copy_within(i * max_active..i * max_active + compact_active, i * compact_active);
            nstm.copy_within(i * max_active..i * max_active + compact_active, i * compact_active);
        }
        stm.truncate(positions.len() * compact_active);
        nstm.truncate(positions.len() * compact_active);
    }
    let batch = FastBatchHost { layout: FastBatchLayout { batch_size: positions.len(), max_active: compact_active, output_size: 1, hand_count_dim: 0 },
        stm, nstm, buckets, targets: vec![0.0; positions.len()], weights: vec![1.0; positions.len()], hand_count: None, progress: None };
    batch.validate()?;
    Ok(batch)
}


use bulletou_cuda_cpp::{Context, sfnn2_runner};

fn reference_validation_batch(runner: &sfnn2_runner::Runner, feature: CudaCppSfnnFeatureKind,
    layerstack: LayerStackMode, positions: &[bulletou_lib::shogi::PackedSfenValue],
    progress: Option<&ShogiSfnnProgressQ16Params>) -> Result<bulletou_lib::value::FastBatchHost, String> {
    if runner.has_packed_ft() { build_packed_validation_batch(feature, layerstack, positions, progress, 256) }
    else { build_sfnn_validation_fast_batch(feature, layerstack, positions, progress) }
}

pub fn validate_fake_sample(runner: &sfnn2_runner::Runner, ctx: &Context, batch_size: usize,
    max_active: usize, layerstack: LayerStackMode, feature: CudaCppSfnnFeatureKind,
    positions: &[bulletou_lib::shogi::PackedSfenValue], progress: Option<&ShogiSfnnProgressQ16Params>,
    loss_config: ReferenceLoss) -> Result<ReferenceValidation, String> {
    if positions.is_empty() || positions.len()>batch_size { return Err("invalid SFNNv20 fake validation sample size".into()); }
    let mut b=reference_validation_batch(runner,feature,layerstack,positions,progress)?;
    if b.layout.max_active > max_active { return Err("validation sparse layout exceeds training".into()); }
    let stride = b.layout.max_active;
    b.stm.resize(batch_size*stride,-1); b.nstm.resize(batch_size*stride,-1);
    b.buckets.resize(batch_size,0); b.targets.resize(batch_size,0.0); b.weights.resize(batch_size,0.0);
    let values=runner.forward_fake_quant(ctx,sfnn2_runner::Batch { stm:&b.stm,nstm:&b.nstm,
        buckets:&b.buckets,targets:&b.targets,entry_weights:&b.weights }).map_err(|e| e.to_string())?;
    let scores: Vec<i16>=positions.iter().map(|p| p.score()).collect();
    let outcomes: Vec<i8>=positions.iter().map(|p| p.game_result()).collect();
    reference_metrics(&values[..positions.len()],&values[..positions.len()],&scores,&outcomes,loss_config,false)
}

#[derive(Default)]
pub struct ValidationCache {
    batches: Vec<(sfnn2_runner::ValidationBatch, Vec<usize>)>,
    bytes: usize,
}

impl ValidationCache {
    pub fn evaluate(&mut self, runner: &sfnn2_runner::Runner, ctx: &Context, batch_size: usize,
        max_active: usize, layerstack: LayerStackMode, feature: CudaCppSfnnFeatureKind,
        positions: &[bulletou_lib::shogi::PackedSfenValue], progress: Option<&ShogiSfnnProgressQ16Params>,
        loss: ReferenceLoss, float: bool, integer: bool) -> Result<ReferenceValidation, String> {
        let mut f = Vec::new();
        let mut q = Vec::new();
        for (i, chunk) in positions.chunks(batch_size).enumerate() {
            let transient;
            let data = if let Some(cached) = self.batches.get(i) {
                cached
            } else {
                // The first 15 PackedSfen bits encode turn and both kings.
                // Nearby inputs reuse FT rows. Restore the original order
                // before scoring to preserve labels and loss summation order.
                let mut order: Vec<_> = (0..chunk.len()).collect();
                order.sort_unstable_by_key(|&j| {
                    let bytes = chunk[j].as_bytes();
                    u16::from_le_bytes([bytes[0], bytes[1]]) & 0x7fff
                });
                let sorted: Vec<_> = order.iter().map(|&j| chunk[j]).collect();
                let mut b = reference_validation_batch(runner, feature, layerstack, &sorted, progress)?;
                let stride = b.layout.max_active;
                if stride > max_active { return Err("validation sparse layout exceeds training".into()); }
                b.stm.resize(batch_size * stride, -1);
                b.nstm.resize(batch_size * stride, -1);
                b.buckets.resize(batch_size, 0);
                b.targets.resize(batch_size, 0.0);
                b.weights.resize(batch_size, 0.0);
                let bytes = 4 * (b.stm.capacity() + b.nstm.capacity() + b.buckets.capacity()
                    + b.targets.capacity() + b.weights.capacity()) + order.capacity() * std::mem::size_of::<usize>();
                let prepared = runner.prepare_validation(b.stm, b.nstm, b.buckets, b.targets, b.weights)
                    .map_err(|e| e.to_string())?;
                let prepared = (prepared, order);
                // Cache a contiguous prefix only. Stream oversized sets as before.
                if i == self.batches.len() && self.bytes + bytes <= 2usize << 30 {
                    self.bytes += bytes;
                    self.batches.push(prepared);
                    &self.batches[i]
                } else {
                    transient = prepared;
                    &transient
                }
            };
            let (inputs, order) = data;
            let append = |dst: &mut Vec<f32>, output: &[f32]| {
                let base = dst.len();
                dst.resize(base + order.len(), 0.0);
                for (&j, &value) in order.iter().zip(output) { dst[base + j] = value; }
            };
            if float && integer {
                let (a, b) = runner.forward_validation_pair(ctx, inputs).map_err(|e| e.to_string())?;
                append(&mut f, &a);
                append(&mut q, &b);
            } else {
                let out = runner.forward_validation(ctx, inputs, integer).map_err(|e| e.to_string())?;
                append(if integer { &mut q } else { &mut f }, &out);
            }
        }
        let scores: Vec<_> = positions.iter().map(|p| p.score()).collect();
        let outcomes: Vec<_> = positions.iter().map(|p| p.game_result()).collect();
        // The summary writer omits disabled columns. Reuse the computed slice
        // for the unused side of the shared metrics routine.
        reference_metrics(if float { &f } else { &q }, if integer { &q } else { &f },
            &scores, &outcomes, loss, false)
    }
}

pub fn validate_reference(
    runner: &sfnn2_runner::Runner,
    ctx: &Context,
    batch_size: usize,
    max_active: usize,
    layerstack: LayerStackMode,
    feature: CudaCppSfnnFeatureKind,
    positions: &[bulletou_lib::shogi::PackedSfenValue],
    progress: Option<&ShogiSfnnProgressQ16Params>,
    loss_config: ReferenceLoss,
    collect_diagnostics: bool,
) -> Result<ReferenceValidation, String> {
    let mut float = Vec::with_capacity(positions.len());
    let mut quantized = Vec::with_capacity(positions.len());
    let mut saturation = sfnn2_runner::SaturationCounts::default();
    for chunk in positions.chunks(batch_size) {
        let mut b = reference_validation_batch(runner, feature, layerstack, chunk, progress)?;
        if b.layout.max_active > max_active {
            return Err("validation sparse layout exceeds training".into());
        }
        let stride = b.layout.max_active;
        b.stm.resize(batch_size * stride, -1);
        b.nstm.resize(batch_size * stride, -1);
        b.buckets.resize(batch_size, 0);
        b.targets.resize(batch_size, 0.0);
        b.weights.resize(batch_size, 0.0);
        let host = || sfnn2_runner::Batch {
            stm: &b.stm,
            nstm: &b.nstm,
            buckets: &b.buckets,
            targets: &b.targets,
            entry_weights: &b.weights,
        };
        let f = runner.forward(ctx, host(), false).map_err(|e| e.to_string())?;
        let q = if collect_diagnostics {
            let (values, counts) = runner.forward_quantized_saturation(ctx, host(), chunk.len())
                .map_err(|e| e.to_string())?;
            saturation.positions += counts.positions;
            saturation.ft_upper += counts.ft_upper;
            saturation.l1_upper += counts.l1_upper;
            saturation.l1_square_upper += counts.l1_square_upper;
            saturation.l2_upper += counts.l2_upper;
            saturation.l2_square_upper += counts.l2_square_upper;
            values
        } else {
            runner.forward(ctx, host(), true).map_err(|e| e.to_string())?
        };
        if collect_diagnostics && float.is_empty() {
            let fake = runner.forward_fake_quant(ctx, host()).map_err(|e| e.to_string())?;
            let n=chunk.len();
            let scores: Vec<i16> = chunk.iter().map(|p| p.score()).collect();
            let outcomes: Vec<i8> = chunk.iter().map(|p| p.game_result()).collect();
            let m=reference_metrics(&fake[..n],&q[..n],&scores,&outcomes,loss_config,false)?;
            let mae=fake[..n].iter().zip(&q[..n]).map(|(&a,&b)| f64::from((a-b).abs())).sum::<f64>()/n as f64;
            let signs=fake[..n].iter().zip(&q[..n]).filter(|&(&a,&b)| (a>=0.0)!=(b>=0.0)).count();
            let accuracy=|v: Option<f64>| v.map_or_else(|| "n/a".to_string(),|x| format!("{x:.7}"));
            println!("  [qat-compare] positions={} fake_accuracy={} fake_loss={:.8} integer_accuracy={} integer_loss={:.8} output_abs_diff_mean={:.8} sign_disagreements={}",
                n,accuracy(m.accuracy),m.loss,accuracy(m.quantized_accuracy),m.quantized_loss,mae,signs);
        }
        float.extend_from_slice(&f[..chunk.len()]);
        quantized.extend_from_slice(&q[..chunk.len()]);
    }
    if collect_diagnostics {
        let n = saturation.positions as f64;
        println!("  [qstats] mode=gpu-sfnn2 positions={} ft_upper={:.4}% l1_upper={:.4}% l1_square_upper={:.4}% l2_upper={:.4}% l2_square_upper={:.4}%",
            saturation.positions, 100.0 * saturation.ft_upper as f64 / (n * (2 * runner.width()) as f64),
            100.0 * saturation.l1_upper as f64 / (n * 16.0), 100.0 * saturation.l1_square_upper as f64 / (n * 16.0),
            100.0 * saturation.l2_upper as f64 / (n * runner.h2() as f64), 100.0 * saturation.l2_square_upper as f64 / (n * runner.h2() as f64));
    }
    let scores: Vec<i16> = positions.iter().map(|p| p.score()).collect();
    let outcomes: Vec<i8> = positions.iter().map(|p| p.game_result()).collect();
    reference_metrics(&float, &quantized, &scores, &outcomes, loss_config, collect_diagnostics)
}

pub fn score_is_included(score: i16, cap: u16) -> bool {
    cap == 0 || score.unsigned_abs() < cap
}

pub fn filter_validation_scores(positions: &mut Vec<bulletou_lib::shogi::PackedSfenValue>, cap: u16) {
    if cap != 0 { positions.retain(|p| score_is_included(p.score(), cap)); }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn score_filter_handles_boundary_and_i16_min() {
        assert!(score_is_included(i16::MIN, 0));
        assert!(score_is_included(31999, 32000));
        assert!(score_is_included(-31999, 32000));
        assert!(!score_is_included(32000, 32000));
        assert!(!score_is_included(-32000, 32000));
        assert!(!score_is_included(i16::MIN, 32000));
        let mut positions = [0i16, 31999, -32000, i16::MIN].into_iter().map(|score| {
            let mut p = bulletou_lib::shogi::PackedSfenValue::default();
            p.as_bytes_mut()[32..34].copy_from_slice(&score.to_le_bytes());
            p
        }).collect::<Vec<_>>();
        filter_validation_scores(&mut positions, 32000);
        assert_eq!(positions.iter().map(|p| p.score()).collect::<Vec<_>>(), vec![0, 31999]);
    }
}
