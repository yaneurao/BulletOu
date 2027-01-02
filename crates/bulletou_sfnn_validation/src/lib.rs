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

