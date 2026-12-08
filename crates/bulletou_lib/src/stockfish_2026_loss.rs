//! Reference loss for nnue-pytorch commit 4582ecc6542b10e603db24b5c930abc2018e6271.
//! This is a scalar reference; it is not yet connected to the SFNN2 trainer.

#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub in_offset: f64,
    pub in_scaling: f64,
    pub out_offset: f64,
    pub out_scaling: f64,
    pub pow_exp: f64,
    pub qp_asymmetry: f64,
    pub w1: f64,
    pub w2: f64,
    pub tb_remap_base: f64,
    pub tb_remap_scale: f64,
    pub tb_remap_decay: f64,
}

impl Default for Params {
    fn default() -> Self {
        Self { in_offset: 285.2706341467852, in_scaling: 295.6539508488627,
            out_offset: 289.1258344152218, out_scaling: 379.98724077106635,
            pow_exp: 2.4340402395048404, qp_asymmetry: 0.22866886710086187,
            w1: 0.0, w2: 0.5, tb_remap_base: 4000.0, tb_remap_scale: 4000.0,
            tb_remap_decay: 0.85 }
    }
}

fn sigmoid(x: f64) -> f64 { 1.0 / (1.0 + (-x).exp()) }

impl Params {
    pub fn remap_score(self, score: f64) -> f64 {
        if score.abs() < 32000.0 - 245.0 { return score; }
        let plies = (32000.0 - score.abs()).max(0.0);
        let mapped = self.tb_remap_base + self.tb_remap_decay.powf(plies) * self.tb_remap_scale;
        if score < 0.0 { -mapped } else { mapped }
    }
    pub fn probability(score: f64, offset: f64, scaling: f64) -> f64 {
        0.5 * (1.0 + sigmoid((score - offset) / scaling) - sigmoid((-score - offset) / scaling))
    }
    /// Returns unnormalised weighted loss, gradient w.r.t. score_net, and sample weight.
    /// Lambda is fixed at 1: the teacher evaluation alone supplies the target.
    pub fn sample(self, score_net: f64, teacher_score: f64) -> (f64, f64, f64) {
        let pf = Self::probability(self.remap_score(teacher_score), self.out_offset, self.out_scaling);
        let a = sigmoid((score_net - self.in_offset) / self.in_scaling);
        let b = sigmoid((-score_net - self.in_offset) / self.in_scaling);
        let qf = 0.5 * (1.0 + a - b);
        let err = qf - pf;
        let asym = if err > 0.0 { 1.0 + self.qp_asymmetry } else { 1.0 };
        let weight = 1.0 + (2.0_f64.powf(self.w1) - 1.0)
            * ((pf - 0.5).powi(2) * pf * (1.0 - pf)).powf(self.w2);
        let grad = if err == 0.0 { 0.0 } else {
            asym * self.pow_exp * err.signum() * err.abs().powf(self.pow_exp - 1.0)
                * 0.5 * (a * (1.0 - a) + b * (1.0 - b)) / self.in_scaling
        };
        (weight * asym * err.abs().powf(self.pow_exp), weight * grad, weight)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn remapping_and_gradient() {
        let p = Params::default();
        assert_eq!(p.remap_score(31754.0), 31754.0);
        assert_eq!(p.remap_score(32000.0), 8000.0);
        assert_eq!(p.remap_score(-32000.0), -8000.0);
        for &(net, teacher) in &[(-800.0, 100.0), (800.0, -100.0), (0.0, 32000.0)] {
            let (loss, grad, weight) = p.sample(net, teacher);
            let h = 0.001;
            let finite = (p.sample(net+h, teacher).0 - p.sample(net-h, teacher).0)/(2.0*h);
            assert!(loss.is_finite() && weight == 1.0 && (grad-finite).abs() < 1e-9);
        }
    }
}
