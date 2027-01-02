//! Position-based learning-rate scheduler adapters for Bullet trainers.

mod plateau;
pub use plateau::{PlateauLrState, PlateauMetrics, PlateauAction, PlateauMonitor, plateau_action_retries_teacher, plateau_action_rejects_update, plateau_action_epoch_final_metrics, epoch_final_should_stop};
use bulletou_lib::trainer::schedule::lr::LrScheduler;

/// Positions-based LR scheduler. Drops `start * gamma^n` where
/// `n = (prior_positions + in_run_positions) / positions_per_step`.
/// Decoupled from bullet's superbatch counter so the schedule tracks
/// actual data trained across rounds, regardless of how the user
/// chunked the teacher into `--teacher` invocations.
///
/// `prior_positions` is carried over from the existing top-level
/// `learn.log` so a multi-round / resumed workflow has a continuous
/// position count. The `lr(batch, sb)` callback computes the in-run
/// contribution from bullet's `(batch, sb)` (with `sb` here being
/// bullet's local counter, which restarts at 1 each `trainer.run`
/// call in the chunk loop).
#[derive(Clone, Debug)]
pub struct GeometricLR {
    pub start: f32,
    pub min: f32,
    pub period_positions: u64,
    pub prior_positions: u64,
    pub batch_size: usize,
    pub batches_per_superbatch: usize,
}

impl GeometricLR {
    /// Pure formula: LR for a given total cumulative position count.
    /// Used by both `LrScheduler::lr` and the `learn.log` enrich path
    /// so the trainer's LR and the logged LR always agree.
    ///
    /// `lr(t) = start * (min/start)^t` where `t = (total % period) /
    /// period`. Geometric interpolation in log space: at t=0 -> start
    /// (lr_max), t=1 -> min (lr_min). Warm restart at cycle boundary
    /// (= each `period_positions`), mirroring `CosineLR`.
    #[inline]
    pub fn lr_at_positions(start: f32, min: f32, period: u64, total: u64) -> f32 {
        if period == 0 {
            return start;
        }
        let in_cycle = (total % period) as f64;
        let t = in_cycle / period as f64;
        let s = start as f64;
        // min > 0 should be validated at CLI parse; clamp here defensively so
        // (min/start)^t doesn't degenerate to 0 for any t>0.
        let m = (min as f64).max(1e-12);
        let lr = s * (m / s).powf(t);
        lr as f32
    }
}

impl LrScheduler for GeometricLR {
    #[inline]
    fn lr(&self, batch: usize, superbatch: usize) -> f32 {
        let in_run =
            ((superbatch.saturating_sub(1) * self.batches_per_superbatch + batch) as u64) * (self.batch_size as u64);
        let total = self.prior_positions + in_run;
        Self::lr_at_positions(self.start, self.min, self.period_positions, total)
    }

    fn colourful(&self) -> String {
        format!(
            "geometric: start {} min {} period {} positions (cumulative, prior {})",
            self.start, self.min, self.period_positions, self.prior_positions
        )
    }
}

/// StepLR with an epoch-local warm restart. Drops LR by a fixed gamma every
/// `step_positions` trained positions within the current epoch, then resets
/// to `start` at the next epoch boundary.
#[derive(Clone, Debug)]
pub struct StepLR {
    pub start: f32,
    pub min: f32,
    pub gamma: f32,
    pub step_positions: u64,
    pub period_positions: u64,
    pub prior_positions: u64,
    pub batch_size: usize,
    pub batches_per_superbatch: usize,
}

impl StepLR {
    #[inline]
    pub fn lr_at_positions(
        start: f32,
        min: f32,
        gamma: f32,
        step_positions: u64,
        period_positions: u64,
        total: u64,
    ) -> f32 {
        if step_positions == 0 {
            return start;
        }
        let epoch_pos = if period_positions == 0 { total } else { total % period_positions };
        let steps = epoch_pos / step_positions;
        let lr = (start as f64) * (gamma as f64).powf(steps as f64);
        (lr as f32).max(min)
    }
}

impl LrScheduler for StepLR {
    #[inline]
    fn lr(&self, batch: usize, superbatch: usize) -> f32 {
        let in_run =
            ((superbatch.saturating_sub(1) * self.batches_per_superbatch + batch) as u64) * (self.batch_size as u64);
        let total = self.prior_positions + in_run;
        Self::lr_at_positions(self.start, self.min, self.gamma, self.step_positions, self.period_positions, total)
    }

    fn colourful(&self) -> String {
        format!(
            "step: start {} min {} gamma {} every {} positions, period {} positions (prior {})",
            self.start, self.min, self.gamma, self.step_positions, self.period_positions, self.prior_positions
        )
    }
}

/// Cosine annealing with warm restart (SGDR style), positions-based.
///
/// Mirrors [`GeometricLR`] structurally so the two schedules can be
/// dropped into the same training run as alternatives. Within each
/// `period_positions`-long cycle the LR sweeps `start` -> `min`
/// following the half-cosine curve; at cycle boundaries it snaps back
/// to `start` (warm restart). Bullet's `sb`-reset at each epoch lines
/// up with `in_run = 0` and the cycle index reset, so when
/// `period_positions == one epoch`, each epoch is exactly one full
/// cosine cycle  - apples-to-apples with the stepwise schedule which
/// also resets at epoch boundaries.
#[derive(Clone, Debug)]
pub struct CosineLR {
    pub start: f32,
    pub min: f32,
    pub period_positions: u64,
    pub prior_positions: u64,
    pub batch_size: usize,
    pub batches_per_superbatch: usize,
}

impl CosineLR {
    /// Pure formula: LR for a given cumulative position count.
    /// Used by both `LrScheduler::lr` and the `learn.log` enrich path.
    #[inline]
    pub fn lr_at_positions(start: f32, min: f32, period: u64, total: u64) -> f32 {
        if period == 0 {
            return start;
        }
        let in_cycle = (total % period) as f64;
        let t = in_cycle / period as f64;
        let cos_val = (std::f64::consts::PI * t).cos();
        let lr = min as f64 + 0.5 * (start - min) as f64 * (1.0 + cos_val);
        lr as f32
    }
}

impl LrScheduler for CosineLR {
    #[inline]
    fn lr(&self, batch: usize, superbatch: usize) -> f32 {
        let in_run =
            ((superbatch.saturating_sub(1) * self.batches_per_superbatch + batch) as u64) * (self.batch_size as u64);
        let total = self.prior_positions + in_run;
        Self::lr_at_positions(self.start, self.min, self.period_positions, total)
    }

    fn colourful(&self) -> String {
        format!(
            "cosine: start {} min {} period {} positions (cumulative, prior {})",
            self.start, self.min, self.period_positions, self.prior_positions
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Geometric schedule reaches lr_min near the end of one epoch and
    /// warm-restarts to lr_max at the cycle boundary.
    #[test]
    fn geometric_lr_warm_restarts() {
        let max = 0.001f32;
        let min = 0.00001f32;
        let period = 500_000_000u64;
        // t=0 -> lr_max
        let lr = GeometricLR::lr_at_positions(max, min, period, 0);
        assert!((lr - max).abs() < 1e-7, "t=0 should be lr_max, got {lr}");
        // t=0.5 -> log-space midpoint = sqrt(max * min)
        let lr = GeometricLR::lr_at_positions(max, min, period, period / 2);
        let geomean = (max as f64 * min as f64).sqrt() as f32;
        assert!((lr - geomean).abs() < 1e-6, "t=0.5 should be geomean {geomean}, got {lr}");
        // Just before cycle end -> near lr_min
        let lr = GeometricLR::lr_at_positions(max, min, period, period - 1);
        assert!(lr < min * 1.1, "near t=1 should approach lr_min, got {lr}");
        // Exact cycle boundary -> warm restart to lr_max
        let lr = GeometricLR::lr_at_positions(max, min, period, period);
        assert!((lr - max).abs() < 1e-7, "cycle boundary should warm-restart to lr_max, got {lr}");
    }

    /// Step schedule applies gamma every fixed position interval, restarts to
    /// lr_max at epoch boundaries, and floors at lr_min.
    #[test]
    fn step_lr_drops_by_fixed_gamma_and_restarts_each_epoch() {
        let max = 0.000875f32;
        let min = 0.00001f32;
        let gamma = 0.992f32;
        let step = 100_000_000u64;
        let period = step * 3;

        let lr0 = StepLR::lr_at_positions(max, min, gamma, step, period, 0);
        assert!((lr0 - max).abs() < 1e-9, "initial lr should be max, got {lr0}");

        let lr_mid = StepLR::lr_at_positions(max, min, gamma, step, period, step - 1);
        assert!((lr_mid - max).abs() < 1e-9, "drop should happen only at the step boundary, got {lr_mid}");

        let lr1 = StepLR::lr_at_positions(max, min, gamma, step, period, step);
        assert!((lr1 - max * gamma).abs() < 1e-9, "first boundary should apply gamma once, got {lr1}");

        let lr2 = StepLR::lr_at_positions(max, min, gamma, step, period, step * 2);
        assert!((lr2 - max * gamma * gamma).abs() < 1e-9, "second boundary should apply gamma twice, got {lr2}");

        let lr_restart = StepLR::lr_at_positions(max, min, gamma, step, period, period);
        assert!((lr_restart - max).abs() < 1e-9, "epoch boundary should restart to lr_max, got {lr_restart}");

        let lr_floor = StepLR::lr_at_positions(max, min, gamma, step, 0, step * 10_000);
        assert_eq!(lr_floor, min, "step should floor at lr_min");
    }

    #[test]
    fn step_lr_with_one_superbatch_step_drops_from_next_superbatch() {
        let scheduler = StepLR {
            start: 0.000875,
            min: 0.00001,
            gamma: 0.992,
            step_positions: 4 * 16_384,
            period_positions: 8 * 16_384,
            prior_positions: 0,
            batch_size: 16_384,
            batches_per_superbatch: 4,
        };

        assert!((scheduler.lr(0, 1) - 0.000875).abs() < 1e-12);
        assert!((scheduler.lr(3, 1) - 0.000875).abs() < 1e-12);
        assert!((scheduler.lr(0, 2) - 0.000875 * 0.992).abs() < 1e-12);
        assert!((scheduler.lr(0, 3) - 0.000875).abs() < 1e-12);
    }

    /// CosineLR formula: `lr_min + 0.5*(lr_max-lr_min)*(1+cos(pi*t))`.
    /// It should return lr_max at t=0, midpoint at t=0.5, lr_min near t=1,
    /// and warm-restart to lr_max at the cycle boundary.
    #[test]
    fn cosine_lr_formula_endpoints_and_restart() {
        let max = 0.001f32;
        let min = 0.00001f32;
        let period = 500_000_000u64;
        // t=0 -> lr_max
        let lr = CosineLR::lr_at_positions(max, min, period, 0);
        assert!((lr - max).abs() < 1e-7, "t=0 should be lr_max, got {lr}");
        // t=0.5 -> midpoint
        let lr = CosineLR::lr_at_positions(max, min, period, period / 2);
        let mid = min + 0.5 * (max - min);
        assert!((lr - mid).abs() < 1e-6, "t=0.5 should be midpoint {mid}, got {lr}");
        // Just before cycle end -> near lr_min
        let lr = CosineLR::lr_at_positions(max, min, period, period - 1);
        assert!(lr < min + 1e-5, "near t=1 should approach lr_min, got {lr}");
        // Exactly at cycle boundary -> restart at lr_max (cycle index increments,
        // in_cycle = 0).
        let lr = CosineLR::lr_at_positions(max, min, period, period);
        assert!((lr - max).abs() < 1e-7, "cycle boundary should warm-restart to lr_max, got {lr}");
        // Second cycle behaves the same way.
        let lr = CosineLR::lr_at_positions(max, min, period, period + period / 2);
        assert!((lr - mid).abs() < 1e-6, "cycle 2 midpoint same as cycle 1, got {lr}");
    }
}
