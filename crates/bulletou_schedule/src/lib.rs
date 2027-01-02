//! One Cycle and warmup-stable-decay learning-rate schedules.

mod run_schedule;
pub use run_schedule::{CudaCppScheduleChunk, CudaCppRunSchedule, CudaCppScheduleProgress, EpochChunkSettings, append_epoch_chunks};

#[derive(Debug, Copy, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct GlobalCycle {
    pub steps: u64,
    pub peak: f32,
    pub warmup: f32,
    pub div: f32,
    pub final_div: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wsd: Option<WsdPhases>,
}

#[derive(Debug, Copy, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct WsdPhases {
    pub warmup_steps: u64,
    pub decay_start: u64,
}

impl WsdPhases {
    pub fn new(total: u64, warmup: f32, decay: f64) -> Self {
        // tatara expands the shortest decimal representation of its f32 option
        // to f64 before truncation (e.g. 0.7 must give 7 steps out of 10).
        let pct = warmup.to_string().parse::<f64>().unwrap_or(f64::from(warmup));
        let warmup_steps = ((total as f64 * pct).floor() as u64).max(1);
        let tail = ((total as f64 * decay).floor() as u64).max(1);
        Self { warmup_steps, decay_start: total.saturating_sub(tail).max(warmup_steps) }
    }
}

impl GlobalCycle {

    // Round the configured fraction to a whole update. In particular,
    // f32(1/30) * 3662400 is slightly above 122080.
    pub fn warmup_updates(self) -> u64 {
        if let Some(phases) = self.wsd { return phases.warmup_steps; }
        (f64::from(self.warmup) * self.steps as f64).round() as u64
    }

    // Zero-based global optimizer update. Epoch, teacher and checkpoint
    // boundaries never restart the cosine phases.
    pub fn lr(self, update: u64) -> f32 {
        let peak = self.peak as f64;
        if let Some(phases) = self.wsd {
            let last = self.steps - 1;
            let i = update.min(last);
            let initial = 1.0 / f64::from(self.div);
            let end = 1.0 / (f64::from(self.div) * f64::from(self.final_div));
            let factor = if i < phases.warmup_steps {
                initial + (1.0 - initial) * (i as f64 / phases.warmup_steps as f64)
            } else if i < phases.decay_start {
                1.0
            } else if i >= last {
                end
            } else {
                let t = (i - phases.decay_start) as f64 / (last - phases.decay_start) as f64;
                end + 0.5 * (1.0 - end) * (1.0 + (std::f64::consts::PI * t).cos())
            };
            return (peak * factor) as f32;
        }
        let initial = self.peak / self.div;
        let start = f64::from(initial);
        let end = f64::from(initial / self.final_div);
        let last = (self.steps - 1) as f64;
        let boundary = f64::from(self.warmup) * self.steps as f64 - 1.0;
        let x = update.min(self.steps - 1) as f64;
        let (a,b,t) = if boundary > 0.0 && x <= boundary {
            (start, peak, x / boundary)
        } else if boundary == 0.0 && x == 0.0 {
            return self.peak;
        } else {
            (peak, end, (x - boundary) / (last - boundary))
        };
        (b + (a - b) * 0.5 * (1.0 + (std::f64::consts::PI * t).cos())) as f32
    }
}

