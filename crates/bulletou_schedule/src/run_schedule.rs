//! Training schedule chunks and progress tracking.

#[derive(Clone, Debug)]
pub struct CudaCppScheduleChunk {
    pub epoch: usize,
    // Derived once from this epoch's LR endpoints and superbatch count.
    pub lr_step_gamma: f32,
    pub superbatch: usize,
    pub batches_per_superbatch: usize,
    pub batches_per_update: usize,
    pub steps: usize,
    pub cumulative_steps: usize,
    pub save_checkpoint: bool,
    pub run_validation: bool,
    pub run_quantized_validation: bool,
    pub lr_start: f32,
    pub lr_end: f32,
}

#[derive(Clone, Debug)]
pub struct CudaCppRunSchedule {
    pub cycle: Option<crate::GlobalCycle>,
    pub production: bool,
    pub total_steps: usize,
    pub batches_per_superbatch: usize,
    pub batches_per_update: usize,
    pub superbatches_per_epoch: usize,
    pub prior_positions: usize,
    pub lr_position_offset: usize,
    pub lr_period: u64,
    pub lr_step_gamma: f32,
    pub lr_step_positions: u64,
    pub chunks: Vec<CudaCppScheduleChunk>,
}

impl CudaCppRunSchedule {
    // Display the lifetime total, but keep timing/progress meters invocation-local.
    #[inline]
    pub fn display_positions(&self, run_positions: usize) -> usize {
        self.prior_positions.saturating_add(run_positions)
    }

    #[inline]
    pub fn epoch_superbatches(&self, epoch: usize) -> usize {
        let end = self.chunks.partition_point(|chunk| chunk.epoch <= epoch);
        end.checked_sub(1).and_then(|i| self.chunks.get(i)).filter(|chunk| chunk.epoch == epoch)
            .map(|chunk| chunk.superbatch).unwrap_or(if epoch == 0 { 0 } else { self.superbatches_per_epoch })
    }

    #[inline]
    pub fn progress_for_step(&self, seen_steps: usize) -> Option<CudaCppScheduleProgress> {
        self.progress_and_chunk(seen_steps).map(|(progress, _)| progress)
    }

    #[inline]
    pub fn progress_and_chunk(&self, seen_steps: usize) -> Option<(CudaCppScheduleProgress, &CudaCppScheduleChunk)> {
        if seen_steps == 0 {
            return None;
        }
        let index = self.chunks.partition_point(|chunk| chunk.cumulative_steps < seen_steps);
        let chunk = self.chunks.get(index)?;
        let batches_per_superbatch = chunk.batches_per_superbatch.max(1);
        let chunk_start = chunk.cumulative_steps.saturating_sub(chunk.steps);
        if seen_steps <= chunk_start { return None; }
        let offset = seen_steps - chunk_start - 1;
        let superbatch_count = chunk.steps.div_ceil(batches_per_superbatch);
        let first_superbatch = chunk.superbatch.saturating_sub(superbatch_count).saturating_add(1);
        Some((CudaCppScheduleProgress {
            epoch: chunk.epoch,
            superbatch: first_superbatch + offset / batches_per_superbatch,
            superbatches_per_epoch: self.epoch_superbatches(chunk.epoch),
            batch_in_superbatch: offset % batches_per_superbatch + 1,
            batches_per_superbatch,
            batches_per_update: chunk.batches_per_update.max(1),
        }, chunk))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaCppScheduleProgress {
    pub epoch: usize,
    pub superbatch: usize,
    pub superbatches_per_epoch: usize,
    pub batch_in_superbatch: usize,
    pub batches_per_superbatch: usize,
    pub batches_per_update: usize,
}

impl CudaCppScheduleProgress {
    pub fn display(self) -> String {
        format!(
            "epoch={} sb={}/{} batch={}/{}",
            self.epoch,
            self.superbatch,
            self.superbatches_per_epoch,
            self.batch_in_superbatch,
            self.batches_per_superbatch
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progress_tracks_chunk_and_epoch_boundaries() {
        let chunk = |epoch, superbatch, steps, cumulative_steps| CudaCppScheduleChunk {
            epoch, superbatch, batches_per_superbatch: 2, batches_per_update: 1, steps, cumulative_steps,
            lr_step_gamma: 1.0, save_checkpoint: false, run_validation: false,
            run_quantized_validation: false, lr_start: 0.1, lr_end: 0.1,
        };
        let schedule = CudaCppRunSchedule {
            cycle: None, production: true, total_steps: 10, batches_per_superbatch: 2,
            batches_per_update: 1, superbatches_per_epoch: 3, prior_positions: 100,
            lr_position_offset: 0, lr_period: 1, lr_step_gamma: 1.0, lr_step_positions: 1,
            chunks: vec![chunk(1, 2, 4, 4), chunk(2, 1, 2, 6), chunk(2, 3, 4, 10)],
        };
        assert_eq!(schedule.display_positions(50), 150);
        assert_eq!(schedule.progress_for_step(0), None);
        for (step, epoch, sb, batch, epoch_sbs) in [
            (1, 1, 1, 1, 2), (4, 1, 2, 2, 2), (5, 2, 1, 1, 3),
            (6, 2, 1, 2, 3), (7, 2, 2, 1, 3), (10, 2, 3, 2, 3),
        ] {
            let p = schedule.progress_for_step(step).unwrap();
            assert_eq!((p.epoch, p.superbatch, p.batch_in_superbatch, p.superbatches_per_epoch),
                (epoch, sb, batch, epoch_sbs));
        }
        assert_eq!(schedule.progress_for_step(11), None);
    }
}
