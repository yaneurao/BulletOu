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

fn next_superbatch_rate_boundary(first_superbatch: usize, rate: usize) -> usize {
    let rate = rate.max(1);
    first_superbatch.div_ceil(rate).saturating_mul(rate)
}

/// One epoch's save, validation and learning-rate settings.
#[derive(Clone, Copy, Debug)]
pub struct EpochChunkSettings {
    pub epoch: usize,
    pub first_superbatch: usize,
    pub superbatches: usize,
    pub batches_per_superbatch: usize,
    pub batches_per_update: usize,
    pub save_period_sbs: Option<usize>,
    pub validation_enabled: bool,
    pub validation_period_sbs: Option<usize>,
    pub validation_epoch_end_only: bool,
    pub quantized_validation_enabled: bool,
    pub quantized_validation_period_sbs: Option<usize>,
    pub quantized_validation_epoch_end_only: bool,
    pub quantized_rate_explicit: bool,
    pub save_epoch_end: bool,
    pub lr_step_gamma: f32,
    pub batch_size: usize,
    pub prior_positions: usize,
    pub cycle: Option<crate::GlobalCycle>,
}

/// Append the save/validation chunks for an epoch, preserving cumulative steps.
pub fn append_epoch_chunks(
    chunks: &mut Vec<CudaCppScheduleChunk>, cumulative: &mut usize,
    settings: &EpochChunkSettings, epoch_lr: &dyn Fn(usize) -> f32,
) -> Result<(), String> {
    let EpochChunkSettings { epoch, first_superbatch, superbatches, batches_per_superbatch,
        batches_per_update, save_period_sbs, validation_enabled, validation_period_sbs,
        validation_epoch_end_only, quantized_validation_enabled, quantized_validation_period_sbs,
        quantized_validation_epoch_end_only, quantized_rate_explicit, save_epoch_end,
        lr_step_gamma, batch_size, prior_positions, cycle } = *settings;
    let mut first_superbatch = first_superbatch;
    let mut cumulative_steps = *cumulative;
    while first_superbatch <= superbatches {
        let save_boundary = save_period_sbs.map(|rate| next_superbatch_rate_boundary(first_superbatch, rate));
        let validation_boundary = if let Some(rate) = validation_period_sbs {
            next_superbatch_rate_boundary(first_superbatch, rate)
        } else {
            usize::MAX
        };
        let quantized_validation_boundary = if quantized_rate_explicit {
            quantized_validation_period_sbs
                .map(|rate| next_superbatch_rate_boundary(first_superbatch, rate))
                .unwrap_or(usize::MAX)
        } else {
            usize::MAX
        };
        let last_superbatch = save_boundary
            .unwrap_or(usize::MAX)
            .min(validation_boundary)
            .min(quantized_validation_boundary)
            .min(superbatches);
        let save_checkpoint =
            save_boundary == Some(last_superbatch) || (last_superbatch == superbatches && save_epoch_end);
        let run_validation = validation_enabled
            && ((validation_epoch_end_only && last_superbatch == superbatches)
                || (!validation_epoch_end_only && (last_superbatch == validation_boundary || save_checkpoint)));
        let run_quantized_validation = quantized_validation_enabled
            && ((quantized_validation_epoch_end_only && last_superbatch == superbatches)
                || (!quantized_validation_epoch_end_only
                    && (save_checkpoint || last_superbatch == quantized_validation_boundary)));
        let superbatch_count = last_superbatch - first_superbatch + 1;
        let steps = superbatch_count.checked_mul(batches_per_superbatch).ok_or_else(|| {
            format!("cuda-cpp chunk step overflow at epoch={epoch}, superbatch={last_superbatch}")
        })?;
        let chunk_start_step = (first_superbatch - 1).checked_mul(batches_per_superbatch).ok_or("epoch step overflow")?;
        cumulative_steps = cumulative_steps.checked_add(steps).ok_or_else(|| {
            format!("cuda-cpp cumulative step overflow at epoch={epoch}, superbatch={last_superbatch}")
        })?;
        // The update uses the LR at the first batch of its accumulated group.
        let chunk_end_step = chunk_start_step.checked_add(steps).ok_or("epoch step overflow")?
            .saturating_sub(batches_per_update.max(1));
        let (lr_start, lr_end) = if let Some(cycle) = cycle {
            let prior = (prior_positions / batch_size) as u64;
            (cycle.lr(prior + (cumulative_steps - steps) as u64),
             cycle.lr(prior + (cumulative_steps - 1) as u64))
        } else {
            (epoch_lr(chunk_start_step), epoch_lr(chunk_end_step))
        };
        chunks.push(CudaCppScheduleChunk {
            epoch,
            lr_step_gamma,
            superbatch: last_superbatch,
            batches_per_superbatch,
            batches_per_update: batches_per_update,
            steps,
            cumulative_steps,
            save_checkpoint,
            run_validation,
            run_quantized_validation,
            lr_start,
            lr_end,
        });
        first_superbatch = last_superbatch + 1;
    }
    *cumulative = cumulative_steps;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_boundaries_preserve_save_validation_and_cumulative_steps() {
        let settings = EpochChunkSettings {
            epoch: 2, first_superbatch: 1, superbatches: 6, batches_per_superbatch: 2,
            batches_per_update: 1, save_period_sbs: Some(3), validation_enabled: true,
            validation_period_sbs: Some(2), validation_epoch_end_only: false,
            quantized_validation_enabled: true, quantized_validation_period_sbs: Some(4),
            quantized_validation_epoch_end_only: false, quantized_rate_explicit: true,
            save_epoch_end: true, lr_step_gamma: 0.9, batch_size: 64, prior_positions: 0, cycle: None,
        };
        let mut chunks = Vec::new();
        let mut cumulative = 4;
        append_epoch_chunks(&mut chunks, &mut cumulative, &settings, &|step| 1.0 / (step + 1) as f32).unwrap();
        assert_eq!(cumulative, 16);
        assert_eq!(chunks.iter().map(|c| c.superbatch).collect::<Vec<_>>(), vec![2, 3, 4, 6]);
        assert_eq!(chunks.iter().map(|c| c.cumulative_steps).collect::<Vec<_>>(), vec![8, 10, 12, 16]);
        assert_eq!(chunks.iter().map(|c| c.save_checkpoint).collect::<Vec<_>>(), vec![false, true, false, true]);
        assert_eq!(chunks.iter().map(|c| c.run_validation).collect::<Vec<_>>(), vec![true, true, true, true]);
        assert_eq!(chunks.iter().map(|c| c.run_quantized_validation).collect::<Vec<_>>(), vec![false, true, true, true]);
        assert_eq!((chunks[0].lr_start, chunks[0].lr_end), (1.0, 0.25));
        assert_eq!((chunks[3].lr_start, chunks[3].lr_end), (1.0 / 9.0, 1.0 / 12.0));
        let mut empty = Vec::new();
        let mut prior = 4;
        append_epoch_chunks(&mut empty, &mut prior, &EpochChunkSettings { first_superbatch: 7, ..settings }, &|_| 0.0).unwrap();
        assert!(empty.is_empty());
        assert_eq!(prior, 4);
    }

    #[test]
    fn chunk_cycle_uses_global_updates_and_never_calls_epoch_lr() {
        let cycle = crate::GlobalCycle { steps: 100, peak: 0.001, warmup: 0.1, div: 10.0, final_div: 100.0, wsd: None };
        let settings = EpochChunkSettings {
            epoch: 2, first_superbatch: 1, superbatches: 3, batches_per_superbatch: 2,
            batches_per_update: 1, save_period_sbs: Some(2), validation_enabled: false,
            validation_period_sbs: None, validation_epoch_end_only: false,
            quantized_validation_enabled: false, quantized_validation_period_sbs: None,
            quantized_validation_epoch_end_only: false, quantized_rate_explicit: false,
            save_epoch_end: true, lr_step_gamma: 1.0, batch_size: 64, prior_positions: 128, cycle: Some(cycle),
        };
        let mut chunks = Vec::new();
        let mut cumulative = 4;
        append_epoch_chunks(&mut chunks, &mut cumulative, &settings, &|_| panic!("cycle must not use epoch LR")).unwrap();
        assert_eq!(cumulative, 10);
        assert_eq!(chunks.len(), 2);
        assert_eq!((chunks[0].lr_start, chunks[0].lr_end), (cycle.lr(6), cycle.lr(9)));
        assert_eq!((chunks[1].lr_start, chunks[1].lr_end), (cycle.lr(10), cycle.lr(11)));
        let mut overflow_chunks = Vec::new();
        let mut near_max = usize::MAX;
        assert!(append_epoch_chunks(&mut overflow_chunks, &mut near_max, &settings, &|_| 0.0).is_err());
    }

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
