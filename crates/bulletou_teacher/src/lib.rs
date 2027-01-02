//! Feature-specific dispatch for NNUE and KPPT teacher batches.
use bulletou_lib::game::inputs::{ShogiHalfKpe9, ShogiHalfKPvm, ShogiKa2, ShogiKk, ShogiKkp, ShogiKpp};
use bulletou_lib::value::{FastBatchHost, KpptTeacherBatchConfig, TeacherDataloaderPos};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NnueFeature { Halfkp, Kp, Ka2, Halfkpe9, Halfkpvm }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KpptComponent { Kk, Kkp, Kpp }

pub struct TeacherBatch {
    pub batch: FastBatchHost,
    pub source: String,
    pub dataloader_pos: Option<TeacherDataloaderPos>,
}

pub fn dispatch_nnue_teacher_batch(
    settings: &KpptTeacherBatchConfig<'_>,
    feature_kind: NnueFeature,
    input_label: &'static str,
    batch_count: usize,
    visitor: &mut dyn FnMut(TeacherBatch) -> Result<(), String>,
) -> Result<usize, String> {
    match feature_kind {
        NnueFeature::Halfkp => {
            use bulletou_lib::value::{HalfkpTeacherBatchConfig, for_each_halfkp_teacher_fast_batch};
            let config = HalfkpTeacherBatchConfig {
                teacher: settings.teacher,
                batch_size: settings.batch_size,
                batch_index: settings.batch_index,
                dataloader_resume_pos: settings.dataloader_resume_pos,
                buffer_mb: settings.buffer_mb,
                loader_threads: settings.loader_threads,
                threads: settings.threads,
                queue_depth: settings.queue_depth,
                lambda: settings.lambda,
                scale: settings.scale,
                win_rate_model: settings.win_rate_model,
                wrm_target: settings.wrm_target,
                ft_factorize: false,
                score_drop_abs: settings.score_drop_abs,
                teacher_shuffle_buffer_batches: settings.teacher_shuffle_buffer_batches,
                teacher_shuffle_seed: settings.teacher_shuffle_seed,
                profile_prepare: settings.profile_prepare,
            };
            for_each_halfkp_teacher_fast_batch(&config, batch_count, |teacher_batch| {
                visitor(TeacherBatch {
                    batch: teacher_batch.batch,
                    source: teacher_batch.source,
                    dataloader_pos: teacher_batch.dataloader_pos,
                })
            })
            .map_err(|e| e.to_string())
        }
        NnueFeature::Kp => {
            use bulletou_lib::value::{KpTeacherBatchConfig, for_each_kp_teacher_fast_batch};
            let config = KpTeacherBatchConfig {
                teacher: settings.teacher,
                batch_size: settings.batch_size,
                batch_index: settings.batch_index,
                dataloader_resume_pos: settings.dataloader_resume_pos,
                buffer_mb: settings.buffer_mb,
                loader_threads: settings.loader_threads,
                threads: settings.threads,
                queue_depth: settings.queue_depth,
                lambda: settings.lambda,
                scale: settings.scale,
                win_rate_model: settings.win_rate_model,
                wrm_target: settings.wrm_target,
                score_drop_abs: settings.score_drop_abs,
                teacher_shuffle_buffer_batches: settings.teacher_shuffle_buffer_batches,
                teacher_shuffle_seed: settings.teacher_shuffle_seed,
                profile_prepare: settings.profile_prepare,
            };
            for_each_kp_teacher_fast_batch(&config, batch_count, |teacher_batch| {
                visitor(TeacherBatch {
                    batch: teacher_batch.batch,
                    source: teacher_batch.source,
                    dataloader_pos: teacher_batch.dataloader_pos,
                })
            })
            .map_err(|e| e.to_string())
        }
        NnueFeature::Ka2 => {
            use bulletou_lib::value::{KpptTeacherBatchConfig, for_each_kppt_teacher_fast_batch};
            let config = KpptTeacherBatchConfig {
                teacher: settings.teacher,
                batch_size: settings.batch_size,
                batch_index: settings.batch_index,
                dataloader_resume_pos: settings.dataloader_resume_pos,
                buffer_mb: settings.buffer_mb,
                loader_threads: settings.loader_threads,
                threads: settings.threads,
                queue_depth: settings.queue_depth,
                lambda: settings.lambda,
                scale: settings.scale,
                win_rate_model: settings.win_rate_model,
                wrm_target: settings.wrm_target,
                score_drop_abs: settings.score_drop_abs,
                teacher_shuffle_buffer_batches: settings.teacher_shuffle_buffer_batches,
                teacher_shuffle_seed: settings.teacher_shuffle_seed,
                profile_prepare: settings.profile_prepare,
            };
            for_each_kppt_teacher_fast_batch(
                ShogiKa2,
                input_label,
                &config,
                batch_count,
                |teacher_batch| {
                    visitor(TeacherBatch {
                        batch: teacher_batch.batch,
                        source: teacher_batch.source,
                        dataloader_pos: teacher_batch.dataloader_pos,
                    })
                },
            )
            .map_err(|e| e.to_string())
        }
        NnueFeature::Halfkpe9 => {
            use bulletou_lib::value::{KpptTeacherBatchConfig, for_each_kppt_teacher_fast_batch};
            let config = KpptTeacherBatchConfig {
                teacher: settings.teacher,
                batch_size: settings.batch_size,
                batch_index: settings.batch_index,
                dataloader_resume_pos: settings.dataloader_resume_pos,
                buffer_mb: settings.buffer_mb,
                loader_threads: settings.loader_threads,
                threads: settings.threads,
                queue_depth: settings.queue_depth,
                lambda: settings.lambda,
                scale: settings.scale,
                win_rate_model: settings.win_rate_model,
                wrm_target: settings.wrm_target,
                score_drop_abs: settings.score_drop_abs,
                teacher_shuffle_buffer_batches: settings.teacher_shuffle_buffer_batches,
                teacher_shuffle_seed: settings.teacher_shuffle_seed,
                profile_prepare: settings.profile_prepare,
            };
            for_each_kppt_teacher_fast_batch(
                ShogiHalfKpe9,
                input_label,
                &config,
                batch_count,
                |teacher_batch| {
                    visitor(TeacherBatch {
                        batch: teacher_batch.batch,
                        source: teacher_batch.source,
                        dataloader_pos: teacher_batch.dataloader_pos,
                    })
                },
            )
            .map_err(|e| e.to_string())
        }
        NnueFeature::Halfkpvm => {
            use bulletou_lib::value::{KpptTeacherBatchConfig, for_each_kppt_teacher_fast_batch};
            let config = KpptTeacherBatchConfig {
                teacher: settings.teacher,
                batch_size: settings.batch_size,
                batch_index: settings.batch_index,
                dataloader_resume_pos: settings.dataloader_resume_pos,
                buffer_mb: settings.buffer_mb,
                loader_threads: settings.loader_threads,
                threads: settings.threads,
                queue_depth: settings.queue_depth,
                lambda: settings.lambda,
                scale: settings.scale,
                win_rate_model: settings.win_rate_model,
                wrm_target: settings.wrm_target,
                score_drop_abs: settings.score_drop_abs,
                teacher_shuffle_buffer_batches: settings.teacher_shuffle_buffer_batches,
                teacher_shuffle_seed: settings.teacher_shuffle_seed,
                profile_prepare: settings.profile_prepare,
            };
            for_each_kppt_teacher_fast_batch(
                ShogiHalfKPvm,
                input_label,
                &config,
                batch_count,
                |teacher_batch| {
                    visitor(TeacherBatch {
                        batch: teacher_batch.batch,
                        source: teacher_batch.source,
                        dataloader_pos: teacher_batch.dataloader_pos,
                    })
                },
            )
            .map_err(|e| e.to_string())
        }
    }
}


pub fn dispatch_kppt_teacher_batch(
    settings: &KpptTeacherBatchConfig<'_>,
    component: KpptComponent,
    input_label: &'static str,
    batch_count: usize,
    visitor: &mut dyn FnMut(TeacherBatch) -> Result<(), String>,
) -> Result<usize, String> {
    use bulletou_lib::value::{KpptTeacherBatchConfig, for_each_kppt_teacher_fast_batch};

    let config = KpptTeacherBatchConfig {
        teacher: settings.teacher,
        batch_size: settings.batch_size,
        batch_index: settings.batch_index,
        dataloader_resume_pos: settings.dataloader_resume_pos,
        buffer_mb: settings.buffer_mb,
        loader_threads: settings.loader_threads,
        threads: settings.threads,
        queue_depth: settings.queue_depth,
        lambda: settings.lambda,
        scale: settings.scale,
        win_rate_model: settings.win_rate_model,
        wrm_target: settings.wrm_target,
        score_drop_abs: settings.score_drop_abs,
        teacher_shuffle_buffer_batches: settings.teacher_shuffle_buffer_batches,
        teacher_shuffle_seed: settings.teacher_shuffle_seed,
        profile_prepare: settings.profile_prepare,
    };

    match component {
        KpptComponent::Kk => {
            for_each_kppt_teacher_fast_batch(ShogiKk, input_label, &config, batch_count, |teacher_batch| {
                visitor(TeacherBatch {
                    batch: teacher_batch.batch,
                    source: teacher_batch.source,
                    dataloader_pos: teacher_batch.dataloader_pos,
                })
            })
        }
        KpptComponent::Kkp => {
            for_each_kppt_teacher_fast_batch(ShogiKkp, input_label, &config, batch_count, |teacher_batch| {
                visitor(TeacherBatch {
                    batch: teacher_batch.batch,
                    source: teacher_batch.source,
                    dataloader_pos: teacher_batch.dataloader_pos,
                })
            })
        }
        KpptComponent::Kpp => {
            for_each_kppt_teacher_fast_batch(ShogiKpp, input_label, &config, batch_count, |teacher_batch| {
                visitor(TeacherBatch {
                    batch: teacher_batch.batch,
                    source: teacher_batch.source,
                    dataloader_pos: teacher_batch.dataloader_pos,
                })
            })
        }
    }
    .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests;
