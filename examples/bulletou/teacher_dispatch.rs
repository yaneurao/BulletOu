use super::*;

// Compile the loader once per input type. Only the callback once per batch
// is dynamically dispatched; feature extraction stays statically dispatched.
#[cfg(feature = "cuda-cpp-backend")]
pub(super) fn dispatch_sfnn_teacher_batches(
    feature_kind: CudaCppSfnnFeatureKind,
    config: &bulletou_lib::value::SfnnTeacherBatchConfig<'_>,
    batch_count: usize,
    single_epoch: bool,
    visitor: &mut dyn FnMut(bulletou_lib::value::SfnnTeacherBatch) -> Result<(), String>,
) -> Result<usize, String> {
    use bulletou_lib::value::for_each_sfnn_teacher_fast_batch_packed as for_each_sfnn_teacher_fast_batch;
    use bulletou_lib::value::for_each_sfnn_teacher_fast_batch_single_epoch;

    match (feature_kind, single_epoch) {
        (CudaCppSfnnFeatureKind::CyfFull { symdedup }, false) => for_each_sfnn_teacher_fast_batch(
            ShogiHalfKaHm2CyfOptions::full_threat(symdedup), feature_kind.input_label(), config, batch_count, visitor),
        (CudaCppSfnnFeatureKind::CyfVariant(a), false) => for_each_sfnn_teacher_fast_batch(
            CudaCppSfnnFeatureKind::options(a), feature_kind.input_label(), config, batch_count, visitor),
        (CudaCppSfnnFeatureKind::CyfFull { symdedup }, true) => for_each_sfnn_teacher_fast_batch_single_epoch(
            ShogiHalfKaHm2CyfOptions::full_threat(symdedup), feature_kind.input_label(), config, batch_count, visitor),
        (CudaCppSfnnFeatureKind::CyfVariant(a), true) => for_each_sfnn_teacher_fast_batch_single_epoch(
            CudaCppSfnnFeatureKind::options(a), feature_kind.input_label(), config, batch_count, visitor),
        (CudaCppSfnnFeatureKind::Halfka2hmCyf | CudaCppSfnnFeatureKind::Halfka2hmCyfMixed, false) =>
            for_each_sfnn_teacher_fast_batch(ShogiHalfKaHm2Cyf, feature_kind.input_label(), config, batch_count, visitor),
        (CudaCppSfnnFeatureKind::Halfka2hmCyf | CudaCppSfnnFeatureKind::Halfka2hmCyfMixed, true) =>
            for_each_sfnn_teacher_fast_batch_single_epoch(ShogiHalfKaHm2Cyf, feature_kind.input_label(), config, batch_count, visitor),
        (CudaCppSfnnFeatureKind::Halfka1hm, false) => {
            for_each_sfnn_teacher_fast_batch(ShogiHalfKaHm1, feature_kind.input_label(), config, batch_count, visitor)
        }
        (CudaCppSfnnFeatureKind::Halfka2hm, false) => {
            for_each_sfnn_teacher_fast_batch(ShogiHalfKaHm2, feature_kind.input_label(), config, batch_count, visitor)
        }
        (CudaCppSfnnFeatureKind::Halfka2, false) => {
            for_each_sfnn_teacher_fast_batch(ShogiHalfKa2, feature_kind.input_label(), config, batch_count, visitor)
        }
        (CudaCppSfnnFeatureKind::Ka2, false) => {
            for_each_sfnn_teacher_fast_batch(ShogiKa2, feature_kind.input_label(), config, batch_count, visitor)
        }
        (CudaCppSfnnFeatureKind::Halfka1hm, true) => for_each_sfnn_teacher_fast_batch_single_epoch(
            ShogiHalfKaHm1,
            feature_kind.input_label(),
            config,
            batch_count,
            visitor,
        ),
        (CudaCppSfnnFeatureKind::Halfka2hm, true) => for_each_sfnn_teacher_fast_batch_single_epoch(
            ShogiHalfKaHm2,
            feature_kind.input_label(),
            config,
            batch_count,
            visitor,
        ),
        (CudaCppSfnnFeatureKind::Halfka2, true) => for_each_sfnn_teacher_fast_batch_single_epoch(
            ShogiHalfKa2,
            feature_kind.input_label(),
            config,
            batch_count,
            visitor,
        ),
        (CudaCppSfnnFeatureKind::Ka2, true) => for_each_sfnn_teacher_fast_batch_single_epoch(
            ShogiKa2,
            feature_kind.input_label(),
            config,
            batch_count,
            visitor,
        ),
    }
    .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dispatch_matches_direct_loader_and_propagates_errors() {
        use bulletou_lib::value::{for_each_sfnn_teacher_fast_batch_packed, SfnnTeacherBatchConfig};
        use bulletou_lib::game::outputs::ShogiSfnnLayerStackBucketKind;
        let path = std::env::temp_dir().join(format!("bulletou-dispatch-{}.pack", std::process::id()));
        let mut bytes = vec![1u8];
        for (mv, score) in [(59u16 | (60 << 7), 10i16), (21 | (20 << 7), -20),
                            (14 | (15 << 7), 30), (66 | (65 << 7), -40)] {
            bytes.extend_from_slice(&mv.to_le_bytes());
            bytes.extend_from_slice(&score.to_le_bytes());
        }
        bytes.extend_from_slice(&(1u16 | (1 << 7)).to_le_bytes());
        bytes.push(0);
        std::fs::write(&path, bytes).unwrap();
        let path_str = path.to_str().unwrap();
        let config = SfnnTeacherBatchConfig {
            skip_in_check: false, refill_score_drop_abs: None, teacher: path_str,
            batch_size: 2, batch_index: 0, dataloader_resume_pos: None,
            layerstack_bucket: ShogiSfnnLayerStackBucketKind::KingRank9,
            buffer_mb: 1, loader_threads: 1, threads: 1, queue_depth: 1,
            lambda: 1.0, scale: 400.0, win_rate_model: false, wrm_target: Default::default(),
            hard_progress_params: None, score_drop_abs: None, teacher_shuffle_buffer_batches: 0,
            teacher_shuffle_seed: 0, profile_prepare: false, compact_sparse: false,
        };
        let mut expected = Vec::new();
        for_each_sfnn_teacher_fast_batch_packed(ShogiHalfKaHm2, CudaCppSfnnFeatureKind::Halfka2hm.input_label(),
            &config, 1, |b| { expected.push(b); Ok::<(), String>(()) }).unwrap();
        let mut actual = Vec::new();
        dispatch_sfnn_teacher_batches(CudaCppSfnnFeatureKind::Halfka2hm, &config, 1, false,
            &mut |b| { actual.push(b); Ok(()) }).unwrap();
        assert_eq!(actual.len(), 1);
        assert_eq!(actual[0].batch.stm, expected[0].batch.stm);
        assert_eq!(actual[0].batch.nstm, expected[0].batch.nstm);
        assert_eq!(actual[0].batch.targets, expected[0].batch.targets);
        assert_eq!(actual[0].dataloader_pos, expected[0].dataloader_pos);
        let err = dispatch_sfnn_teacher_batches(CudaCppSfnnFeatureKind::Halfka2hm, &config, 1, false,
            &mut |_| Err("test callback error".to_string())).unwrap_err();
        assert!(err.contains("test callback error"));
        let args = Args::try_parse_from(["bulletou", "--teacher", path_str]).unwrap();
        let options = CudaCppNnueTeacherOptions { batch_size: 2, batch_index: 0,
            dataloader_resume_pos: None, loader_threads: 1, teacher_threads: 1,
            queue_depth: 1, teacher_shuffle_buffer_batches: 0 };
        for kind in [CudaCppNnueFeatureKind::Halfkp, CudaCppNnueFeatureKind::Kp,
                     CudaCppNnueFeatureKind::Ka2, CudaCppNnueFeatureKind::Halfkpe9,
                     CudaCppNnueFeatureKind::Halfkpvm] {
            let mut a = Vec::new();
            for_each_cuda_cpp_nnue_teacher_batch(&args, kind, options, 1, |b| { a.push(b); Ok(()) }).unwrap();
            let mut b = Vec::new();
            dispatch_nnue_teacher_batch(&args, kind, options, 1, &mut |x| { b.push(x); Ok(()) }).unwrap();
            assert_eq!(a.len(), 1);
            assert_eq!(a[0].batch.stm, b[0].batch.stm);
            assert_eq!(a[0].batch.nstm, b[0].batch.nstm);
            assert_eq!(a[0].batch.targets, b[0].batch.targets);
            assert_eq!(a[0].dataloader_pos, b[0].dataloader_pos);
        }
        for kind in [CudaCppKpptComponent::Kk, CudaCppKpptComponent::Kkp, CudaCppKpptComponent::Kpp] {
            let mut a = Vec::new();
            for_each_cuda_cpp_kppt_teacher_batch(&args, kind, options, 1, |b| { a.push(b); Ok(()) }).unwrap();
            let mut b = Vec::new();
            dispatch_kppt_teacher_batch(&args, kind, options, 1, &mut |x| { b.push(x); Ok(()) }).unwrap();
            assert_eq!(a.len(), 1);
            assert_eq!(a[0].batch.stm, b[0].batch.stm);
            assert_eq!(a[0].batch.nstm, b[0].batch.nstm);
            assert_eq!(a[0].batch.targets, b[0].batch.targets);
            assert_eq!(a[0].dataloader_pos, b[0].dataloader_pos);
        }
        std::fs::remove_file(path).unwrap();
    }
}

#[cfg(feature = "cuda-cpp-backend")]
pub(super) fn dispatch_nnue_teacher_batch(
    args: &Args,
    feature_kind: CudaCppNnueFeatureKind,
    options: CudaCppNnueTeacherOptions,
    batch_count: usize,
    visitor: &mut dyn FnMut(CudaCppNnueTeacherBatch) -> Result<(), String>,
) -> Result<usize, String> {
    match feature_kind {
        CudaCppNnueFeatureKind::Halfkp => {
            use bulletou_lib::value::{HalfkpTeacherBatchConfig, for_each_halfkp_teacher_fast_batch};
            let config = HalfkpTeacherBatchConfig {
                teacher: &args.teacher,
                batch_size: options.batch_size,
                batch_index: options.batch_index,
                dataloader_resume_pos: options.dataloader_resume_pos,
                buffer_mb: args.buffer_mb,
                loader_threads: options.loader_threads,
                threads: options.teacher_threads,
                queue_depth: options.queue_depth,
                lambda: args.lambda,
                scale: effective_scale(args),
                win_rate_model: effective_win_rate_model(args),
                wrm_target: effective_wrm_target_params(args),
                ft_factorize: false,
                score_drop_abs: (args.score_drop_abs > 0).then_some(args.score_drop_abs),
                teacher_shuffle_buffer_batches: options.teacher_shuffle_buffer_batches,
                teacher_shuffle_seed: args.teacher_shuffle_seed,
                profile_prepare: args.cuda_cpp_profile_teacher_prepare,
            };
            for_each_halfkp_teacher_fast_batch(&config, batch_count, |teacher_batch| {
                visitor(CudaCppNnueTeacherBatch {
                    batch: teacher_batch.batch,
                    source: teacher_batch.source,
                    dataloader_pos: teacher_batch.dataloader_pos,
                })
            })
            .map_err(|e| e.to_string())
        }
        CudaCppNnueFeatureKind::Kp => {
            use bulletou_lib::value::{KpTeacherBatchConfig, for_each_kp_teacher_fast_batch};
            let config = KpTeacherBatchConfig {
                teacher: &args.teacher,
                batch_size: options.batch_size,
                batch_index: options.batch_index,
                dataloader_resume_pos: options.dataloader_resume_pos,
                buffer_mb: args.buffer_mb,
                loader_threads: options.loader_threads,
                threads: options.teacher_threads,
                queue_depth: options.queue_depth,
                lambda: args.lambda,
                scale: effective_scale(args),
                win_rate_model: effective_win_rate_model(args),
                wrm_target: effective_wrm_target_params(args),
                score_drop_abs: (args.score_drop_abs > 0).then_some(args.score_drop_abs),
                teacher_shuffle_buffer_batches: options.teacher_shuffle_buffer_batches,
                teacher_shuffle_seed: args.teacher_shuffle_seed,
                profile_prepare: args.cuda_cpp_profile_teacher_prepare,
            };
            for_each_kp_teacher_fast_batch(&config, batch_count, |teacher_batch| {
                visitor(CudaCppNnueTeacherBatch {
                    batch: teacher_batch.batch,
                    source: teacher_batch.source,
                    dataloader_pos: teacher_batch.dataloader_pos,
                })
            })
            .map_err(|e| e.to_string())
        }
        CudaCppNnueFeatureKind::Ka2 => {
            use bulletou_lib::value::{KpptTeacherBatchConfig, for_each_kppt_teacher_fast_batch};
            let config = KpptTeacherBatchConfig {
                teacher: &args.teacher,
                batch_size: options.batch_size,
                batch_index: options.batch_index,
                dataloader_resume_pos: options.dataloader_resume_pos,
                buffer_mb: args.buffer_mb,
                loader_threads: options.loader_threads,
                threads: options.teacher_threads,
                queue_depth: options.queue_depth,
                lambda: args.lambda,
                scale: effective_scale(args),
                win_rate_model: effective_win_rate_model(args),
                wrm_target: effective_wrm_target_params(args),
                score_drop_abs: (args.score_drop_abs > 0).then_some(args.score_drop_abs),
                teacher_shuffle_buffer_batches: options.teacher_shuffle_buffer_batches,
                teacher_shuffle_seed: args.teacher_shuffle_seed,
                profile_prepare: args.cuda_cpp_profile_teacher_prepare,
            };
            for_each_kppt_teacher_fast_batch(
                ShogiKa2,
                feature_kind.input_label(),
                &config,
                batch_count,
                |teacher_batch| {
                    visitor(CudaCppNnueTeacherBatch {
                        batch: teacher_batch.batch,
                        source: teacher_batch.source,
                        dataloader_pos: teacher_batch.dataloader_pos,
                    })
                },
            )
            .map_err(|e| e.to_string())
        }
        CudaCppNnueFeatureKind::Halfkpe9 => {
            use bulletou_lib::value::{KpptTeacherBatchConfig, for_each_kppt_teacher_fast_batch};
            let config = KpptTeacherBatchConfig {
                teacher: &args.teacher,
                batch_size: options.batch_size,
                batch_index: options.batch_index,
                dataloader_resume_pos: options.dataloader_resume_pos,
                buffer_mb: args.buffer_mb,
                loader_threads: options.loader_threads,
                threads: options.teacher_threads,
                queue_depth: options.queue_depth,
                lambda: args.lambda,
                scale: effective_scale(args),
                win_rate_model: effective_win_rate_model(args),
                wrm_target: effective_wrm_target_params(args),
                score_drop_abs: (args.score_drop_abs > 0).then_some(args.score_drop_abs),
                teacher_shuffle_buffer_batches: options.teacher_shuffle_buffer_batches,
                teacher_shuffle_seed: args.teacher_shuffle_seed,
                profile_prepare: args.cuda_cpp_profile_teacher_prepare,
            };
            for_each_kppt_teacher_fast_batch(
                ShogiHalfKpe9,
                feature_kind.input_label(),
                &config,
                batch_count,
                |teacher_batch| {
                    visitor(CudaCppNnueTeacherBatch {
                        batch: teacher_batch.batch,
                        source: teacher_batch.source,
                        dataloader_pos: teacher_batch.dataloader_pos,
                    })
                },
            )
            .map_err(|e| e.to_string())
        }
        CudaCppNnueFeatureKind::Halfkpvm => {
            use bulletou_lib::value::{KpptTeacherBatchConfig, for_each_kppt_teacher_fast_batch};
            let config = KpptTeacherBatchConfig {
                teacher: &args.teacher,
                batch_size: options.batch_size,
                batch_index: options.batch_index,
                dataloader_resume_pos: options.dataloader_resume_pos,
                buffer_mb: args.buffer_mb,
                loader_threads: options.loader_threads,
                threads: options.teacher_threads,
                queue_depth: options.queue_depth,
                lambda: args.lambda,
                scale: effective_scale(args),
                win_rate_model: effective_win_rate_model(args),
                wrm_target: effective_wrm_target_params(args),
                score_drop_abs: (args.score_drop_abs > 0).then_some(args.score_drop_abs),
                teacher_shuffle_buffer_batches: options.teacher_shuffle_buffer_batches,
                teacher_shuffle_seed: args.teacher_shuffle_seed,
                profile_prepare: args.cuda_cpp_profile_teacher_prepare,
            };
            for_each_kppt_teacher_fast_batch(
                ShogiHalfKPvm,
                feature_kind.input_label(),
                &config,
                batch_count,
                |teacher_batch| {
                    visitor(CudaCppNnueTeacherBatch {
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


#[cfg(feature = "cuda-cpp-backend")]
pub(super) fn dispatch_kppt_teacher_batch(
    args: &Args,
    component: CudaCppKpptComponent,
    options: CudaCppNnueTeacherOptions,
    batch_count: usize,
    visitor: &mut dyn FnMut(CudaCppKpptTeacherBatch) -> Result<(), String>,
) -> Result<usize, String> {
    use bulletou_lib::value::{KpptTeacherBatchConfig, for_each_kppt_teacher_fast_batch};

    let config = KpptTeacherBatchConfig {
        teacher: &args.teacher,
        batch_size: options.batch_size,
        batch_index: options.batch_index,
        dataloader_resume_pos: options.dataloader_resume_pos,
        buffer_mb: args.buffer_mb,
        loader_threads: options.loader_threads,
        threads: options.teacher_threads,
        queue_depth: options.queue_depth,
        lambda: args.lambda,
        scale: effective_scale(args),
        win_rate_model: effective_win_rate_model(args),
        wrm_target: effective_wrm_target_params(args),
        score_drop_abs: (args.score_drop_abs > 0).then_some(args.score_drop_abs),
        teacher_shuffle_buffer_batches: options.teacher_shuffle_buffer_batches,
        teacher_shuffle_seed: args.teacher_shuffle_seed,
        profile_prepare: args.cuda_cpp_profile_teacher_prepare,
    };

    match component {
        CudaCppKpptComponent::Kk => {
            for_each_kppt_teacher_fast_batch(ShogiKk, component.input_label(), &config, batch_count, |teacher_batch| {
                visitor(CudaCppKpptTeacherBatch {
                    batch: teacher_batch.batch,
                    source: teacher_batch.source,
                    dataloader_pos: teacher_batch.dataloader_pos,
                })
            })
        }
        CudaCppKpptComponent::Kkp => {
            for_each_kppt_teacher_fast_batch(ShogiKkp, component.input_label(), &config, batch_count, |teacher_batch| {
                visitor(CudaCppKpptTeacherBatch {
                    batch: teacher_batch.batch,
                    source: teacher_batch.source,
                    dataloader_pos: teacher_batch.dataloader_pos,
                })
            })
        }
        CudaCppKpptComponent::Kpp => {
            for_each_kppt_teacher_fast_batch(ShogiKpp, component.input_label(), &config, batch_count, |teacher_batch| {
                visitor(CudaCppKpptTeacherBatch {
                    batch: teacher_batch.batch,
                    source: teacher_batch.source,
                    dataloader_pos: teacher_batch.dataloader_pos,
                })
            })
        }
    }
    .map_err(|e| e.to_string())
}
