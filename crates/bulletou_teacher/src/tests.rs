use super::*;
use bulletou_lib::value::{for_each_halfkp_teacher_fast_batch, for_each_kp_teacher_fast_batch,
    for_each_kppt_teacher_fast_batch, HalfkpTeacherBatchConfig, KpTeacherBatchConfig};

#[test]
fn dispatch_matches_direct_loaders_and_propagates_errors() {
    let path = std::env::temp_dir().join(format!("bulletou-teacher-dispatch-{}.pack", std::process::id()));
    let mut bytes = vec![1u8];
    for (mv, score) in [(59u16 | (60 << 7), 10i16), (21 | (20 << 7), -20),
                        (14 | (15 << 7), 30), (66 | (65 << 7), -40)] {
        bytes.extend_from_slice(&mv.to_le_bytes());
        bytes.extend_from_slice(&score.to_le_bytes());
    }
    bytes.extend_from_slice(&(1u16 | (1 << 7)).to_le_bytes());
    bytes.push(0);
    std::fs::write(&path, bytes).unwrap();
    let config = KpptTeacherBatchConfig {
        teacher: path.to_str().unwrap(), batch_size: 2, batch_index: 0, dataloader_resume_pos: None,
        buffer_mb: 1, loader_threads: 1, threads: 1, queue_depth: 1, lambda: 1.0, scale: 400.0,
        win_rate_model: false, wrm_target: Default::default(), score_drop_abs: None,
        teacher_shuffle_buffer_batches: 0, teacher_shuffle_seed: 0, profile_prepare: false,
    };
    macro_rules! push_batch {
        ($out:ident, $b:ident) => { $out.push(TeacherBatch {
            batch: $b.batch, source: $b.source, dataloader_pos: $b.dataloader_pos,
        }) };
    }
    for (feature, label) in [(NnueFeature::Halfkp, "halfkp"), (NnueFeature::Kp, "kp"),
        (NnueFeature::Ka2, "ka2"), (NnueFeature::Halfkpe9, "halfkpe9"), (NnueFeature::Halfkpvm, "halfkpvm")] {
        let mut actual = Vec::new();
        dispatch_nnue_teacher_batch(&config, feature, label, 1, &mut |b| { actual.push(b); Ok(()) }).unwrap();
        let mut expected = Vec::new();
        match feature {
            NnueFeature::Halfkp => {
                let c = HalfkpTeacherBatchConfig { teacher: config.teacher, batch_size: config.batch_size,
                    batch_index: config.batch_index, dataloader_resume_pos: config.dataloader_resume_pos,
                    buffer_mb: config.buffer_mb, loader_threads: config.loader_threads, threads: config.threads,
                    queue_depth: config.queue_depth, lambda: config.lambda, scale: config.scale,
                    win_rate_model: config.win_rate_model, wrm_target: config.wrm_target, ft_factorize: false,
                    score_drop_abs: config.score_drop_abs, teacher_shuffle_buffer_batches: config.teacher_shuffle_buffer_batches,
                    teacher_shuffle_seed: config.teacher_shuffle_seed, profile_prepare: config.profile_prepare };
                for_each_halfkp_teacher_fast_batch(&c, 1, |b| { push_batch!(expected, b); Ok::<(), String>(()) }).unwrap();
            }
            NnueFeature::Kp => {
                let c = KpTeacherBatchConfig { teacher: config.teacher, batch_size: config.batch_size,
                    batch_index: config.batch_index, dataloader_resume_pos: config.dataloader_resume_pos,
                    buffer_mb: config.buffer_mb, loader_threads: config.loader_threads, threads: config.threads,
                    queue_depth: config.queue_depth, lambda: config.lambda, scale: config.scale,
                    win_rate_model: config.win_rate_model, wrm_target: config.wrm_target,
                    score_drop_abs: config.score_drop_abs, teacher_shuffle_buffer_batches: config.teacher_shuffle_buffer_batches,
                    teacher_shuffle_seed: config.teacher_shuffle_seed, profile_prepare: config.profile_prepare };
                for_each_kp_teacher_fast_batch(&c, 1, |b| { push_batch!(expected, b); Ok::<(), String>(()) }).unwrap();
            }
            NnueFeature::Ka2 => { for_each_kppt_teacher_fast_batch(ShogiKa2, label, &config, 1,
                |b| { push_batch!(expected, b); Ok::<(), String>(()) }).unwrap(); }
            NnueFeature::Halfkpe9 => { for_each_kppt_teacher_fast_batch(ShogiHalfKpe9, label, &config, 1,
                |b| { push_batch!(expected, b); Ok::<(), String>(()) }).unwrap(); }
            NnueFeature::Halfkpvm => { for_each_kppt_teacher_fast_batch(ShogiHalfKPvm, label, &config, 1,
                |b| { push_batch!(expected, b); Ok::<(), String>(()) }).unwrap(); }
        }
        compare(&actual, &expected);
        assert!(dispatch_nnue_teacher_batch(&config, feature, label, 1,
            &mut |_| Err("callback failure".to_string())).unwrap_err().contains("callback failure"));
    }
    for (component, label) in [(KpptComponent::Kk, "kk"), (KpptComponent::Kkp, "kkp"), (KpptComponent::Kpp, "kpp")] {
        let mut actual = Vec::new();
        dispatch_kppt_teacher_batch(&config, component, label, 1, &mut |b| { actual.push(b); Ok(()) }).unwrap();
        let mut expected = Vec::new();
        match component {
            KpptComponent::Kk => { for_each_kppt_teacher_fast_batch(ShogiKk, label, &config, 1,
                |b| { push_batch!(expected, b); Ok::<(), String>(()) }).unwrap(); }
            KpptComponent::Kkp => { for_each_kppt_teacher_fast_batch(ShogiKkp, label, &config, 1,
                |b| { push_batch!(expected, b); Ok::<(), String>(()) }).unwrap(); }
            KpptComponent::Kpp => { for_each_kppt_teacher_fast_batch(ShogiKpp, label, &config, 1,
                |b| { push_batch!(expected, b); Ok::<(), String>(()) }).unwrap(); }
        }
        compare(&actual, &expected);
        assert!(dispatch_kppt_teacher_batch(&config, component, label, 1,
            &mut |_| Err("callback failure".to_string())).unwrap_err().contains("callback failure"));
    }
    std::fs::remove_file(path).unwrap();
}

fn compare(actual: &[TeacherBatch], expected: &[TeacherBatch]) {
    assert_eq!(actual.len(), 1);
    assert_eq!(expected.len(), 1);
    assert_eq!(actual[0].batch.stm, expected[0].batch.stm);
    assert_eq!(actual[0].batch.nstm, expected[0].batch.nstm);
    assert_eq!(actual[0].batch.targets, expected[0].batch.targets);
    assert_eq!(actual[0].source, expected[0].source);
    assert_eq!(actual[0].dataloader_pos, expected[0].dataloader_pos);
}
