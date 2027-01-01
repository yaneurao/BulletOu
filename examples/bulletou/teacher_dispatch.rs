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
        std::fs::remove_file(path).unwrap();
    }
}
