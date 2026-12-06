//! Read-only teacher integration test for the isolated SFNN2 reference runner.
use super::*;

#[test]
#[ignore = "requires BULLETOU_SFNN2_TEACHER and BULLETOU_SFNN2_PROGRESS; allocates ~1.3 GiB GPU memory"]
fn actual_halfkahm2_teacher_and_progress_train_reference() {
    use bulletou_cuda_cpp::{Context, RAdamUpdateParams, RangerUpdateParams, ScalarLossKind, sfnn2_runner};
    use bulletou_lib::value::SfnnTeacherBatchConfig;
    let teacher = std::env::var("BULLETOU_SFNN2_TEACHER").expect("BULLETOU_SFNN2_TEACHER");
    let progress = std::env::var("BULLETOU_SFNN2_PROGRESS").expect("BULLETOU_SFNN2_PROGRESS");
    let arch: NnueArch = "SFNN_FT8_halfkahm2_1024_16_32_k3k3_progress8".parse().unwrap();
    let layerstack = arch.layerstack.unwrap();
    assert_eq!(layerstack.num_stacks(), 72);
    let params = read_sfnn_progress_params_from_progress_bin(Path::new(&progress)).unwrap();
    let config = SfnnTeacherBatchConfig {
        teacher: &teacher,
        batch_size: 16,
        batch_index: 0,
        dataloader_resume_pos: None,
        layerstack_bucket: layerstack.bucket_kind(),
        buffer_mb: 16,
        loader_threads: 1,
        threads: 1,
        queue_depth: 1,
        lambda: 1.0,
        scale: 400.0,
        win_rate_model: false,
        wrm_target: Default::default(),
        hard_progress_params: Some(params),
        score_drop_abs: None,
        teacher_shuffle_buffer_batches: 0,
        teacher_shuffle_seed: 1,
        profile_prepare: false,
    };
    let mut data = None;
    for_each_cuda_cpp_sfnn_teacher_batch(CudaCppSfnnFeatureKind::Halfka2hm, &config, 1, |b| {
        data = Some(b.batch);
        Ok(())
    })
    .unwrap();
    let batch = data.expect("teacher batch");
    assert!(batch.buckets.iter().all(|&b| (0..72).contains(&b)));
    assert!(batch.stm.iter().any(|&i| i >= 0) && batch.nstm.iter().any(|&i| i >= 0));
    let width = 1024;
    let rows = 73_305;
    let stacks = 72;
    let ft = vec![0.0005; rows * width];
    let ft_bias = vec![0.1; width];
    let l1 = vec![0.001; stacks * 16 * width];
    let mut l1_bias = vec![0.1; stacks * 16];
    for b in 0..stacks {
        l1_bias[b * 16 + 14] = 0.12;
        l1_bias[b * 16 + 15] = 0.08;
    }
    let l2 = vec![0.01; stacks * 32 * 32];
    let l2_bias = vec![0.1; stacks * 32];
    let output = vec![0.01; stacks * 96];
    let output_bias = vec![0.0; stacks];
    let ctx = Context::new(0).unwrap();
    let runner = sfnn2_runner::Runner::new(
        &ctx,
        batch.layout.batch_size,
        batch.layout.max_active,
        rows,
        width,
        stacks,
        sfnn2_runner::InitialWeights {
            ft: &ft,
            ft_bias: &ft_bias,
            l1: &l1,
            l1_bias: &l1_bias,
            l2: &l2,
            l2_bias: &l2_bias,
            output: &output,
            output_bias: &output_bias,
        },
    )
    .unwrap();
    let mut losses = Vec::new();
    for step in 1..=16 {
        let p = RangerUpdateParams {
            radam: RAdamUpdateParams { step, learning_rate: 0.001, ..Default::default() },
            ..Default::default()
        };
        let b = sfnn2_runner::Batch {
            stm: &batch.stm,
            nstm: &batch.nstm,
            buckets: &batch.buckets,
            targets: &batch.targets,
            entry_weights: &batch.weights,
        };
        losses.push(runner.step(&ctx, b, p, ScalarLossKind::BceWithLogits, 1.0).unwrap().mean);
    }
    eprintln!(
        "SFNN2 real teacher reference: positions={} buckets={:?} loss={:?}",
        batch.layout.batch_size, batch.buckets, losses
    );
    assert!(losses.iter().all(|v| v.is_finite()));
    assert!(losses[15] < losses[0], "repeated batch loss {} -> {}", losses[0], losses[15]);
}
