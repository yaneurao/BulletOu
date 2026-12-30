//! Read-only teacher integration test for the isolated SFNN2 reference runner.
use super::*;

#[test]
#[ignore = "requires BULLETOU_SFNN2_TEACHER and BULLETOU_SFNN2_PROGRESS; allocates ~1.3 GiB GPU memory"]
fn actual_halfkahm2_teacher_and_progress_train_reference() {
    train_actual_teacher(false, false, false);
}

#[test]
#[ignore = "requires BULLETOU_SFNN2_TEACHER and BULLETOU_SFNN2_PROGRESS; allocates ~1.3 GiB GPU memory"]
fn actual_halfkahm2_teacher_and_progress_train_qat_reference() {
    train_actual_teacher(true, false, false);
}

#[test]
#[ignore = "requires BULLETOU_SFNN2_TEACHER and BULLETOU_SFNN2_PROGRESS; allocates ~1.3 GiB GPU memory"]
fn actual_halfkahm2_teacher_train_factorized_qat_reference() {
    train_actual_teacher(true, true, false);
}

#[test]
#[ignore = "requires BULLETOU_SFNN2_TEACHER and BULLETOU_SFNN2_PROGRESS; writes ~1.25 GiB temporary checkpoint"]
fn actual_teacher_stockfish_style_initialization_reference() {
    train_actual_teacher(true, true, true);
}

#[test]
#[ignore = "requires BULLETOU_SFNN2_TEACHER and BULLETOU_SFNN2_PROGRESS"]
fn actual_teacher_cursor_resumes_same_next_batch() {
    use bulletou_lib::{sfnn2_cursor, value::SfnnTeacherBatchConfig};
    let teacher = std::env::var("BULLETOU_SFNN2_TEACHER").unwrap();
    let progress = std::env::var("BULLETOU_SFNN2_PROGRESS").unwrap();
    let arch: NnueArch = "SFNN_FT8_halfkahm2_1024_16_32_k3k3_progress8".parse().unwrap();
    let params = read_sfnn_progress_params_from_progress_bin(Path::new(&progress)).unwrap();
    let config = SfnnTeacherBatchConfig {
        skip_in_check: false,
        refill_score_drop_abs: None,
        teacher: &teacher,
        batch_size: 16,
        batch_index: 0,
        dataloader_resume_pos: None,
        layerstack_bucket: arch.layerstack.unwrap().bucket_kind(),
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
        profile_prepare: false, compact_sparse: false,
    };
    let mut sequential = Vec::new();
    for_each_cuda_cpp_sfnn_teacher_batch(CudaCppSfnnFeatureKind::Halfka2hm, &config, 2, |b| {
        sequential.push(b);
        Ok(())
    })
    .unwrap();
    assert_eq!(sequential.len(), 2);
    let cursor = sequential[0].dataloader_pos.expect("teacher must provide a resumable position");
    let bytes = sfnn2_cursor::encode(cursor).unwrap();
    use bulletou_cuda_cpp::{Context, sfnn2_checkpoint, sfnn2_runner};
    let ctx = Context::new(0).unwrap();
    let runner = sfnn2_runner::Runner::new(
        &ctx,
        1,
        1,
        1,
        2,
        1,
        sfnn2_runner::InitialWeights {
            ft: &[0.0; 2],
            ft_bias: &[0.0; 2],
            l1: &[0.0; 32],
            l1_bias: &[0.0; 16],
            l2: &[0.0; 1024],
            l2_bias: &[0.0; 32],
            output: &[0.0; 96],
            output_bias: &[0.0],
        },
    )
    .unwrap();
    let checkpoint = sfnn2_checkpoint::Checkpoint {
        shape: sfnn2_checkpoint::Shape { batch: 1, active: 1, rows: 1, width: 2, stacks: 1 },
        epoch: 1,
        superbatch: 1,
        optimizer_step: 1,
        teacher_cursor: bytes.to_vec(),
        snapshot: runner.snapshot(&ctx).unwrap(),
    };
    let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let path = std::env::temp_dir().join(format!("bulletou-sfnn2-cursor-{}-{nonce}.bin", std::process::id()));
    checkpoint.save_new(&path).unwrap();
    let restored = sfnn2_checkpoint::Checkpoint::load(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    assert_eq!(restored, checkpoint);
    let mut resumed_config = config.clone();
    resumed_config.batch_index = 1;
    resumed_config.dataloader_resume_pos = Some(sfnn2_cursor::decode(&restored.teacher_cursor).unwrap());
    let mut resumed = None;
    for_each_cuda_cpp_sfnn_teacher_batch(CudaCppSfnnFeatureKind::Halfka2hm, &resumed_config, 1, |b| {
        resumed = Some(b);
        Ok(())
    })
    .unwrap();
    let resumed = resumed.unwrap();
    let expected = &sequential[1];
    assert_eq!(resumed.dataloader_pos, expected.dataloader_pos);
    assert_eq!(resumed.batch.stm, expected.batch.stm);
    assert_eq!(resumed.batch.nstm, expected.batch.nstm);
    assert_eq!(resumed.batch.buckets, expected.batch.buckets);
    assert_eq!(resumed.batch.targets, expected.batch.targets);
    assert_eq!(resumed.batch.weights, expected.batch.weights);
    eprintln!("SFNNv20 teacher cursor {cursor:?}: resumed next batch matches");
}

fn train_actual_teacher(qat: bool, factorized: bool, stockfish_init: bool) {
    use bulletou_cuda_cpp::{Context, RAdamUpdateParams, RangerUpdateParams, ScalarLossKind, sfnn2_ft, sfnn2_runner};
    use bulletou_lib::value::SfnnTeacherBatchConfig;
    let teacher = std::env::var("BULLETOU_SFNN2_TEACHER").expect("BULLETOU_SFNN2_TEACHER");
    let progress = std::env::var("BULLETOU_SFNN2_PROGRESS").expect("BULLETOU_SFNN2_PROGRESS");
    let arch: NnueArch = "SFNN_FT8_halfkahm2_1024_16_32_k3k3_progress8".parse().unwrap();
    let layerstack = arch.layerstack.unwrap();
    assert_eq!(layerstack.num_stacks(), 72);
    let params = read_sfnn_progress_params_from_progress_bin(Path::new(&progress)).unwrap();
    let config = SfnnTeacherBatchConfig {
        skip_in_check: false,
        refill_score_drop_abs: None,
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
        profile_prepare: false, compact_sparse: false,
    };
    let mut data = Vec::new();
    for_each_cuda_cpp_sfnn_teacher_batch(CudaCppSfnnFeatureKind::Halfka2hm, &config, 2, |b| {
        data.push(b);
        Ok(())
    })
    .unwrap();
    assert_eq!(data.len(), 2);
    let next = data.pop().unwrap();
    let first = data.pop().unwrap();
    let batch = first.batch;
    assert!(batch.buckets.iter().all(|&b| (0..72).contains(&b)));
    assert!(batch.stm.iter().any(|&i| i >= 0) && batch.nstm.iter().any(|&i| i >= 0));
    let width = 1024;
    let rows = 73_305 + if factorized { 1629 } else { 0 };
    let stacks = 72;
    let mut groups = if stockfish_init {
        bulletou_lib::sfnn2_init::InitialModel::new(
            bulletou_lib::sfnn2_init::Shape {
                physical_rows: 73_305,
                virtual_rows: if factorized { 1629 } else { 0 },
                width,
                stacks,
                shared_l1: factorized,
            },
            1,
        )
        .unwrap()
        .groups
    } else {
        let mut l1_bias = vec![0.1; stacks * 16];
        for b in 0..stacks {
            l1_bias[b * 16 + 14] = 0.12;
            l1_bias[b * 16 + 15] = 0.08;
        }
        let mut groups = vec![
            vec![if qat { 0.005 } else { 0.0005 }; rows * width],
            vec![0.1; width],
            vec![if qat { 0.008 } else { 0.001 }; stacks * 16 * width],
            l1_bias,
            vec![0.01; stacks * 32 * 32],
            vec![0.1; stacks * 32],
            vec![0.01; stacks * 96],
            vec![0.0; stacks],
        ];
        if factorized {
            groups.push(vec![0.001; 16 * width]);
            groups.push(vec![0.01; 16]);
        }
        groups
    };
    let ctx = Context::new(0).unwrap();
    let runner = sfnn2_runner::Runner::new_with_factorizer(
        &ctx,
        batch.layout.batch_size,
        batch.layout.max_active,
        rows,
        width,
        stacks,
        sfnn2_runner::InitialWeights {
            ft: &groups[0],
            ft_bias: &groups[1],
            l1: &groups[2],
            l1_bias: &groups[3],
            l2: &groups[4],
            l2_bias: &groups[5],
            output: &groups[6],
            output_bias: &groups[7],
        },
        factorized.then_some(sfnn2_ft::Factorizer { base: 73_305, virtual_rows: 1629, alpha: 1.0 }),
    )
    .unwrap();
    let runner = if factorized { runner.with_shared_l1(&ctx, &groups[8], &groups[9]).unwrap() } else { runner };
    groups.clear();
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
        losses.push(runner.step_with_qat(&ctx, b, p, ScalarLossKind::BceWithLogits, 1.0, qat).unwrap().mean);
    }
    eprintln!(
        "SFNNv20 real teacher reference: qat={} factorized={} positions={} buckets={:?} loss={:?}",
        qat, factorized, batch.layout.batch_size, batch.buckets, losses
    );
    assert!(losses.iter().all(|v| v.is_finite()));
    assert!(losses[15] < losses[0], "repeated batch loss {} -> {}", losses[0], losses[15]);
    if factorized {
        use bulletou_cuda_cpp::sfnn2_checkpoint::{Checkpoint, Shape};
        let cursor = first.dataloader_pos.expect("teacher cursor");
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("bulletou-sfnn2-full-resume-{}-{nonce}.bin", std::process::id()));
        let checkpoint = Checkpoint {
            shape: Shape { batch: batch.layout.batch_size, active: batch.layout.max_active, rows, width, stacks },
            epoch: 1,
            superbatch: 1,
            optimizer_step: 16,
            teacher_cursor: bulletou_lib::sfnn2_cursor::encode(cursor).unwrap().to_vec(),
            snapshot: runner.snapshot(&ctx).unwrap(),
        };
        checkpoint.save_new(&path).unwrap();
        drop(checkpoint);
        let p = RangerUpdateParams {
            radam: RAdamUpdateParams { step: 17, learning_rate: 0.001, ..Default::default() },
            ..Default::default()
        };
        fn as_batch(b: &bulletou_lib::value::FastBatchHost) -> sfnn2_runner::Batch<'_> {
            sfnn2_runner::Batch {
                stm: &b.stm,
                nstm: &b.nstm,
                buckets: &b.buckets,
                targets: &b.targets,
                entry_weights: &b.weights,
            }
        }
        let uninterrupted =
            runner.step_with_qat(&ctx, as_batch(&next.batch), p, ScalarLossKind::BceWithLogits, 1.0, true).unwrap();
        let expected = runner.forward(&ctx, as_batch(&next.batch), true).unwrap();
        let restored = Checkpoint::load(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        runner.restore(&ctx, &restored.snapshot).unwrap();
        let mut resume_config = config.clone();
        resume_config.batch_index = 1;
        resume_config.dataloader_resume_pos =
            Some(bulletou_lib::sfnn2_cursor::decode(&restored.teacher_cursor).unwrap());
        drop(restored);
        let mut resumed_batch = None;
        for_each_cuda_cpp_sfnn_teacher_batch(CudaCppSfnnFeatureKind::Halfka2hm, &resume_config, 1, |b| {
            resumed_batch = Some(b.batch);
            Ok(())
        })
        .unwrap();
        let resumed_batch = resumed_batch.unwrap();
        assert_eq!(resumed_batch.stm, next.batch.stm);
        assert_eq!(resumed_batch.nstm, next.batch.nstm);
        assert_eq!(resumed_batch.buckets, next.batch.buckets);
        assert_eq!(resumed_batch.targets, next.batch.targets);
        let resumed =
            runner.step_with_qat(&ctx, as_batch(&resumed_batch), p, ScalarLossKind::BceWithLogits, 1.0, true).unwrap();
        assert!((uninterrupted.mean - resumed.mean).abs() < 1e-7);
        let got = runner.forward(&ctx, as_batch(&resumed_batch), true).unwrap();
        assert_eq!(got, expected);
        eprintln!("SFNNv20 full reference checkpoint: next teacher batch and output match after resume");
    }
    if qat {
        use bulletou_lib::{sfnn2_file, sfnn2_reference};
        runner.clip_ft(&ctx).unwrap();
        let b = sfnn2_runner::Batch {
            stm: &batch.stm,
            nstm: &batch.nstm,
            buckets: &batch.buckets,
            targets: &batch.targets,
            entry_weights: &batch.weights,
        };
        let gpu = runner.forward(&ctx, b, true).unwrap();
        let w = runner.download_weights(&ctx).unwrap();
        let float_weights = sfnn2_file::FloatWeights {
            ft: &w[0],
            ft_bias: &w[1],
            l1: &w[2],
            l1_bias: &w[3],
            l2: &w[4],
            l2_bias: &w[5],
            output: &w[6],
            output_bias: &w[7],
        };
        let net = if factorized {
            let shared = sfnn2_file::SharedL1 { weights: &w[8], bias: &w[9] };
            sfnn2_file::Network::from_float_with_factorizers(&float_weights, Some(1.0), Some(&shared))
        } else {
            sfnn2_file::Network::from_float(&float_weights)
        }
        .unwrap();
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("bulletou-sfnn2-export-{}-{nonce}.bin", std::process::id()));
        let file = std::fs::OpenOptions::new().write(true).create_new(true).open(&path).unwrap();
        let mut output = std::io::BufWriter::new(file);
        net.write(&mut output).unwrap();
        use std::io::Write;
        output.flush().unwrap();
        drop(output);
        drop(net);
        let net = sfnn2_file::Network::read(std::io::BufReader::new(std::fs::File::open(&path).unwrap())).unwrap();
        std::fs::remove_file(path).unwrap();
        for (i, &gpu_output) in gpu.iter().enumerate() {
            let start = i * batch.layout.max_active;
            let end = start + batch.layout.max_active;
            let active =
                |x: &[i32]| x[start..end].iter().copied().filter(|&v| v >= 0).map(|v| v as usize).collect::<Vec<_>>();
            let stm = sfnn2_reference::integer_ft(width, &net.ft_weights, &net.ft_bias, &active(&batch.stm)).unwrap();
            let nstm = sfnn2_reference::integer_ft(width, &net.ft_weights, &net.ft_bias, &active(&batch.nstm)).unwrap();
            let input = [stm, nstm].concat();
            let bucket = &net.buckets[batch.buckets[i] as usize];
            let raw = sfnn2_reference::integer_forward(
                &input, 16, 32, &bucket.w1, &bucket.b1, &bucket.w2, &bucket.b2, &bucket.w3, bucket.b3,
            )
            .unwrap();
            assert_eq!(gpu_output, raw as f32 / 16384.0, "teacher sample {i}");
        }
    }
}

#[test]
fn qat_dense_matches_independent_integer_reference_for_multiple_buckets() {
    use bulletou_cuda_cpp::{Context, F32Buffer, I32Buffer, sfnn2_dense};
    use bulletou_lib::sfnn2_reference::integer_forward;
    let ctx = Context::new(0).unwrap();
    let mut seed = 93271u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    let batch = 24usize;
    let inputs = 16usize;
    let stacks = 3usize;
    let x: Vec<u8> = (0..batch * inputs).map(|_| (next() % 128) as u8).collect();
    let buckets: Vec<i32> = (0..batch).map(|i| (i % stacks) as i32).collect();
    let mut weights = |n: usize| -> Vec<i8> { (0..n).map(|_| (next() % 41) as i8 - 20).collect() };
    let w1 = weights(stacks * 16 * inputs);
    let w2 = weights(stacks * 32 * 32);
    let w3 = weights(stacks * 96);
    let b1: Vec<i32> = (0..stacks * 16).map(|_| (next() % 4000) as i32 - 1000).collect();
    let b2: Vec<i32> = (0..stacks * 32).map(|_| (next() % 3000) as i32 - 1000).collect();
    let b3: Vec<i32> = (0..stacks).map(|_| (next() % 3000) as i32 - 1000).collect();
    let f = |v: &[f32]| F32Buffer::from_host(&ctx, v).unwrap();
    let xf = f(&x.iter().map(|&v| f32::from(v) / 128.0).collect::<Vec<_>>());
    let bkt = I32Buffer::from_host(&ctx, &buckets).unwrap();
    let cvt = |v: &[i8], scale: f32| v.iter().map(|&a| f32::from(a) / scale).collect::<Vec<_>>();
    let bias = |v: &[i32], scale: f32| v.iter().map(|&a| a as f32 / scale).collect::<Vec<_>>();
    let a = f(&cvt(&w1, 128.0));
    let b = f(&bias(&b1, 16384.0));
    let c = f(&cvt(&w2, 64.0));
    let d = f(&bias(&b2, 8192.0));
    let e = f(&cvt(&w3, 128.0));
    let g = f(&bias(&b3, 16384.0));
    let out = F32Buffer::new(&ctx, batch).unwrap();
    sfnn2_dense::forward_backward_mode(
        &ctx,
        &xf,
        &bkt,
        sfnn2_dense::Weights { w1: &a, b1: &b, w2: &c, b2: &d, w3: &e, b3: &g },
        &out,
        None,
        batch,
        inputs,
        stacks,
        true,
    )
    .unwrap();
    let got = out.download(&ctx).unwrap();
    for i in 0..batch {
        let k = buckets[i] as usize;
        let expected = integer_forward(
            &x[i * inputs..(i + 1) * inputs],
            16,
            32,
            &w1[k * 16 * inputs..(k + 1) * 16 * inputs],
            &b1[k * 16..(k + 1) * 16],
            &w2[k * 1024..(k + 1) * 1024],
            &b2[k * 32..(k + 1) * 32],
            &w3[k * 96..(k + 1) * 96],
            b3[k],
        )
        .unwrap();
        assert_eq!(got[i], expected as f32 / 16384.0, "sample {i} bucket {k}");
    }
}
