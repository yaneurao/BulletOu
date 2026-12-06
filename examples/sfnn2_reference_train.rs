//! Explicit, disposable SFNN2 reference steps. This is not the production trainer.
use super::*;
use bulletou_cuda_cpp::{Context, RAdamUpdateParams, RangerUpdateParams, ScalarLossKind, sfnn2_ft, sfnn2_runner};
use bulletou_lib::{sfnn2_file, sfnn2_init, value::SfnnTeacherBatchConfig};

#[derive(Parser, Debug)]
#[command(
    name = "bulletou sfnn2-reference",
    about = "Run disposable SFNN2 reference training steps; no checkpoint or validation"
)]
pub(super) struct ReferenceArgs {
    #[arg(long)]
    arch: String,
    #[arg(long)]
    teacher: String,
    #[arg(long)]
    progress_bin: PathBuf,
    #[arg(long)]
    steps: usize,
    #[arg(long, default_value_t = 16)]
    batch_size: usize,
    #[arg(long, default_value_t = 0.001)]
    lr: f32,
    #[arg(long, default_value_t = 0)]
    device: i32,
    #[arg(long, default_value_t = 1)]
    seed: u64,
}

#[derive(Debug)]
pub(super) struct ReferenceReport {
    pub steps: usize,
    pub first_loss: f32,
    pub last_loss: f32,
}

pub(super) fn run(args: &ReferenceArgs) -> Result<ReferenceReport, String> {
    if !args.arch.eq_ignore_ascii_case(sfnn2_file::ARCH) {
        return Err(format!("unsupported SFNN2 reference arch: {}", args.arch));
    }
    if args.steps == 0 || args.batch_size == 0 || args.batch_size > 4096 || !args.lr.is_finite() || args.lr <= 0.0 {
        return Err(
            "steps and batch-size must be positive (batch-size <= 4096), and lr must be finite and positive".into()
        );
    }
    let progress = read_sfnn_progress_params_from_progress_bin(&args.progress_bin)?;
    let arch: NnueArch = "SFNN_halfkahm2_1024_16_32_k3k3_progress8".parse()?;
    let config = SfnnTeacherBatchConfig {
        teacher: &args.teacher,
        batch_size: args.batch_size,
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
        hard_progress_params: Some(progress),
        score_drop_abs: None,
        teacher_shuffle_buffer_batches: 0,
        teacher_shuffle_seed: args.seed,
        profile_prepare: false,
    };
    let ctx = Context::new(args.device).map_err(|e| e.to_string())?;
    let mut runner: Option<sfnn2_runner::Runner> = None;
    let mut losses = Vec::new();
    for_each_cuda_cpp_sfnn_teacher_batch(CudaCppSfnnFeatureKind::Halfka2hm, &config, args.steps, |sample| {
        let b = sample.batch;
        if runner.is_none() {
            let groups = sfnn2_init::InitialModel::new(
                sfnn2_init::Shape {
                    physical_rows: sfnn2_file::FT_ROWS,
                    virtual_rows: 1629,
                    width: sfnn2_file::FT_WIDTH,
                    stacks: sfnn2_file::STACKS,
                    shared_l1: true,
                },
                args.seed,
            )
            .map_err(str::to_owned)?
            .groups;
            let init = sfnn2_runner::InitialWeights {
                ft: &groups[0],
                ft_bias: &groups[1],
                l1: &groups[2],
                l1_bias: &groups[3],
                l2: &groups[4],
                l2_bias: &groups[5],
                output: &groups[6],
                output_bias: &groups[7],
            };
            let r = sfnn2_runner::Runner::new_with_factorizer(
                &ctx,
                b.layout.batch_size,
                b.layout.max_active,
                sfnn2_file::FT_ROWS + 1629,
                sfnn2_file::FT_WIDTH,
                sfnn2_file::STACKS,
                init,
                Some(sfnn2_ft::Factorizer { base: sfnn2_file::FT_ROWS, virtual_rows: 1629, alpha: 1.0 }),
            )
            .map_err(|e| e.to_string())?;
            runner = Some(r.with_shared_l1(&ctx, &groups[8], &groups[9]).map_err(|e| e.to_string())?);
        }
        let p = RangerUpdateParams {
            radam: RAdamUpdateParams { step: (losses.len() + 1) as u64, learning_rate: args.lr, ..Default::default() },
            lookahead_period: u64::MAX,
            ..Default::default()
        };
        let host = sfnn2_runner::Batch {
            stm: &b.stm,
            nstm: &b.nstm,
            buckets: &b.buckets,
            targets: &b.targets,
            entry_weights: &b.weights,
        };
        let loss = runner
            .as_ref()
            .unwrap()
            .step_with_qat(&ctx, host, p, ScalarLossKind::BceWithLogits, 1.0, true)
            .map_err(|e| e.to_string())?
            .mean;
        if !loss.is_finite() {
            return Err("non-finite SFNN2 reference loss".into());
        }
        losses.push(loss);
        println!("[sfnn2-reference] step {}/{} loss={loss:.8}", losses.len(), args.steps);
        Ok(())
    })?;
    if losses.len() != args.steps {
        return Err(format!("teacher produced {} of {} requested steps", losses.len(), args.steps));
    }
    Ok(ReferenceReport { steps: losses.len(), first_loss: losses[0], last_loss: *losses.last().unwrap() })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_other_arch_before_opening_teacher() {
        let args = ReferenceArgs::parse_from([
            "reference",
            "--arch",
            "SFNN_halfkahm2_1024_16_32_k3k3_progress8",
            "--teacher",
            "missing",
            "--progress-bin",
            "missing",
            "--steps",
            "1",
        ]);
        assert!(run(&args).unwrap_err().contains("unsupported SFNN2"));
    }
    #[test]
    #[ignore = "requires BULLETOU_SFNN2_TEACHER and BULLETOU_SFNN2_PROGRESS"]
    fn actual_teacher_runs_two_distinct_reference_batches() {
        let args = ReferenceArgs {
            arch: sfnn2_file::ARCH.into(),
            teacher: std::env::var("BULLETOU_SFNN2_TEACHER").unwrap(),
            progress_bin: std::env::var("BULLETOU_SFNN2_PROGRESS").unwrap().into(),
            steps: 2,
            batch_size: 16,
            lr: 0.001,
            device: 0,
            seed: 1,
        };
        let report = run(&args).unwrap();
        assert_eq!(report.steps, 2);
        assert!(report.first_loss.is_finite() && report.last_loss.is_finite());
    }
}
