//! Explicit SFNN2 reference steps. This is not the production trainer.
use super::*;
use bulletou_cuda_cpp::{
    Context, RAdamUpdateParams, RangerUpdateParams, ScalarLossKind, sfnn2_checkpoint, sfnn2_ft, sfnn2_runner,
};
use bulletou_lib::{sfnn2_cursor, sfnn2_file, sfnn2_init, value::SfnnTeacherBatchConfig};
use serde::{Deserialize, Serialize};

#[derive(Parser, Debug, Clone)]
#[command(
    name = "bulletou sfnn2-reference",
    about = "Run SFNN2 reference steps; optional reference checkpoint and resume, no validation"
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
    /// Fresh reference checkpoint path. Existing files are never overwritten.
    #[arg(long)]
    checkpoint_out: Option<PathBuf>,
    /// Fresh nn.bin path; requires a checkpoint so state survives export errors.
    #[arg(long, requires = "checkpoint_out")]
    nn_bin_out: Option<PathBuf>,
    /// Resume a checkpoint created by this reference command with matching input metadata.
    #[arg(long)]
    resume_from: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct FileIdentity {
    path: String,
    size: u64,
    modified_ns: u128,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct ReferenceIdentity {
    version: u32,
    teacher: Vec<FileIdentity>,
    progress_size: u64,
    progress_hash: u64,
    batch_size: usize,
    lr_bits: u32,
    seed: u64,
}

#[derive(Debug, Serialize, Deserialize)]
struct SavedCursor {
    identity: ReferenceIdentity,
    cursor: Vec<u8>,
}

/// Teacher identity uses canonical path, file size, and modification time; it is not a content hash.
fn input_identity(args: &ReferenceArgs) -> Result<ReferenceIdentity, String> {
    let paths = bulletou_lib::teacher_path::expand_teacher(&args.teacher)?;
    let mut teacher = Vec::with_capacity(paths.len());
    for path in paths {
        let canonical = std::fs::canonicalize(&path).map_err(|e| format!("teacher {path}: {e}"))?;
        let metadata = std::fs::metadata(&canonical).map_err(|e| format!("teacher {path}: {e}"))?;
        let modified_ns = metadata
            .modified()
            .map_err(|e| format!("teacher timestamp {path}: {e}"))?
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|e| format!("teacher timestamp {path}: {e}"))?
            .as_nanos();
        teacher.push(FileIdentity {
            path: canonical.to_string_lossy().into_owned(),
            size: metadata.len(),
            modified_ns,
        });
    }
    let bytes = std::fs::read(&args.progress_bin).map_err(|e| format!("progress.bin: {e}"))?;
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &byte in &bytes {
        hash = (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    Ok(ReferenceIdentity {
        version: 1,
        teacher,
        progress_size: bytes.len() as u64,
        progress_hash: hash,
        batch_size: args.batch_size,
        lr_bits: args.lr.to_bits(),
        seed: args.seed,
    })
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
    if args.nn_bin_out.is_some() && (args.checkpoint_out.is_none() || args.nn_bin_out == args.checkpoint_out) {
        return Err("nn.bin output requires a distinct checkpoint path".into());
    }
    for path in [&args.checkpoint_out, &args.nn_bin_out].into_iter().flatten() {
        if path.exists() {
            return Err(format!("output already exists: {}", path.display()));
        }
        let parent = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
        if !parent.is_dir() {
            return Err(format!("output parent directory does not exist: {}", path.display()));
        }
    }
    let identity = if args.checkpoint_out.is_some() || args.resume_from.is_some() {
        Some(input_identity(args)?)
    } else {
        None
    };
    if let Some(id) = identity.as_ref() {
        let probe = SavedCursor { identity: id.clone(), cursor: vec![0; 24] };
        if serde_json::to_vec(&probe).map_err(|e| e.to_string())?.len() > 65_536 {
            return Err("reference input manifest exceeds checkpoint cursor limit".into());
        }
    }
    let mut restored = if let Some(path) = &args.resume_from {
        let state = sfnn2_checkpoint::Checkpoint::load(path)
            .map_err(|e| format!("reference checkpoint {}: {e}", path.display()))?;
        let saved: SavedCursor = serde_json::from_slice(&state.teacher_cursor)
            .map_err(|_| "reference checkpoint lacks compatible input identity; cannot safely resume".to_string())?;
        if Some(&saved.identity) != identity.as_ref() {
            return Err("reference checkpoint teacher, progress.bin, batch size, lr, or seed changed".into());
        }
        let pos = sfnn2_cursor::decode(&saved.cursor).map_err(str::to_owned)?;
        if state.shape.batch != args.batch_size
            || state.shape.rows != sfnn2_file::FT_ROWS + 1629
            || state.shape.width != sfnn2_file::FT_WIDTH
            || state.shape.stacks != sfnn2_file::STACKS
            || state.snapshot.weights.len() != 10
            || state.snapshot.ft_factorizer
                != Some(sfnn2_ft::Factorizer { base: sfnn2_file::FT_ROWS, virtual_rows: 1629, alpha: 1.0 })
        {
            return Err("reference checkpoint architecture or factorizer differs".into());
        }
        Some((state, pos))
    } else {
        None
    };
    let prior_steps = restored.as_ref().map_or(0, |(state, _)| state.optimizer_step);
    prior_steps
        .checked_add(args.steps as u64)
        .filter(|&n| n < u64::MAX)
        .ok_or("SFNN2 reference step count overflow")?;
    let progress = read_sfnn_progress_params_from_progress_bin(&args.progress_bin)?;
    let arch: NnueArch = "SFNN_halfkahm2_1024_16_32_k3k3_progress8".parse()?;
    let config = SfnnTeacherBatchConfig {
        teacher: &args.teacher,
        batch_size: args.batch_size,
        batch_index: usize::try_from(prior_steps).map_err(|_| "reference batch index overflow")?,
        dataloader_resume_pos: restored.as_ref().map(|(_, pos)| *pos),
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
    let mut last_cursor = None;
    let mut last_active = 0;
    for_each_cuda_cpp_sfnn_teacher_batch(CudaCppSfnnFeatureKind::Halfka2hm, &config, args.steps, |sample| {
        last_cursor = sample.dataloader_pos;
        let b = sample.batch;
        last_active = b.layout.max_active;
        if runner.is_none() {
            let fresh_groups;
            let groups = if let Some((state, _)) = restored.as_ref() {
                if state.shape.active != b.layout.max_active || state.shape.batch != b.layout.batch_size {
                    return Err("reference checkpoint batch layout differs from teacher".into());
                }
                &state.snapshot.weights
            } else {
                fresh_groups = sfnn2_init::InitialModel::new(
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
                &fresh_groups
            };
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
            let r = r.with_shared_l1(&ctx, &groups[8], &groups[9]).map_err(|e| e.to_string())?;
            if let Some((state, _)) = restored.take() {
                r.restore(&ctx, &state.snapshot).map_err(|e| e.to_string())?;
            }
            runner = Some(r);
        }
        let p = RangerUpdateParams {
            radam: RAdamUpdateParams {
                step: prior_steps + (losses.len() + 1) as u64,
                learning_rate: args.lr,
                ..Default::default()
            },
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
    if let Some(path) = &args.checkpoint_out {
        if identity.as_ref() != Some(&input_identity(args)?) {
            return Err("teacher or progress.bin changed during reference training; checkpoint not saved".into());
        }
        let cursor = last_cursor.ok_or("teacher format did not supply a checkpoint cursor")?;
        let r = runner.as_ref().ok_or("missing SFNN2 reference runner")?;
        let checkpoint = sfnn2_checkpoint::Checkpoint {
            shape: sfnn2_checkpoint::Shape {
                batch: args.batch_size,
                active: last_active,
                rows: sfnn2_file::FT_ROWS + 1629,
                width: sfnn2_file::FT_WIDTH,
                stacks: sfnn2_file::STACKS,
            },
            // A reference run has no epoch or superbatch schedule; these values are placeholders.
            epoch: 1,
            superbatch: 1,
            optimizer_step: prior_steps + losses.len() as u64,
            teacher_cursor: serde_json::to_vec(&SavedCursor {
                identity: identity.unwrap(),
                cursor: sfnn2_cursor::encode(cursor).map_err(str::to_owned)?.to_vec(),
            })
            .map_err(|e| e.to_string())?,
            snapshot: r.snapshot(&ctx).map_err(|e| e.to_string())?,
        };
        checkpoint.save_new(path).map_err(|e| format!("reference checkpoint {}: {e}", path.display()))?;
        println!("[sfnn2-reference] checkpoint saved: {}", path.display());
        if let Some(nn_path) = &args.nn_bin_out {
            // Saving mid-epoch must not project FT master weights. Project only
            // for export after the resumable state is saved, at the end of this run.
            r.clip_ft(&ctx)
                .map_err(|e| format!("checkpoint saved at {}; FT export clip failed: {e}", path.display()))?;
            let export_weights = r
                .download_weights(&ctx)
                .map_err(|e| format!("checkpoint saved at {}; export readback failed: {e}", path.display()))?;
            export_nn_bin(nn_path, &export_weights)
                .map_err(|e| format!("checkpoint saved at {}; nn.bin export failed: {e}", path.display()))?;
            println!("[sfnn2-reference] nn.bin saved: {}", nn_path.display());
        }
    }
    Ok(ReferenceReport { steps: losses.len(), first_loss: losses[0], last_loss: *losses.last().unwrap() })
}

fn export_nn_bin(path: &Path, groups: &[Vec<f32>]) -> Result<(), String> {
    use std::io::Write;
    if groups.len() != 10 {
        return Err("SFNN2 reference expects FT and L1 factorizers".into());
    }
    let w = sfnn2_file::FloatWeights {
        ft: &groups[0],
        ft_bias: &groups[1],
        l1: &groups[2],
        l1_bias: &groups[3],
        l2: &groups[4],
        l2_bias: &groups[5],
        output: &groups[6],
        output_bias: &groups[7],
    };
    let shared = sfnn2_file::SharedL1 { weights: &groups[8], bias: &groups[9] };
    let network =
        sfnn2_file::Network::from_float_with_factorizers(&w, Some(1.0), Some(&shared)).map_err(|e| e.to_string())?;
    let mut partial_name = path.file_name().ok_or("invalid nn.bin path")?.to_os_string();
    partial_name.push(".partial");
    let partial = path.with_file_name(partial_name);
    let file = std::fs::OpenOptions::new().write(true).create_new(true).open(&partial).map_err(|e| e.to_string())?;
    let result = (|| -> std::io::Result<()> {
        let mut out = std::io::BufWriter::new(file);
        network.write(&mut out)?;
        out.flush()?;
        out.get_ref().sync_all()?;
        drop(out);
        std::fs::hard_link(&partial, path)
    })();
    let cleanup = std::fs::remove_file(&partial);
    result.map_err(|e| e.to_string())?;
    cleanup.map_err(|e| format!("nn.bin saved, but partial cleanup failed: {e}"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn input_identity_detects_file_and_setting_changes() {
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let prefix = format!("bulletou-sfnn2-id-{}-{nonce}", std::process::id());
        let teacher = std::env::temp_dir().join(format!("{prefix}.bin"));
        let progress = std::env::temp_dir().join(format!("{prefix}.progress"));
        std::fs::write(&teacher, b"teacher").unwrap();
        std::fs::write(&progress, b"progress").unwrap();
        let mut args = ReferenceArgs {
            arch: sfnn2_file::ARCH.into(),
            teacher: teacher.to_string_lossy().into_owned(),
            progress_bin: progress.clone(),
            steps: 1,
            batch_size: 16,
            lr: 0.001,
            device: 0,
            seed: 1,
            checkpoint_out: None,
            nn_bin_out: None,
            resume_from: None,
        };
        let before = input_identity(&args).unwrap();
        args.batch_size = 32;
        assert_ne!(before, input_identity(&args).unwrap());
        args.batch_size = 16;
        std::fs::write(&progress, b"progresS").unwrap();
        assert_ne!(before, input_identity(&args).unwrap());
        std::fs::write(&progress, b"progress").unwrap();
        std::fs::write(&teacher, b"changed teacher size").unwrap();
        assert_ne!(before, input_identity(&args).unwrap());
        std::fs::remove_file(teacher).unwrap();
        std::fs::remove_file(progress).unwrap();
    }
    #[test]
    fn rejects_existing_output_before_reading_data() {
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("bulletou-sfnn2-existing-{}-{nonce}.bin", std::process::id()));
        std::fs::write(&path, b"keep").unwrap();
        let args = ReferenceArgs {
            arch: sfnn2_file::ARCH.into(),
            teacher: "missing".into(),
            progress_bin: "missing".into(),
            steps: 1,
            batch_size: 16,
            lr: 0.001,
            device: 0,
            seed: 1,
            checkpoint_out: Some(path.clone()),
            nn_bin_out: None,
            resume_from: None,
        };
        assert!(run(&args).unwrap_err().contains("already exists"));
        assert_eq!(std::fs::read(&path).unwrap(), b"keep");
        std::fs::remove_file(path).unwrap();
    }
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
            checkpoint_out: None,
            nn_bin_out: None,
            resume_from: None,
        };
        let report = run(&args).unwrap();
        assert_eq!(report.steps, 2);
        assert!(report.first_loss.is_finite() && report.last_loss.is_finite());
    }

    #[test]
    #[ignore = "requires real teacher and progress; writes ~1.25 GiB temporary checkpoint"]
    fn actual_reference_saves_checkpoint_and_nn_bin() {
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let stem = format!("bulletou-sfnn2-cli-{}-{nonce}", std::process::id());
        let checkpoint = std::env::temp_dir().join(format!("{stem}.state"));
        let nn_bin = std::env::temp_dir().join(format!("{stem}.nn.bin"));
        let args = ReferenceArgs {
            arch: sfnn2_file::ARCH.into(),
            teacher: std::env::var("BULLETOU_SFNN2_TEACHER").unwrap(),
            progress_bin: std::env::var("BULLETOU_SFNN2_PROGRESS").unwrap().into(),
            steps: 1,
            batch_size: 16,
            lr: 0.001,
            device: 0,
            seed: 1,
            checkpoint_out: Some(checkpoint.clone()),
            nn_bin_out: Some(nn_bin.clone()),
            resume_from: None,
        };
        let report = run(&args).unwrap();
        assert_eq!(report.steps, 1);
        let state = sfnn2_checkpoint::Checkpoint::load(&checkpoint).unwrap();
        assert_eq!(state.optimizer_step, 1);
        let saved: SavedCursor = serde_json::from_slice(&state.teacher_cursor).unwrap();
        let _cursor = sfnn2_cursor::decode(&saved.cursor).unwrap();
        assert_eq!(std::fs::metadata(&nn_bin).unwrap().len(), sfnn2_file::FILE_BYTES as u64);
        let network =
            sfnn2_file::Network::read(std::io::BufReader::new(std::fs::File::open(&nn_bin).unwrap())).unwrap();
        let w = &state.snapshot.weights;
        let ft = w[0][0] + w[0][sfnn2_file::FT_ROWS * sfnn2_file::FT_WIDTH];
        assert_eq!(network.ft_weights[0], sfnn2_file::quantize(ft, 256.0, 127).unwrap() as i8);
        assert_eq!(network.buckets[0].w1[0], sfnn2_file::quantize(w[2][0] + w[8][0], 128.0, 127).unwrap() as i8);
        drop(state);
        drop(network);
        let mut resume_args = args.clone();
        resume_args.resume_from = Some(checkpoint.clone());
        resume_args.checkpoint_out = None;
        resume_args.nn_bin_out = None;
        let resumed = run(&resume_args).unwrap();
        let mut continuous_args = resume_args.clone();
        continuous_args.resume_from = None;
        continuous_args.steps = 2;
        let continuous = run(&continuous_args).unwrap();
        assert!(
            (resumed.first_loss - continuous.last_loss).abs() < 1e-7,
            "resumed {} != continuous {}",
            resumed.first_loss,
            continuous.last_loss
        );
        resume_args.lr = 0.002;
        assert!(run(&resume_args).unwrap_err().contains("changed"));
        std::fs::remove_file(checkpoint).unwrap();
        std::fs::remove_file(nn_bin).unwrap();
    }
}
