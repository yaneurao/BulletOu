//! SFNNv20 training runner initialization and checkpoint restoration.

pub mod checkpoint_resume;
pub mod checkpoint_load;
use bulletou_cuda_cpp::{Context, sfnn2_checkpoint, sfnn2_ft, sfnn2_runner};
use bulletou_lib::{sfnn2_file, sfnn2_init};
use bulletou_sfnn_arch::ReferenceArch;

/// Construct the same runner for a fresh run or a scheduled resume.
pub fn make_sfnn2_runner(
    ctx: &Context, arch: ReferenceArch, batch: usize, active: usize, seed: u64,
    state: Option<&sfnn2_checkpoint::Checkpoint>, pair: bool,
) -> Result<sfnn2_runner::Runner, String> {
    let factorizer = sfnn2_ft::Factorizer { base: arch.rows(), virtual_rows: 1629, alpha: 1.0 };
    let fresh;
    let groups = if let Some(state) = state {
        if state.shape.batch != batch || state.shape.active != active
            || state.shape.rows != arch.rows() + 1629 || state.shape.width != arch.width()
            || state.shape.stacks != arch.stacks() || state.snapshot.weights.len() != if pair { 12 } else { 10 }
            || state.snapshot.ft_factorizer != Some(factorizer)
        {
            return Err("SFNNv20 checkpoint architecture, factorizer or batch layout differs".into());
        }
        &state.snapshot.weights
    } else {
        let mut initial = sfnn2_init::InitialModel::new(sfnn2_init::Shape {
            physical_rows: arch.rows(), virtual_rows: 1629, width: arch.width(),
            stacks: arch.stacks(), shared_l1: true,
        }, seed).map_err(str::to_owned)?.groups;
        if pair {
            let axes = arch.pair_axes()?;
            initial.push(vec![0.0; axes * 16 * arch.width()]);
            initial.push(vec![0.0; axes * 16]);
        }
        fresh = initial;
        &fresh
    };
    let init = sfnn2_runner::InitialWeights {
        ft: &groups[0], ft_bias: &groups[1], l1: &groups[2], l1_bias: &groups[3],
        l2: &groups[4], l2_bias: &groups[5], output: &groups[6], output_bias: &groups[7],
    };
    let mut runner = sfnn2_runner::Runner::new_with_factorizer(ctx, batch, active, arch.rows() + 1629,
        arch.width(), arch.stacks(), init, Some(factorizer)).map_err(|e| e.to_string())?
        .with_shared_l1(ctx, &groups[8], &groups[9]).map_err(|e| e.to_string())?;
    if pair { runner = runner.with_pair_l1(ctx, &groups[10], &groups[11]).map_err(|e| e.to_string())?; }
    if let Some(state) = state {
        runner.restore(ctx, &state.snapshot).map_err(|e| e.to_string())?;
    }
    Ok(runner)
}

/// Build a compact Threat runner from a fresh initialization or a validated
/// packed checkpoint.
pub fn make_sfnn2_packed_runner(
    ctx: &Context, arch: ReferenceArch, batch: usize, active: usize, seed: u64,
    threat_width: usize, threat_factorizer: bool, threat_square_factorize: bool, pair: bool,
    state: Option<&bulletou_cuda_cpp::sfnn2_packed_checkpoint::PackedCheckpoint>,
) -> Result<sfnn2_runner::Runner, String> {
    use bulletou_cuda_cpp::sfnn2_threat::PackedFtShape;
    use bulletou_lib::sfnn2_threat::PackedLayout;
    if !arch.is_cyf() { return Err("partial Threat requires a CYF ThreatFull architecture".into()); }
    let piece_rows = sfnn2_file::FT_ROWS;
    let ek_rows = arch.ek_rows();
    let layout = PackedLayout::new(arch.width(), threat_width, piece_rows, ek_rows, 1629, threat_factorizer)
        .map_err(str::to_owned)?;
    let shape = PackedFtShape { batch, active, width: arch.width(), threat_width, piece_rows, ek_rows,
        shared_piece_rows: 1629, threat_factorizer, threat_square_factorize, fake_quant: false };
    let initial;
    let groups = if let Some(state) = state {
        if state.dense.shape.batch != batch || state.dense.shape.active != active ||
            state.dense.shape.width != arch.width() || state.dense.shape.stacks != arch.stacks() ||
            state.dense.snapshot.weights.len() != if pair { 12 } else { 10 } {
            return Err("packed Threat checkpoint architecture or L1 factorizer differs".into());
        }
        let mut expected = shape; expected.fake_quant = state.ft.shape.fake_quant;
        if state.ft.shape != expected { return Err("packed Threat checkpoint FT layout differs".into()); }
        &state.dense.snapshot.weights
    } else {
        let mut model = sfnn2_init::InitialModel::new_with_partial_threat_h2(sfnn2_init::Shape {
            physical_rows: arch.rows(), virtual_rows: 1629, width: arch.width(),
            stacks: arch.stacks(), shared_l1: true,
        }, layout, seed, arch.h2()).map_err(str::to_owned)?;
        if threat_square_factorize { model.groups[0].resize(layout.elements + 55584 * threat_width, 0.0); }
        if pair {
            let axes = arch.pair_axes()?;
            model.groups.push(vec![0.0; axes * 16 * arch.width()]);
            model.groups.push(vec![0.0; axes * 16]);
        }
        initial = model.groups;
        &initial
    };
    let (ft, bias) = state.map_or((&groups[0][..], &groups[1][..]), |s| (&s.ft.weights[..], &s.ft.bias[..]));
    let init = sfnn2_runner::InitialWeights { ft: &[], ft_bias: &[], l1: &groups[2], l1_bias: &groups[3],
        l2: &groups[4], l2_bias: &groups[5], output: &groups[6], output_bias: &groups[7] };
    let mut runner = sfnn2_runner::Runner::new_with_packed_threat(ctx, shape, arch.stacks(), ft, bias, init)
        .map_err(|e| e.to_string())?.with_shared_l1(ctx, &groups[8], &groups[9]).map_err(|e| e.to_string())?;
    if pair { runner = runner.with_pair_l1(ctx, &groups[10], &groups[11]).map_err(|e| e.to_string())?; }
    if let Some(state) = state { runner.restore_packed_checkpoint(ctx, state).map_err(|e| e.to_string())?; }
    Ok(runner)
}


use bulletou_lib::game::inputs::{ShogiHalfKaHm1, ShogiHalfKaHm2, ShogiHalfKaHm2Cyf, ShogiHalfKaHm2CyfOptions, ShogiHalfKa2, ShogiKa2};
use bulletou_sfnn_arch::CudaCppSfnnFeatureKind;

// Compile the loader once per input type. Only the callback once per batch
// is dynamically dispatched; feature extraction stays statically dispatched.
pub fn dispatch_sfnn_teacher_batches(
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


use std::path::{Path, PathBuf};
use clap::Parser;
use serde::{Serialize, Deserialize};
use bulletou_lib::sfnn2_cursor;

#[derive(Parser, Debug, Clone)]
#[command(
    name = "bulletou sfnn2-reference",
    about = "Run SFNNv20 reference steps with optional validation and reference checkpoint"
)]
pub struct ReferenceArgs {
    #[arg(long)]
    pub arch: String,
    #[arg(long)]
    pub teacher: String,
    #[arg(long)]
    pub progress_bin: PathBuf,
    #[arg(long)]
    pub steps: usize,
    #[arg(long, default_value_t = 16)]
    pub batch_size: usize,
    #[arg(long, default_value_t = 0.001)]
    pub lr: f32,
    #[arg(long, default_value_t = 0)]
    pub device: i32,
    #[arg(long, default_value_t = 1)]
    pub seed: u64,
    /// Exclude teacher positions whose absolute score reaches this value; 0 disables filtering.
    #[arg(long, default_value_t = 0)]
    pub score_drop_abs: u16,
    /// Independent validation score filter. Zero disables it.
    #[arg(long, default_value_t = 0)]
    pub validation_score_drop_abs: u16,
    /// Fresh reference checkpoint path. Existing files are never overwritten.
    #[arg(long)]
    pub checkpoint_out: Option<PathBuf>,
    /// Fresh nn.bin path; requires a checkpoint so state survives export errors.
    #[arg(long, requires = "checkpoint_out")]
    pub nn_bin_out: Option<PathBuf>,
    /// Resume a checkpoint created by this reference command with matching input metadata.
    #[arg(long)]
    pub resume_from: Option<PathBuf>,
    /// Fixed validation teacher, sampled sequentially from its beginning.
    #[arg(long)]
    pub test_teacher: Option<String>,
    /// Maximum validation positions from the fixed prefix.
    #[arg(long, default_value_t = 1024)]
    pub test_positions: usize,
    /// Validate every N optimizer steps, plus the final step; 0 means final only.
    #[arg(long, default_value_t = 0)]
    pub validation_every: u64,
    /// Save a new reference checkpoint every N optimizer steps; 0 disables periodic saves.
    #[arg(long, default_value_t = 0)]
    pub checkpoint_every: u64,
    /// Existing directory for periodic reference checkpoints.
    #[arg(long)]
    pub checkpoint_dir: Option<PathBuf>,
    /// Report changes in a sample of active FT rows and dense weights.
    #[arg(long)]
    pub trace_updates: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FileIdentity {
    pub path: String,
    pub size: u64,
    pub modified_ns: u128,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ReferenceIdentity {
    pub version: u32,
    pub teacher: Vec<FileIdentity>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub parallel_group_sizes: Vec<usize>,
    pub progress_size: u64,
    pub progress_hash: u64,
    pub batch_size: usize,
    pub lr_bits: u32,
    pub seed: u64,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub score_drop_abs: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arch: Option<String>,
}

fn is_zero_u16(value: &u16) -> bool { *value == 0 }

#[derive(Debug, Serialize, Deserialize)]
pub struct SavedCursor {
    pub identity: ReferenceIdentity,
    pub cursor: Vec<u8>,
}

// JSON encodes the cursor as decimal bytes. Reserve for three digits per
// variable byte, even when the initial position would fit in a single digit.
pub fn check_checkpoint_cursor_size(identity: &ReferenceIdentity) -> Result<(), String> {
    let cursor = sfnn2_cursor::encode(bulletou_lib::value::TeacherDataloaderPos {
        byte_offset: u64::MAX, plies: usize::MAX,
    }).map_err(str::to_owned)?;
    let probe = SavedCursor { identity: identity.clone(), cursor: cursor.to_vec() };
    let bytes = serde_json::to_vec(&probe).map_err(|e| e.to_string())?.len();
    if bytes > sfnn2_checkpoint::MAX_CURSOR {
        return Err(format!("SFNNv20 teacher manifest for {} files requires up to {bytes} bytes, checkpoint limit is {} bytes",
            identity.teacher.len(), sfnn2_checkpoint::MAX_CURSOR));
    }
    Ok(())
}

/// Teacher identity uses canonical path, file size, and modification time; it is not a content hash.
pub fn input_identity(args: &ReferenceArgs) -> Result<ReferenceIdentity, String> {
    let groups = bulletou_lib::teacher_path::teacher_groups(&args.teacher)?;
    let parallel_group_sizes = if groups.len() > 1 { groups.iter().map(Vec::len).collect() } else { Vec::new() };
    let paths: Vec<_> = groups.into_iter().flatten().collect();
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
    let (progress_size, progress_hash) = progress_fingerprint(&args.progress_bin)?;
    Ok(ReferenceIdentity {
        version: 1,
        teacher,
        parallel_group_sizes,
        progress_size,
        progress_hash,
        batch_size: args.batch_size,
        lr_bits: args.lr.to_bits(),
        seed: args.seed,
        score_drop_abs: args.score_drop_abs,
        // Keep the checkpoint identity spelling stable across the public arch rename.
        arch: match ReferenceArch::parse(&args.arch)? {
            ReferenceArch::Halfka => None,
            arch => Some(arch.name().replacen("SFNNV20_", "SFNN2_", 1)),
        },
    })
}

pub fn progress_fingerprint(path: &Path) -> Result<(u64, u64), String> {
    if path.as_os_str().is_empty() { return Ok((0, 0)); }
    let bytes = std::fs::read(path).map_err(|e| format!("progress.bin {}: {e}", path.display()))?;
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &byte in &bytes {
        hash = (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    Ok((bytes.len() as u64, hash))
}


pub fn save_reference_checkpoint(
    args: &ReferenceArgs,
    reference_arch: ReferenceArch,
    identity: &ReferenceIdentity,
    runner: &sfnn2_runner::Runner,
    ctx: &Context,
    active: usize,
    cursor: bulletou_lib::value::TeacherDataloaderPos,
    step: u64,
    path: &Path,
) -> Result<(), String> {
    let checkpoint = make_checkpoint(args, reference_arch, identity, runner, ctx, active, cursor, 1, 1, step)?;
    checkpoint.save_new(path).map_err(|e| format!("reference checkpoint {}: {e}", path.display()))?;
    println!("[sfnn2-reference] step {step} checkpoint saved: {}", path.display());
    Ok(())
}

pub fn make_checkpoint(
    args: &ReferenceArgs, reference_arch: ReferenceArch, identity: &ReferenceIdentity,
    runner: &sfnn2_runner::Runner, ctx: &Context, active: usize,
    cursor: bulletou_lib::value::TeacherDataloaderPos, epoch: u64, superbatch: u64, step: u64,
) -> Result<sfnn2_checkpoint::Checkpoint, String> {
    if *identity != input_identity(args)? {
        return Err("teacher or progress.bin changed during reference training; checkpoint not saved".into());
    }
    Ok(sfnn2_checkpoint::Checkpoint {
        shape: sfnn2_checkpoint::Shape {
            batch: args.batch_size,
            active,
            rows: reference_arch.rows() + 1629,
            width: reference_arch.width(),
            stacks: reference_arch.stacks(),
        },
        epoch,
        superbatch,
        optimizer_step: step,
        teacher_cursor: serde_json::to_vec(&SavedCursor {
            identity: identity.clone(),
            cursor: sfnn2_cursor::encode(cursor).map_err(str::to_owned)?.to_vec(),
        })
        .map_err(|e| e.to_string())?,
        snapshot: runner.snapshot(ctx).map_err(|e| e.to_string())?,
    })
}


/// Configuration for one already validated sparse training batch.
pub struct PackedStep<'a> {
    pub params: bulletou_cuda_cpp::RangerUpdateParams,
    pub loss_kind: bulletou_cuda_cpp::ScalarLossKind,
    pub output_inv_scale: f32,
    pub dense_qat: bool,
    pub lrs: sfnn2_runner::LayerLrMultipliers,
    pub adamw: bool,
    pub packed24: Option<(&'a [u8], &'a [u8])>,
    pub pending_loss: bool,
    pub flush: bool,
}

/// Submit one sparse update, optionally overlapping the transfer stream.
///
/// # Safety
/// The batch and packed rows must meet `Runner::step_mean_packed24`'s sparse
/// input contract. Use the same compute context across an overlap sequence.
pub unsafe fn step_packed_batch(
    runner: &sfnn2_runner::Runner, ctx: &Context, transfer: Option<&Context>,
    input: sfnn2_runner::Batch<'_>, step: PackedStep<'_>,
) -> bulletou_cuda_cpp::Result<(Option<f32>, Option<f32>)> {
    if let Some(transfer) = transfer {
        unsafe { runner.step_overlap_packed24(ctx, transfer, input, step.params, step.loss_kind,
            step.output_inv_scale, step.dense_qat, step.lrs, step.adamw, step.packed24,
            step.pending_loss, step.flush) }
    } else {
        let loss = unsafe { runner.step_mean_packed24(ctx, input, step.params, step.loss_kind,
            step.output_inv_scale, step.dense_qat, step.lrs, step.adamw, step.packed24) }?;
        Ok((None, Some(loss)))
    }
}

/// Dispatch a memory-backed SFNN teacher while preserving feature selection.
pub fn dispatch_sfnn_teacher_batches_from_memory(
    feature_kind: CudaCppSfnnFeatureKind,
    config: &bulletou_lib::value::SfnnTeacherBatchConfig<'_>,
    cache: bulletou_lib::value::PackedSfenMemoryTeacherCache,
    batch_count: usize,
    visitor: &mut dyn FnMut(bulletou_lib::value::SfnnTeacherBatch) -> Result<(), String>,
) -> Result<usize, String> {
    use bulletou_lib::value::for_each_sfnn_teacher_fast_batch_from_memory;

    match feature_kind {
        CudaCppSfnnFeatureKind::CyfFull { symdedup } => for_each_sfnn_teacher_fast_batch_from_memory(
            ShogiHalfKaHm2CyfOptions::full_threat(symdedup), feature_kind.input_label(), config, cache, batch_count, visitor),
        CudaCppSfnnFeatureKind::CyfVariant(a) => for_each_sfnn_teacher_fast_batch_from_memory(
            CudaCppSfnnFeatureKind::options(a), feature_kind.input_label(), config, cache, batch_count, visitor),
        CudaCppSfnnFeatureKind::Halfka2hmCyf | CudaCppSfnnFeatureKind::Halfka2hmCyfMixed => for_each_sfnn_teacher_fast_batch_from_memory(
            ShogiHalfKaHm2Cyf, feature_kind.input_label(), config, cache, batch_count, visitor,
        ),
        CudaCppSfnnFeatureKind::Halfka1hm => for_each_sfnn_teacher_fast_batch_from_memory(
            ShogiHalfKaHm1,
            feature_kind.input_label(),
            config,
            cache,
            batch_count,
            visitor,
        ),
        CudaCppSfnnFeatureKind::Halfka2hm => for_each_sfnn_teacher_fast_batch_from_memory(
            ShogiHalfKaHm2,
            feature_kind.input_label(),
            config,
            cache,
            batch_count,
            visitor,
        ),
        CudaCppSfnnFeatureKind::Halfka2 => for_each_sfnn_teacher_fast_batch_from_memory(
            ShogiHalfKa2,
            feature_kind.input_label(),
            config,
            cache,
            batch_count,
            visitor,
        ),
        CudaCppSfnnFeatureKind::Ka2 => for_each_sfnn_teacher_fast_batch_from_memory(
            ShogiKa2,
            feature_kind.input_label(),
            config,
            cache,
            batch_count,
            visitor,
        ),
    }
    .map_err(|e| e.to_string())
}

#[cfg(test)]
mod memory_dispatch_tests {
    use super::*;
    use bulletou_lib::game::outputs::ShogiSfnnLayerStackBucketKind;
    use bulletou_lib::shogi::PackedSfenValue;
    use bulletou_lib::value::{load_packed_sfen_memory_teacher_cache, for_each_sfnn_teacher_fast_batch_from_memory, SfnnTeacherBatchConfig};

    #[test]
    fn memory_dispatch_matches_direct_batches_and_cursor() {
        let path = std::env::temp_dir().join(format!("bulletou-memory-dispatch-{}.bin", std::process::id()));
        let mut pos = PackedSfenValue::default();
        pos.as_bytes_mut()[0] = 8;
        pos.as_bytes_mut()[1] = 76;
        for i in 0..54 { let bit = 94 + i * 3 + 1; pos.as_bytes_mut()[bit / 8] |= 1 << (bit % 8); }
        pos.as_bytes_mut()[38] = 1;
        let mut bytes = Vec::new();
        for i in 0..4i16 {
            pos.as_bytes_mut()[32..34].copy_from_slice(&(i * 100).to_le_bytes());
            bytes.extend_from_slice(pos.as_bytes());
        }
        std::fs::write(&path, bytes).unwrap();
        let config = SfnnTeacherBatchConfig {
            skip_in_check: false, refill_score_drop_abs: None, teacher: path.to_str().unwrap(),
            batch_size: 2, batch_index: 0, dataloader_resume_pos: None,
            layerstack_bucket: ShogiSfnnLayerStackBucketKind::KingRank9,
            buffer_mb: 1, loader_threads: 1, threads: 1, queue_depth: 1,
            lambda: 1.0, scale: 400.0, win_rate_model: false, wrm_target: Default::default(),
            hard_progress_params: None, score_drop_abs: None, teacher_shuffle_buffer_batches: 0,
            teacher_shuffle_seed: 0, profile_prepare: false, compact_sparse: false,
        };
        let cache = load_packed_sfen_memory_teacher_cache(&config, 4).unwrap();
        let feature = CudaCppSfnnFeatureKind::CyfFull { symdedup: true };
        let mut expected = Vec::new();
        for_each_sfnn_teacher_fast_batch_from_memory(ShogiHalfKaHm2CyfOptions::full_threat(true),
            feature.input_label(), &config, cache.clone(), 2,
            |b| { expected.push(b); Ok::<(), String>(()) }).unwrap();
        let mut actual = Vec::new();
        dispatch_sfnn_teacher_batches_from_memory(feature, &config, cache, 2,
            &mut |b| { actual.push(b); Ok(()) }).unwrap();
        assert_eq!(actual.len(), 2);
        for (a, b) in actual.iter().zip(expected.iter()) {
            assert_eq!(a.batch.stm, b.batch.stm);
            assert_eq!(a.batch.nstm, b.batch.nstm);
            assert_eq!(a.batch.targets, b.batch.targets);
            assert_eq!(a.batch.buckets, b.batch.buckets);
            assert_eq!(a.dataloader_pos, b.dataloader_pos);
        }
        std::fs::remove_file(path).unwrap();
    }
}
