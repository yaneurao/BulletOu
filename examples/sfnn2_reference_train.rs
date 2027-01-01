//! Explicit SFNN2 reference steps. This is not the production trainer.
use super::*;
use bulletou_cuda_cpp::{
    Context, RAdamUpdateParams, RangerUpdateParams, ScalarLossKind, sfnn2_checkpoint, sfnn2_ft, sfnn2_runner,
};
use bulletou_lib::{sfnn2_cursor, sfnn2_file, sfnn2_init, value::SfnnTeacherBatchConfig};
use serde::{Deserialize, Serialize};

use bulletou_lib::sfnn2_file::CYF_ARCH;
const OLD_CYF_ARCH: &str = "SFNNV20_HALFKAHM2_CYF_THREATFULL_NEE_EK_1024_16_32_PROGRESS8";
const CHECKPOINT_BATCHES_PER_SUPERBATCH: &str = "sfnn2-batches-per-superbatch.txt";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReferenceArch {
    CyfFull(FullThreatArch),
    Halfka,
    HalfkaK5,
    HalfkaK5Ft1536,
    HalfkaK5Ft2048,
    HalfkaK5Ft2304,
    HalfkaK8,
    HalfkaK8Ft1536,
    HalfkaK8Ft2048,
    HalfkaK8Ft2304,
    HalfkaK8Hand4,
    Cyf,
    Halfka1536,
    Halfka2048,
    Halfka2304,
    Cyf1536,
    Cyf2048,
    Cyf2304,
    Cyf1536H64K4,
}
impl ReferenceArch {
    fn parse(s: &str) -> Result<Self, String> {
        let upper = s.to_ascii_uppercase();
        let canonical = if let Some(suffix) = upper.strip_prefix("SFNN2_") {
            format!("SFNNV20_{suffix}")
        } else { upper };
        if let Some(profile) = FullThreatArch::parse(&canonical) {
            return Ok(Self::CyfFull(profile));
        }
        if canonical == OLD_CYF_ARCH {
            Err(format!("use the explicit CYF_EK spelling: {CYF_ARCH}"))
        } else {
            for arch in [Self::Halfka,Self::HalfkaK5,Self::HalfkaK5Ft1536,Self::HalfkaK5Ft2048,Self::HalfkaK5Ft2304,Self::HalfkaK8,Self::HalfkaK8Ft1536,Self::HalfkaK8Ft2048,Self::HalfkaK8Ft2304,Self::HalfkaK8Hand4,Self::Halfka1536,Self::Halfka2048,Self::Halfka2304,
                Self::Cyf,Self::Cyf1536,Self::Cyf2048,Self::Cyf2304,Self::Cyf1536H64K4] {
                if canonical.eq_ignore_ascii_case(&arch.name()) { return Ok(arch); }
            }
            Err(format!("unsupported SFNNv20 reference arch: {s}"))
        }
    }
    fn width(self) -> usize {
        match self { Self::CyfFull(profile) => profile.width, Self::Halfka | Self::HalfkaK5 | Self::HalfkaK8 | Self::HalfkaK8Hand4 | Self::Cyf => 1024, Self::Halfka1536 | Self::HalfkaK5Ft1536 | Self::HalfkaK8Ft1536 | Self::Cyf1536 | Self::Cyf1536H64K4 => 1536,
            Self::Halfka2048 | Self::HalfkaK5Ft2048 | Self::HalfkaK8Ft2048 | Self::Cyf2048 => 2048, Self::Halfka2304 | Self::HalfkaK5Ft2304 | Self::HalfkaK8Ft2304 | Self::Cyf2304 => 2304 }
    }
    fn is_k5(self) -> bool { matches!(self, Self::HalfkaK5 | Self::HalfkaK5Ft1536 | Self::HalfkaK5Ft2048 | Self::HalfkaK5Ft2304) }
    fn is_k8(self) -> bool { matches!(self, Self::HalfkaK8 | Self::HalfkaK8Ft1536 | Self::HalfkaK8Ft2048 | Self::HalfkaK8Ft2304) }
    fn king_stack(self) -> Option<&'static str> {
        match self {
            Self::Cyf1536H64K4 => Some("k4k4"),
            Self::CyfFull(profile) => profile.king,
            _ => None,
        }
    }
    fn ek_rows(self) -> usize { if self.is_cyf() && !matches!(self, Self::CyfFull(_)) { 1296 } else { 0 } }
    fn is_cyf(self) -> bool { matches!(self, Self::CyfFull(_) | Self::Cyf | Self::Cyf1536 | Self::Cyf2048 | Self::Cyf2304 | Self::Cyf1536H64K4) }
    fn h2(self) -> usize { if self.king_stack().is_some() { 64 } else { 32 } }
    fn name(self) -> String {
        if let Self::CyfFull(profile) = self { return profile.cli_name().to_ascii_uppercase(); }
        if self.king_stack().is_some() { "SFNNV20_HALFKAHM2_CYF_THREATFULL_NEE_CYF_EK_1536_16_64_K4K4".into() }
        else if self == Self::HalfkaK8Hand4 { "SFNNV20_HALFKAHM2_1024_16_32_K8K8_PROGRESS8_HAND4".into() }
        else if self.is_cyf() { format!("SFNNV20_HALFKAHM2_CYF_THREATFULL_NEE_CYF_EK_{}_16_32_PROGRESS8",self.width()) }
        else { format!("SFNNV20_HALFKAHM2_{}_16_32_{}_PROGRESS8",self.width(),if self.is_k8() { "K8K8" } else if self.is_k5() { "K5K5" } else { "K3K3" }) }
    }
    fn feature(self) -> CudaCppSfnnFeatureKind {
        if let Self::CyfFull(profile) = self {
            CudaCppSfnnFeatureKind::CyfFull { symdedup: profile.symdedup }
        } else if self.is_cyf() { CudaCppSfnnFeatureKind::Halfka2hmCyf } else { CudaCppSfnnFeatureKind::Halfka2hm }
    }
    fn rows(self) -> usize {
        self.feature().base_input_size()
    }
    fn hand_king(self) -> Option<(usize, usize)> {
        let Self::CyfFull(profile) = self else { return None };
        profile.hand?;
        let spec = self.layerstack().ok()?;
        Some((spec.factorizer_king_axis_dim(),spec.factorizer_hand_axis_dim()))
    }
    fn pair_axes(self) -> Result<usize, String> {
        if let Some((k,h)) = self.hand_king() {
            return bulletou_cuda_cpp::sfnn2_dense::hand_king_axes(k,h)
                .ok_or_else(|| "invalid SFNNv20 hand and king axes".into());
        }
        bulletou_cuda_cpp::sfnn2_dense::pair_axes(self.stacks()).ok_or_else(|| "invalid SFNNv20 pair axes".into())
    }
    fn stacks(self) -> usize {
        self.layerstack().expect("validated SFNNv20 layer stack").num_stacks()
    }
    fn layerstack(self) -> Result<LayerStackMode, String> {
        if let Self::CyfFull(FullThreatArch { king: Some(k), hand: Some(h), .. }) = self {
            return parse_sfnn_layerstack_spec(&format!("{h}_{k}"), "SFNNv20");
        }
        parse_sfnn_layerstack_spec(if let Some(king) = self.king_stack() { king } else if self == Self::HalfkaK8Hand4 { "hand4_k8k8_progress8" } else if self.is_cyf() { "progress8" } else if self.is_k8() { "k8k8_progress8" } else if self.is_k5() { "k5k5_progress8" } else { "k3k3_progress8" }, "SFNNv20")
    }
}

#[derive(Parser, Debug, Clone)]
#[command(
    name = "bulletou sfnn2-reference",
    about = "Run SFNNv20 reference steps with optional validation and reference checkpoint"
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
    /// Exclude teacher positions whose absolute score reaches this value; 0 disables filtering.
    #[arg(long, default_value_t = 0)]
    score_drop_abs: u16,
    /// Independent validation score filter. Zero disables it.
    #[arg(long, default_value_t = 0)]
    validation_score_drop_abs: u16,
    /// Fresh reference checkpoint path. Existing files are never overwritten.
    #[arg(long)]
    checkpoint_out: Option<PathBuf>,
    /// Fresh nn.bin path; requires a checkpoint so state survives export errors.
    #[arg(long, requires = "checkpoint_out")]
    nn_bin_out: Option<PathBuf>,
    /// Resume a checkpoint created by this reference command with matching input metadata.
    #[arg(long)]
    resume_from: Option<PathBuf>,
    /// Fixed validation teacher, sampled sequentially from its beginning.
    #[arg(long)]
    test_teacher: Option<String>,
    /// Maximum validation positions from the fixed prefix.
    #[arg(long, default_value_t = 1024)]
    test_positions: usize,
    /// Validate every N optimizer steps, plus the final step; 0 means final only.
    #[arg(long, default_value_t = 0)]
    validation_every: u64,
    /// Save a new reference checkpoint every N optimizer steps; 0 disables periodic saves.
    #[arg(long, default_value_t = 0)]
    checkpoint_every: u64,
    /// Existing directory for periodic reference checkpoints.
    #[arg(long)]
    checkpoint_dir: Option<PathBuf>,
    /// Report changes in a sample of active FT rows and dense weights.
    #[arg(long)]
    trace_updates: bool,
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
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    parallel_group_sizes: Vec<usize>,
    progress_size: u64,
    progress_hash: u64,
    batch_size: usize,
    lr_bits: u32,
    seed: u64,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    score_drop_abs: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    arch: Option<String>,
}

fn is_zero_u16(value: &u16) -> bool { *value == 0 }

#[derive(Debug, Serialize, Deserialize)]
struct SavedCursor {
    identity: ReferenceIdentity,
    cursor: Vec<u8>,
}

// JSON encodes the cursor as decimal bytes. Reserve for three digits per
// variable byte, even when the initial position would fit in a single digit.
fn check_checkpoint_cursor_size(identity: &ReferenceIdentity) -> Result<(), String> {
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
fn input_identity(args: &ReferenceArgs) -> Result<ReferenceIdentity, String> {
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

fn progress_fingerprint(path: &Path) -> Result<(u64, u64), String> {
    if path.as_os_str().is_empty() { return Ok((0, 0)); }
    let bytes = std::fs::read(path).map_err(|e| format!("progress.bin {}: {e}", path.display()))?;
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &byte in &bytes {
        hash = (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    Ok((bytes.len() as u64, hash))
}

#[derive(Debug)]
pub(super) struct ReferenceReport {
    pub steps: usize,
    pub first_loss: f32,
    pub last_loss: f32,
    pub validation: Option<ReferenceValidation>,
    pub validation_steps: Vec<u64>,
    pub validation_history: Vec<ReferenceValidation>,
    pub trace: Vec<TraceSummary>,
}

#[derive(Debug)]
pub(super) struct TraceSummary {
    pub name: &'static str,
    pub changed: usize,
    pub total: usize,
    pub max_abs_delta: f32,
}
struct Probe {
    name: &'static str,
    group: usize,
    offsets: Vec<usize>,
    before: Vec<f32>,
}

/// Construct the same runner for a fresh run or a scheduled resume.
fn make_sfnn2_runner(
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
fn make_sfnn2_packed_runner(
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

#[derive(Debug, Copy, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub(super) struct GlobalCycle {
    steps: u64,
    peak: f32,
    warmup: f32,
    div: f32,
    final_div: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    wsd: Option<WsdPhases>,
}

#[derive(Debug, Copy, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
struct WsdPhases {
    warmup_steps: u64,
    decay_start: u64,
}

impl WsdPhases {
    fn new(total: u64, warmup: f32, decay: f64) -> Self {
        // tatara expands the shortest decimal representation of its f32 option
        // to f64 before truncation (e.g. 0.7 must give 7 steps out of 10).
        let pct = warmup.to_string().parse::<f64>().unwrap_or(f64::from(warmup));
        let warmup_steps = ((total as f64 * pct).floor() as u64).max(1);
        let tail = ((total as f64 * decay).floor() as u64).max(1);
        Self { warmup_steps, decay_start: total.saturating_sub(tail).max(warmup_steps) }
    }
}

impl GlobalCycle {
    pub(super) fn from_args(args: &Args) -> Result<Option<Self>, String> {
        let wsd = args.lr_schedule == LrScheduleKind::Wsd;
        if !wsd && args.lr_decay_pct.is_some() {
            return Err("lr_decay_pct requires lr_schedule=wsd".into());
        }
        if !wsd && args.lr_schedule != LrScheduleKind::OneCycle {
            if args.sfnn_qat_after_warmup || args.lr_total_steps.is_some() || args.lr_warmup_pct.is_some()
                || args.lr_div_factor.is_some() || args.lr_final_div_factor.is_some() {
                return Err("cycle options require lr_schedule=one-cycle or wsd".into());
            }
            return Ok(None);
        }
        if args.warmup || args.warmup_sb != 0 || args.warmup_start_lr != 0.0
            || args.lr_step_gamma.is_some() || args.lr_step_positions.is_some() {
            return Err("one-cycle or wsd has its own warmup and decay; remove separate warmup/step options".into());
        }
        if let Some(json) = &args.epoch_settings_json {
            let obj: serde_json::Value = serde_json::from_str(json).map_err(|e| e.to_string())?;
            if ["lr", "lr_min", "warmup"].iter().any(|&key| obj.get(key).is_some()) {
                return Err("one-cycle or wsd requires a single peak lr and no epoch lr_min or warmup".into());
            }
        }
        let steps = match args.lr_total_steps {
            Some(n) => n,
            None => {
                let batches = effective_batches_per_superbatch(args)? as u64;
                (1..=args.max_epochs.ok_or("one-cycle or wsd requires max_epochs")?).try_fold(0u64, |n, e| {
                    n.checked_add((configured_epoch_superbatches(args,e) as u64).checked_mul(batches)?)
                }).ok_or("cycle horizon overflow")?
            }
        };
        let warmup = args.lr_warmup_pct.unwrap_or(0.2);
        let decay = args.lr_decay_pct.unwrap_or(0.25);
        if wsd && (!(0.0..1.0).contains(&warmup) || !(0.0..=1.0).contains(&decay)) {
            return Err("wsd requires lr_warmup_pct in [0,1) and lr_decay_pct in [0,1]".into());
        }
        let cycle = Self { steps, peak: args.lr, warmup,
            wsd: wsd.then(|| WsdPhases::new(steps, warmup, decay)),
            div: args.lr_div_factor.unwrap_or(25.0), final_div: args.lr_final_div_factor.unwrap_or(10000.0) };
        if steps < 2 || !cycle.peak.is_finite() || cycle.peak <= 0.0
            || !(0.0..=1.0).contains(&cycle.warmup)
            || [cycle.div, cycle.final_div].iter().any(|d| !d.is_finite() || *d < 1.0)
            || cycle.peak / cycle.div / cycle.final_div <= 0.0 {
            return Err("invalid cycle horizon, peak lr, warmup fraction or division factors".into());
        }
        Ok(Some(cycle))
    }

    // Round the configured fraction to a whole update. In particular,
    // f32(1/30) * 3662400 is slightly above 122080.
    fn warmup_updates(self) -> u64 {
        if let Some(phases) = self.wsd { return phases.warmup_steps; }
        (f64::from(self.warmup) * self.steps as f64).round() as u64
    }

    // Zero-based global optimizer update. Epoch, teacher and checkpoint
    // boundaries never restart the cosine phases.
    pub(super) fn lr(self, update: u64) -> f32 {
        let peak = self.peak as f64;
        if let Some(phases) = self.wsd {
            let last = self.steps - 1;
            let i = update.min(last);
            let initial = 1.0 / f64::from(self.div);
            let end = 1.0 / (f64::from(self.div) * f64::from(self.final_div));
            let factor = if i < phases.warmup_steps {
                initial + (1.0 - initial) * (i as f64 / phases.warmup_steps as f64)
            } else if i < phases.decay_start {
                1.0
            } else if i >= last {
                end
            } else {
                let t = (i - phases.decay_start) as f64 / (last - phases.decay_start) as f64;
                end + 0.5 * (1.0 - end) * (1.0 + (std::f64::consts::PI * t).cos())
            };
            return (peak * factor) as f32;
        }
        let initial = self.peak / self.div;
        let start = f64::from(initial);
        let end = f64::from(initial / self.final_div);
        let last = (self.steps - 1) as f64;
        let boundary = f64::from(self.warmup) * self.steps as f64 - 1.0;
        let x = update.min(self.steps - 1) as f64;
        let (a,b,t) = if boundary > 0.0 && x <= boundary {
            (start, peak, x / boundary)
        } else if boundary == 0.0 && x == 0.0 {
            return self.peak;
        } else {
            (peak, end, (x - boundary) / (last - boundary))
        };
        (b + (a - b) * 0.5 * (1.0 + (std::f64::consts::PI * t).cos())) as f32
    }
}

fn scheduled_radam_params(args: &Args, step: u64, lr: f32) -> Result<RAdamUpdateParams, String> {
    if !args.optimizer_weight_decay.is_finite() || args.optimizer_weight_decay < 0.0 {
        return Err("SFNNv20 RAdam weight decay must be finite and non-negative".into());
    }
    let defaults = RAdamUpdateParams::default();
    let params = RAdamUpdateParams {
        step, learning_rate: lr, decay: args.optimizer_weight_decay,
        beta1: args.optimizer_beta1.unwrap_or(if args.optimizer == OptimizerKind::Ranger { 0.99 } else { defaults.beta1 }),
        beta2: args.optimizer_beta2.unwrap_or(defaults.beta2),
        epsilon: args.optimizer_epsilon.unwrap_or(defaults.epsilon),
        ..defaults
    };
    params.validate().map_err(|e| format!("SFNNv20 RAdam settings: {e}"))?;
    Ok(params)
}

fn scheduled_layer_lrs(args: &Args) -> sfnn2_runner::LayerLrMultipliers {
    sfnn2_runner::LayerLrMultipliers { ft: args.sfnn_ft_lr_mult, l1: args.sfnn_l1_lr_mult,
        l2: args.sfnn_l2_lr_mult, l2_bias: args.sfnn_l2_bias_lr_mult, output: args.sfnn_l3_lr_mult,
        ft_bucket: args.ft_bucket_lr_mult, threat: args.threat_lr_mult,
        weight_decays: Some(bulletou_cuda_cpp::WeightDecayGroups { ft: args.ft_weight_decay, virtual_ft: args.virtual_ft_weight_decay, dense: args.dense_weight_decay, factorized: args.factorized_weight_decay }) }
}

fn sfnn2_pair_setting(args: &Args) -> Result<bool, String> {
    let mut spec = args.sfnn_factorizer.unwrap_or(SfnnFactorizerSpec::SHARED);
    if let Some(json) = &args.epoch_settings_json {
        let settings: serde_json::Map<String, serde_json::Value> = serde_json::from_str(json)
            .map_err(|e| format!("invalid epoch settings: {e}"))?;
        if let Some(schedule) = settings.get("sfnn_l1_factorizer") {
            validate_epoch_setting("sfnn_l1_factorizer", schedule)?;
            spec = epoch_setting_value_for("sfnn_l1_factorizer", schedule, 1)?.as_str().unwrap().parse()?;
            for (key, value) in schedule.as_object().unwrap() {
                let epoch: usize = key[5..].parse().unwrap();
                let scheduled: SfnnFactorizerSpec = value.as_str().unwrap().parse()?;
                if epoch <= args.max_epochs.unwrap_or(usize::MAX) && scheduled != spec {
                    return Err("SFNNv20 L1 factorizer changes during training are not supported yet".into());
                }
            }
        }
    }
    if spec == SfnnFactorizerSpec::PAIR { Ok(true) }
    else if spec == SfnnFactorizerSpec::SHARED { Ok(false) }
    else { Err("SFNNv20 supports L1 shared or pair factorizer only".into()) }
}

fn validate_sfnn2_factorizer_settings(args: &Args) -> Result<(), String> {
    if args.sfnn_factorized == Some(false)
        || args.sfnn_factorizer_alpha.is_some_and(|alpha| !alpha.is_default())
        || args.sfnn_factorizer_residual_decay != 0.0 || args.sfnn_bucket_counts.is_some() {
        return Err("SFNNv20 requires L1 shared or pair factorizer with coefficient 1 and no bucket-count gates".into());
    }
    sfnn2_pair_setting(args)?;
    Ok(())
}

#[derive(Clone, Copy)]
enum ReferenceLoss {
    Legacy,
    Bce { target: bulletou_lib::value::WinRateModelTargetParams, output_inv_scale: f32 },
    Wrm {
        target: bulletou_lib::value::WinRateModelTargetParams,
        output_inv_scale: f32,
        offset: f32,
        power: f32,
    },
    Stockfish2026,
}

fn stockfish_teacher_target() -> bulletou_lib::value::WinRateModelTargetParams {
    let p = bulletou_lib::stockfish_2026_loss::Params::default();
    bulletou_lib::value::WinRateModelTargetParams {
        offset: p.out_offset as f32, scaling: p.out_scaling as f32, epsilon: 0.0,
        mate_remap: Some(bulletou_lib::value::StockfishMateRemap {
            base: p.tb_remap_base as f32, scale: p.tb_remap_scale as f32, decay: p.tb_remap_decay as f32,
        }),
    }
}

fn scheduled_loss(args: &Args) -> Result<ReferenceLoss, String> {
    if let Some(name) = args.loss.as_deref() {
        if args.loss_bce_with_logits || args.bce_error_weight_k != 0.0 {
            return Err(format!("{name} conflicts with BCE settings"));
        }
        match name {
            "stockfish-2026" => return Ok(ReferenceLoss::Stockfish2026),
            "wrm" => (),
            _ => return Err(format!("unsupported SFNNv20 loss: {name}")),
        }
    } else if !args.loss_bce_with_logits {
        if args.bce_error_weight_k != 0.0 { return Err("BCE error weighting requires BCE".into()); }
        return Ok(ReferenceLoss::Legacy);
    } else {
        validate_bce_options(true, args.wrm_in_offset, args.loss_pow_exp)?;
        validate_bce_error_weight(args.bce_error_weight_k, true)?;
    }
    let target = bulletou_lib::value::WinRateModelTargetParams::with_epsilon(
        args.wrm_target_offset, args.wrm_target_scaling, args.wrm_target_epsilon)
        .ok_or("invalid SFNNv20 teacher target parameters")?;
    let output_inv_scale = args.wrm_nnue2score / args.wrm_in_scaling;
    if !args.wrm_nnue2score.is_finite() || args.wrm_nnue2score <= 0.0
        || !args.wrm_in_scaling.is_finite() || args.wrm_in_scaling <= 0.0
        || !output_inv_scale.is_finite() || output_inv_scale <= 0.0 {
        return Err("invalid SFNNv20 output scaling".into());
    }
    if args.loss.as_deref() == Some("wrm") {
        let offset = args.wrm_in_offset / args.wrm_in_scaling;
        let power = args.loss_pow_exp;
        if !offset.is_finite() || !power.is_finite() || power < 1.0 {
            return Err("wrm requires a finite input offset and finite loss_pow_exp >= 1".into());
        }
        return Ok(ReferenceLoss::Wrm { target, output_inv_scale, offset, power });
    }
    Ok(ReferenceLoss::Bce { target, output_inv_scale })
}

fn check_scheduled_epoch_settings(args: &Args, epoch: usize) -> Result<(), String> {
    validate_sfnn2_factorizer_settings(args)?;
    let at = args_at_epoch(args, epoch).map_err(|e| format!("SFNNv20 epoch {epoch}: {e}"))?;
    at.validate_arch_flags().map_err(|e| format!("SFNNv20 epoch {epoch}: {e}"))?;
    if !at.warmup_start_lr.is_finite() || at.warmup_start_lr < 0.0
        || (at.warmup && at.warmup_start_lr > at.lr) {
        return Err(format!("SFNNv20 epoch {epoch}: warmup_start_lr must be finite, nonnegative and no greater than lr during warmup"));
    }
    if at.warmup && at.warmup_sb > 0 {
        return Err("SFNNv20 cannot combine warmup epochs with independent warmup_sb".into());
    }
    if at.sfnn_norm_loss_strength != 0.0 && (at.optimizer != OptimizerKind::Ranger
        || !at.sfnn_norm_loss_strength.is_finite() || at.sfnn_norm_loss_strength < 0.0) {
        return Err("SFNNv20 norm loss requires Ranger and a finite nonnegative strength".into());
    }
    let incompatible = !at.ft_factorizer || at.ft_factorizer_alpha != 1.0
        || at.batches_per_update != 1 || at.optimizer_weight_clip.is_some()
        || [at.ft_bucket_lr_mult, at.threat_lr_mult, at.sfnn_l2_bias_lr_mult, at.sfnn_l3_lr_mult]
            .into_iter().any(|v| !v.is_finite() || v < 0.0)
        || !(at.sfnn_l2_lr_mult * at.sfnn_l2_bias_lr_mult).is_finite()
        || at.sfnn_freeze_l1 || at.sfnn_l1_initial_lr_suppress_sb != 0
        || at.sfnn_l1_revive || at.sfnn_l2_revive || at.sfnn_ft_revive || at.sfnn_gptq
        || at.sfnn_saturation_penalty != 0.0
        || at.sfnn_ft_saturation_penalty != 0.0 || at.sfnn_update_scope != SfnnUpdateScopeArg::All
        || at.sfnn_bn_ft || at.sfnn_bn_l1 || at.sfnn_bn_l2 || at.sfnn_bn_qat
        || at.sfnn_l1_center || at.sfnn_l2_l3_center;
    if incompatible { return Err(format!("unsupported SFNNv20 scheduled settings at epoch {epoch}")); }
    scheduled_radam_params(&at, 1, at.lr)?;
    scheduled_loss(&at)?;
    Ok(())
}

fn clip_scheduled_epoch_end(args: &Args, epoch: usize, superbatch: usize,
    runner: &sfnn2_runner::Runner, ctx: &Context) -> Result<(), String> {
    if args.sfnn2_ft_clip_interval == 0 && superbatch == configured_epoch_superbatches(args, epoch) {
        runner.clip_ft(ctx).map_err(|e| format!("SFNNv20 epoch-end FT clip: {e}"))?;
    }
    Ok(())
}

fn periodic_ft_clip_due(interval: u64, global_step: u64) -> bool {
    interval != 0 && global_step != 0 && global_step % interval == 0
}

fn validate_sfnn2_prefetch(format: DataFormat, queue_depth: usize) -> Result<(), String> {
    if queue_depth > 1 && !matches!(format, DataFormat::Hcpe | DataFormat::Psv) {
        return Err("SFNNv20 scheduled prefetch with compressed teachers is not validated for exact resume; set batch_queue_size to 1".into());
    }
    Ok(())
}

/// Only explicitly supported options may reach the normal SFNN2 entry point.
/// Inspect the settings object as well: false/null values are otherwise lost
/// during expansion and could silently select the reference runner's defaults.
pub(super) fn validate_cli_options(args: &Args, raw: &[std::ffi::OsString]) -> Result<(), String> {
    const ALLOWED: &[&str] = &[
        "settings-file", "arch", "backend", "teacher", "test-teacher", "test-positions", "test-sample", "test-seed",
        "output", "output-folder", "tag", "resume", "superbatches", "max-epochs", "positions-per-superbatch",
        "batch-size", "batches-per-update", "save-rate", "save-epoch-end", "validation-rate", "quantized-validation-rate",
        "lr-total-steps", "lr-warmup-pct", "lr-decay-pct", "lr-div-factor", "lr-final-div-factor", "sfnn-norm-loss-strength",
        "lr", "lr-min", "lr-schedule", "lr-step-gamma", "lr-step-positions", "warmup-sb", "warmup", "warmup-start-lr", "sfnn-qat", "optimizer",
        "optimizer-beta1", "optimizer-beta2", "optimizer-epsilon", "ft-weight-decay", "virtual-ft-weight-decay", "dense-weight-decay", "factorized-weight-decay", "lambda",
        "sfnn-threat-width", "sfnn-threat-factorizer", "ft-grad-keep", "ft-grad-keep-from-l1", "ft-update-interval",
        "loss", "loss-pow-exp", "loss-bce-with-logits", "wrm-nnue2score", "wrm-in-offset", "wrm-in-scaling", "wrm-target-offset",
        "wrm-target-scaling", "wrm-target-epsilon", "bce-error-weight-k", "ft-bucket-lr-mult", "threat-lr-mult",
        "sfnn-l2-bias-lr-mult", "sfnn-l3-lr-mult", "sfnn-progress-bin", "buffer-mb",
        "loader-threads", "threads", "batch-queue-size", "score-drop-abs", "validation-score-drop-abs", "skip-in-check", "ft-i8-clamp", "ft-weight-qat-start-sb", "sfnn-qat-after-warmup", "teacher-shuffle-buffer-sbs",
        "teacher-shuffle-buffer-batches", "teacher-shuffle-seed", "sfnn-ft-factorizer", "ft-factorizer",
        "sfnn-l1-factorizer", "sfnn-factorizer", "sfnn-init", "sfnn-l1-effective-weight-clip", "cuda-cpp-device", "verbose",
        "all-optim", "sfnn-ft-fp16", "sfnn-ft-fp16-grad", "sfnn-ft-fp16-act", "sfnn-ft-fp16-moments", "sfnn2-ft-clip-interval",
        "epoch-settings-json",
    ];
    for item in raw.iter().skip(1) {
        let value = item.to_string_lossy();
        if let Some(flag) = value.strip_prefix("--") {
            let name = flag.split('=').next().unwrap_or(flag);
            if !ALLOWED.contains(&name) { return Err(format!("SFNNv20 does not support option --{name} yet")); }
            if name == "loss-pow-exp" && args.loss.as_deref() != Some("wrm") {
                return Err("SFNNv20 loss_pow_exp requires loss=wrm".into());
            }
            if args.loss.as_deref() == Some("stockfish-2026") && name.starts_with("wrm-") {
                return Err(format!("--{name} is not used by stockfish-2026; remove it"));
            }
        }
    }
    if let Some(path) = &args.settings_file {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let value: serde_json::Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
        for key in value.as_object().ok_or("settings must be an object")?.keys() {
            let name = key.replace('_', "-");
            if !ALLOWED.contains(&name.as_str()) { return Err(format!("SFNNv20 does not support setting {key} yet")); }
            if name == "loss-pow-exp" && args.loss.as_deref() != Some("wrm") {
                return Err("SFNNv20 loss_pow_exp requires loss=wrm".into());
            }
            if args.loss.as_deref() == Some("stockfish-2026") && name.starts_with("wrm-") {
                return Err(format!("{key} is not used by stockfish-2026; remove it"));
            }
        }
    }
    if let Some(json) = &args.epoch_settings_json {
        let settings: serde_json::Map<String, serde_json::Value> = serde_json::from_str(json).map_err(|e| e.to_string())?;
        const EPOCH_ALLOWED: &[&str] = &["teacher", "lr", "lr_min", "save_rate", "superbatches", "warmup", "sfnn_qat", "ft_bucket_lr_mult",
            "threat_lr_mult", "ft_grad_keep", "ft_update_interval", "ft_weight_decay", "virtual_ft_weight_decay", "dense_weight_decay", "factorized_weight_decay", "sfnn_l2_bias_lr_mult", "sfnn_l3_lr_mult", "bce_error_weight_k",
            "all_optim", "sfnn_ft_fp16", "sfnn_ft_fp16_grad", "sfnn_ft_fp16_act", "sfnn_ft_fp16_moments", "sfnn_l1_factorizer"];
        if let Some(name) = settings.keys().find(|key| !EPOCH_ALLOWED.contains(&key.as_str())) {
            return Err(format!("SFNNv20 does not support epoch schedule {name} yet"));
        }
    }
    if args.backend != BackendKind::CudaCpp || !matches!(args.optimizer, OptimizerKind::Ranger | OptimizerKind::RAdam | OptimizerKind::AdamW)
        || (!args.loss_bce_with_logits && !matches!(args.loss.as_deref(), Some("stockfish-2026" | "wrm"))) || args.lambda != 1.0 || args.lr_schedule == LrScheduleKind::Plateau
        || args.superbatches.is_none() || args.max_epochs.is_none() {
        return Err("SFNNv20 requires cuda-cpp, Ranger, RAdam or AdamW, BCE, wrm or stockfish-2026, lambda=1, a non-plateau LR schedule, superbatches and max_epochs".into());
    }
    GlobalCycle::from_args(args)?;
    Ok(())
}

pub(super) fn run_cli(args: &Args, raw: &[std::ffi::OsString]) -> Result<(), String> {
    validate_cli_options(args, raw)?;
    let mut args = args.clone();
    if args.resume.is_none() { args.resume = Some(false); }
    let arch = args.train_arch().ok_or("SFNNv20 architecture missing")?.cli_name();
    let king_stack = ReferenceArch::parse(&arch)?.king_stack().is_some();
    let identity = ReferenceArgs {
        arch,
        teacher: args.teacher.clone(), progress_bin: if king_stack {
            PathBuf::new()
        } else { args.sfnn_progress_bin.clone().ok_or("SFNNv20 requires sfnn_progress_bin")? },
        steps: 1, batch_size: effective_batch_size(&args), lr: args.lr, device: args.cuda_cpp_device, seed: 1,
        score_drop_abs: args.score_drop_abs, validation_score_drop_abs: args.validation_score_drop_abs, checkpoint_out: None, nn_bin_out: None, resume_from: None,
        test_teacher: None, test_positions: 1, validation_every: 0, checkpoint_every: 0, checkpoint_dir: None,
        trace_updates: false,
    };
    eprintln!("  SFNNv20: {}, {} L1 factorizer, independent L1 weight clipping; qvalid uses integer inference",
        args.optimizer.cli_name(), if sfnn2_pair_setting(&args)? { "pair" } else { "shared" });
    run_scheduled_batches(&args, &identity)?;
    Ok(())
}

// A checkpoint stores an epoch-local sb. Include completed epochs even when
// starting a new process or switching teachers, and count a warmup epoch once.
fn preceding_superbatches(args: &Args, epoch: usize) -> u64 {
    (0..epoch).fold(0u64, |n, e| n.saturating_add(configured_epoch_superbatches(args, e) as u64))
}

const CHECKPOINT_COMPLETED_SB: &str = "sfnn2-completed-superbatches.txt";

// Epoch lengths may change on resume. A local SB and the new schedule do
// not tell us how many superbatches the optimizer has actually seen.
fn restored_superbatches(dir: &Path, steps: u64, local: u64, fallback: impl FnOnce() -> u64) -> Result<u64, String> {
    let path = dir.join(CHECKPOINT_COMPLETED_SB);
    let count = match std::fs::read_to_string(&path) {
        Ok(text) => text.trim().parse::<u64>().map_err(|e| format!("{}: {e}", path.display()))?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            // Legacy saves have one optimizer step per batch. This recovers
            // the exact count for fixed-size SBs, including a short last epoch.
            let batches = std::fs::read_to_string(dir.join(CHECKPOINT_BATCHES_PER_SUPERBATCH))
                .map_err(|e| format!("missing SFNNv20 superbatch length: {e}"))?
                .trim().parse::<u64>().map_err(|e| e.to_string())?;
            if batches == 0 { return Err("zero SFNNv20 superbatch length".into()); }
            if steps % batches == 0 && steps / batches >= local { steps / batches }
            else { fallback() }
        }
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    if count < local || count > steps {
        return Err(format!("invalid SFNNv20 completed superbatches {count} at local sb {local}, update {steps}"));
    }
    Ok(count)
}

fn check_cycle_metadata(path: &Path, requested: Option<GlobalCycle>) -> Result<(), String> {
    let mut saved = None;
    for (name, wsd) in [("wsd.json", true), ("one-cycle.json", false)] {
        let bytes = match std::fs::read(path.join(name)) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(format!("{name}: {e}")),
        };
        let cycle: GlobalCycle = serde_json::from_slice(&bytes).map_err(|e| format!("{name}: {e}"))?;
        if saved.is_some() || cycle.wsd.is_some() != wsd {
            return Err(format!("conflicting LR cycle metadata in {name}"));
        }
        saved = Some(cycle);
    }
    // A lost schedule file must not turn a global schedule into an epoch reset.
    if saved.is_none() && requested.is_none() {
        let file = path.join("bulletou-settings.json");
        if file.try_exists().map_err(|e| e.to_string())? {
            let text = std::fs::read_to_string(file).map_err(|e| e.to_string())?;
            let settings: serde_json::Value = serde_json::from_str(text.trim_start_matches('\u{feff}'))
                .map_err(|e| format!("checkpoint settings: {e}"))?;
            let kind = settings.get("lr_schedule").or_else(|| settings.get("lr-schedule"));
            if matches!(kind.and_then(|v| v.as_str()), Some("one-cycle" | "one_cycle" | "wsd")) {
                return Err("checkpoint is missing LR cycle metadata".into());
            }
        }
    }
    if saved != requested {
        return Err(format!("LR cycle settings differ on resume: saved={saved:?}, requested={requested:?}"));
    }
    Ok(())
}

fn run_scheduled_batches(args: &Args, identity_args: &ReferenceArgs) -> Result<Vec<f32>, String> {
    let cycle = GlobalCycle::from_args(args)?;
    if let Some(c) = cycle {
        eprintln!("  {}: {} updates, initial={} peak={} final={}, warmup={:.3}%",
            args.lr_schedule.cli_name(), c.steps, c.lr(0), c.peak, c.lr(c.steps - 1), c.warmup * 100.);
        if let Some(p) = c.wsd {
            eprintln!("  WSD warmup updates={}, decay starts after {} updates", p.warmup_steps, p.decay_start);
        }
    }
    let arch = ReferenceArch::parse(&identity_args.arch)?;
    let packed_layout = if args.sfnn_threat_width.is_some() || args.sfnn_threat_factorizer {
        if !arch.is_cyf() { return Err("sfnn_threat_width and sfnn_threat_factorizer require CYF ThreatFull".into()); }
        let width = args.sfnn_threat_width.unwrap_or(arch.width());
        if width == 0 || width % 2 != 0 || width > arch.width() {
            return Err("sfnn_threat_width must be a positive even number at most the FT width".into());
        }
        if args.threat_square_factorize && width % 8 != 0 {
            return Err("threat_square_factorize requires a Threat width divisible by 8".into());
        }
        Some((width, args.sfnn_threat_factorizer))
    } else { None };
    if args.ft_i8_clamp && packed_layout.is_none() {
        return Err("ft_i8_clamp requires sfnn_threat_width or sfnn_threat_factorizer".into());
    }
    if arch.king_stack().is_some() && (packed_layout.is_none() || !sfnn2_pair_setting(args)?) {
        return Err("SFNNv20 king LayerStack requires packed Threat and pair L1 factorizer".into());
    }
    if let Some((width, factorizer)) = packed_layout {
        let export = if width == arch.width() { "full-width nn.bin" } else { "partial-width nn.bin requires engine support" };
        eprintln!("  SFNNv20 Threat: width={width}/{} factorizer={} ({export})", arch.width(), factorizer);
    }
    validate_sfnn2_factorizer_settings(args)?;
    if args.resume.is_none() || args.cuda_cpp_train_steps.is_some()
        || args.initial_state.is_some() || args.initial_dataloader_pos.is_some() || args.transfer_radam_momentum
        || !matches!(args.optimizer, OptimizerKind::Ranger | OptimizerKind::RAdam | OptimizerKind::AdamW) || args.lambda != 1.0 || args.batches_per_update != 1
        || !args.ft_factorizer || args.ft_factorizer_alpha != 1.0
        || args.teacher != identity_args.teacher || args.sfnn_progress_bin.as_deref().unwrap_or(Path::new("")) != identity_args.progress_bin
        || effective_batch_size(args) != identity_args.batch_size || args.lr.to_bits() != identity_args.lr.to_bits()
        || identity_args.batch_size == 0 || identity_args.batch_size > 65_536 || args.score_drop_abs != identity_args.score_drop_abs
        || args.train_arch().is_none_or(|a| !a.cli_name().eq_ignore_ascii_case(&identity_args.arch))
    {
        return Err("unsupported SFNNv20 scheduled test settings".into());
    }
    let output = args.output_dir();
    ensure_no_unusable_checkpoint_payloads(&output).map_err(|e| e.to_string())?;
    let previous = if args.resume == Some(true) {
        Some(latest_complete_checkpoint_dir_raw(&output).ok_or("SFNNv20 resume checkpoint not found")?)
    } else {
        if latest_complete_checkpoint_dir_raw(&output).is_some() || output.join(SUMMARY_LEARN_LOG_NAME).exists() {
            return Err("SFNNv20 fresh run refuses existing checkpoints or summary".into());
        }
        None
    };
    let saved_teacher_name = previous.as_ref().map(|path| {
        let epoch = path.file_name().and_then(|v| v.to_str())
            .and_then(parse_checkpoint_dir_name).map(|(epoch, _)| epoch)
            .ok_or("invalid SFNNv20 checkpoint directory name")?;
        Ok::<_, String>(args_at_epoch(args, epoch)?.teacher)
    }).transpose()?;
    let (mut restored, mut packed_restored) = if let Some(path) = previous.as_ref() {
        check_cycle_metadata(path, cycle)?;
        let optimizer_path = path.join("sfnn2-optimizer.txt");
        let saved_optimizer = match std::fs::read_to_string(&optimizer_path) {
            Ok(value) => value.trim().to_owned(),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => "radam".to_owned(),
            Err(e) => return Err(format!("{}: {e}", optimizer_path.display())),
        };
        if saved_optimizer != args.optimizer.cli_name() {
            return Err(format!("SFNNv20 checkpoint optimizer is {saved_optimizer}, requested {}; changing optimizer on resume is not supported", args.optimizer.cli_name()));
        }
        let loss_path = path.join("sfnn2-loss.txt");
        let saved_loss = match std::fs::read_to_string(&loss_path) {
            Ok(value) => value.trim().to_owned(),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => "bce".to_owned(),
            Err(e) => return Err(format!("{}: {e}", loss_path.display())),
        };
        let requested_loss = args.loss.as_deref().unwrap_or("bce");
        if saved_loss != requested_loss {
            return Err(format!("SFNNv20 checkpoint loss is {saved_loss}, requested {requested_loss}; changing loss on resume is not supported"));
        }
        let mut checkpoint_identity = identity_args.clone();
        checkpoint_identity.teacher = saved_teacher_name.as_ref().unwrap().clone();
        let (state, packed) = load_numbered_checkpoint_impl(path, &checkpoint_identity, packed_layout)?;
        if packed.as_ref().is_some_and(|p| p.ft.shape.threat_square_factorize != args.threat_square_factorize) {
            return Err("SFNNv20 checkpoint threat_square_factorize differs".into());
        }
        (Some(state), packed)
    } else { (None, None) };
    let prior_steps = restored.as_ref().map_or(0, |state| state.optimizer_step);
    let saved_cursor = restored.as_ref().map(|state| {
        let saved: SavedCursor = serde_json::from_slice(&state.teacher_cursor).map_err(|e| e.to_string())?;
        let cursor = sfnn2_cursor::decode(&saved.cursor).map_err(str::to_owned)?;
        Ok::<_, String>((saved.identity, cursor))
    }).transpose()?;
    let schedule = cuda_cpp_run_schedule(args)?;
    validate_teacher_shuffle_buffer(args, schedule.batches_per_superbatch)?;
    if effective_teacher_shuffle_buffer_batches(args, schedule.batches_per_superbatch)? != 0 {
        return Err("SFNNv20 scheduled training does not support teacher shuffle with checkpoint resume yet; set teacher_shuffle_buffer_sbs to 0".into());
    }
    if schedule.chunks.iter().any(|c| c.batches_per_update != 1) {
        return Err("SFNNv20 scheduled test requires one batch per update".into());
    }
    let mut checked_epoch = None;
    for chunk in &schedule.chunks {
        if checked_epoch != Some(chunk.epoch) {
            check_scheduled_epoch_settings(args, chunk.epoch)?;
            checked_epoch = Some(chunk.epoch);
        }
    }
    if args.test_teacher.is_none() && schedule.chunks.iter().any(|c| c.run_validation || c.run_quantized_validation) {
        return Err("SFNNv20 validation teacher missing".into());
    }
    if schedule.prior_positions % identity_args.batch_size != 0
        || u64::try_from(schedule.prior_positions / identity_args.batch_size).ok() != Some(prior_steps) {
        return Err("SFNNv20 schedule and checkpoint optimizer step disagree".into());
    }
    if schedule.total_steps == 0 { return Ok(Vec::new()); }
    let queue_depth = cuda_cpp_effective_batch_queue_size(args);
    // A contiguous run of the same teacher uses one loader. A change starts
    // a new loader at offset zero, even if that teacher was used previously.
    let mut segments: Vec<(usize, usize, ReferenceArgs, ReferenceIdentity)> = Vec::new();
    let checkpoint_epochs: std::collections::BTreeSet<_> = schedule.chunks.iter()
        .filter(|c| c.save_checkpoint).map(|c| c.epoch).collect();
    let mut last_epoch = None;
    for chunk in &schedule.chunks {
        if last_epoch == Some(chunk.epoch) {
            segments.last_mut().unwrap().1 = chunk.cumulative_steps;
            continue;
        }
        last_epoch = Some(chunk.epoch);
        let mut segment_args = identity_args.clone();
        segment_args.teacher = args_at_epoch(args, chunk.epoch)?.teacher;
        let identity = input_identity(&segment_args)?;
        if checkpoint_epochs.contains(&chunk.epoch) {
            check_checkpoint_cursor_size(&identity).map_err(|e| format!("epoch {}: {e}", chunk.epoch))?;
        }
        let paths = expand_teacher(&segment_args.teacher)?;
        let refs: Vec<&str> = paths.iter().map(String::as_str).collect();
        validate_sfnn2_prefetch(infer_data_format(&refs)?, queue_depth)?;
        if let Some(last) = segments.last_mut().filter(|last|
            last.2.teacher == segment_args.teacher && last.3 == identity) {
            last.1 = chunk.cumulative_steps;
        } else {
            let start = chunk.cumulative_steps - chunk.steps;
            segments.push((start, chunk.cumulative_steps, segment_args, identity));
        }
    }
    let progress = if identity_args.progress_bin.as_os_str().is_empty() { None } else {
        Some(read_sfnn_progress_params_from_progress_bin(&identity_args.progress_bin)?) };
    let loss_config = scheduled_loss(args)?;
    let layerstack = arch.layerstack()?;
    let validation_positions = if let Some(path) = &args.test_teacher {
        let path = path.to_str().ok_or("SFNNv20 validation path is not valid UTF-8")?;
        let mut positions = match args.test_positions.and_then(ValidationPositionCount::limit) {
            None => read_all_teacher_positions(path),
            Some(n) => match args.test_sample {
                TestSampleMode::Random => read_random_teacher_positions(path, n, args.test_seed),
                TestSampleMode::Sequential => read_teacher_positions_prefix(path, n),
            },
        }.map_err(|e| format!("SFNNv20 validation teacher: {e}"))?;
        filter_validation_scores(&mut positions, args.validation_score_drop_abs);
        if positions.is_empty() { return Err("SFNNv20 validation teacher has no positions".into()); }
        Some(positions)
    } else { None };
    // One validation set, architecture and progress table for the entire run.
    let mut validation_cache = ValidationCache::default();
    let mut teacher_threads = cuda_cpp_effective_teacher_threads(args);
    // Leave CPU headroom for CUDA submission and copies while preparing a
    // packed Threat batch. Explicit worker counts always take precedence.
    if packed_layout.is_some() && args.threads.unwrap_or(0) == 0 && teacher_threads > 8 {
        let reserve = if identity_args.batch_size >= 1024 && std::env::var_os("BULLETOU_PACKED_SERIAL_UPLOAD").is_none() {
            1
        } else { 4 };
        teacher_threads -= (teacher_threads - 8).min(reserve);
    }
    let base_config = SfnnTeacherBatchConfig {
        skip_in_check: args.skip_in_check,
        refill_score_drop_abs: (args.score_drop_abs > 0).then_some(args.score_drop_abs),
        teacher: &identity_args.teacher, batch_size: identity_args.batch_size,
        batch_index: 0,
        dataloader_resume_pos: None, layerstack_bucket: layerstack.bucket_kind(),
        buffer_mb: args.buffer_mb, loader_threads: cuda_cpp_effective_loader_threads(args),
        threads: teacher_threads, queue_depth,
        lambda: 1.0, scale: 400.0,
        win_rate_model: !matches!(loss_config, ReferenceLoss::Legacy),
        wrm_target: match loss_config { ReferenceLoss::Legacy => Default::default(), ReferenceLoss::Bce { target, .. } | ReferenceLoss::Wrm { target, .. } => target, ReferenceLoss::Stockfish2026 => stockfish_teacher_target() },
        hard_progress_params: progress, score_drop_abs: None, teacher_shuffle_buffer_batches: 0,
        teacher_shuffle_seed: identity_args.seed, profile_prepare: false, compact_sparse: packed_layout.is_some(),
    };
    let model_active = arch.feature().max_active();
    let ctx = Context::new(identity_args.device).map_err(|e| e.to_string())?;
    if let Some(state) = restored.as_ref() {
        let _lock = lock_summary_for_update(&output).map_err(|e| format!("summary lock: {e}"))?;
        truncate_summary_log_after_checkpoint(&output, (state.epoch as usize, state.superbatch as usize))
            .map_err(|e| format!("SFNNv20 summary rollback: {e}"))?;
    }
    let mut runner = None;
    let mut losses = Vec::new();
    let mut last_saved = previous;
    let mut cached_epoch_args: Option<(usize, Args)> = None;
    let mut global_sb = match (&last_saved, &restored) {
        (Some(path), Some(state)) => restored_superbatches(path, prior_steps, state.superbatch, || {
            preceding_superbatches(args, state.epoch as usize).saturating_add(state.superbatch)
        })?,
        _ => 0,
    };
    let mut last_qat = None;
    let qat_warmup = if args.sfnn_qat_after_warmup {
        cycle.ok_or("sfnn_qat_after_warmup requires one-cycle or wsd")?.warmup_updates()
    } else { 0 };
    let mut next_chunk = 0usize;
    let profile_queue = std::env::var_os("BULLETOU_PROFILE_QUEUE").is_some();
    let pin_sparse = queue_depth <= 8 && std::env::var_os("BULLETOU_PAGEABLE_SPARSE").is_none();
    let transfer = if packed_layout.is_some() && identity_args.batch_size >= 1024
        && std::env::var_os("BULLETOU_PACKED_SERIAL_UPLOAD").is_none() {
        Some(Context::new(identity_args.device).map_err(|e| e.to_string())?)
    } else { None };
    // Submission time misses work completed while waiting for the next
    // teacher batch. Record each step on the compute stream. A start event
    // queued behind the previous step excludes the overlapping upload time.
    let timers = if transfer.is_some() {
        let event = || bulletou_cuda_cpp::Event::new(&ctx).map_err(|e| e.to_string());
        Some([(event()?, event()?), (event()?, event()?)])
    } else { None };
    let mut pending_loss = false;
    let mut queue_times = [0.0_f64; 3];
    let wall_started = std::time::Instant::now();
    let mut train_elapsed = std::time::Duration::ZERO;
    let mut progress_meter = CudaCppProgressMeter::default();
    for (segment_start, segment_end, segment_args, identity) in &segments {
        // A later teacher may have been moved or replaced while earlier epochs ran.
        // Fail before consuming it, rather than at the first checkpoint afterwards.
        if *identity != input_identity(segment_args)? {
            return Err("SFNNv20 teacher changed after schedule preparation".into());
        }
        let saved_position = if *segment_start == 0
            && saved_teacher_name.as_deref() == Some(segment_args.teacher.as_str())
        {
            let (saved, pos) = saved_cursor.as_ref().ok_or("missing SFNNv20 resume cursor")?;
            if saved != identity {
                return Err("SFNNv20 teacher changed while restoring cursor".into());
            }
            Some(*pos)
        } else { None };
        let mut config = base_config.clone();
        config.teacher = &segment_args.teacher;
        config.batch_index = usize::try_from(prior_steps).map_err(|_| "SFNNv20 batch index overflow")?
            .checked_add(*segment_start).ok_or("SFNNv20 batch index overflow")?;
        config.dataloader_resume_pos = Some(saved_position.unwrap_or(
            bulletou_lib::value::TeacherDataloaderPos { byte_offset: 0, plies: 0 }));
        eprintln!("  [teacher] {}: {}", if saved_position.is_some() { "resume" } else { "start" }, segment_args.teacher);
        let result = for_each_cuda_cpp_sfnn_teacher_batch(arch.feature(), &config, segment_end - segment_start, |sample| {
        if profile_queue {
            queue_times[0] += sample.timing.consumer_queue_wait_sec;
            queue_times[1] += sample.timing.producer_load_sec;
            queue_times[2] += sample.timing.producer_prepare_sec;
        }
        let packed24 = sample.packed24;
        let b = sample.batch;
        if runner.is_none() {
            runner = Some(if let Some((width, factorizer)) = packed_layout {
                restored.take();
                make_sfnn2_packed_runner(&ctx, arch, b.layout.batch_size, model_active,
                    identity_args.seed, width, factorizer, args.threat_square_factorize, sfnn2_pair_setting(args)?, packed_restored.take().as_ref())?
            } else {
                make_sfnn2_runner(&ctx, arch, b.layout.batch_size, model_active,
                    identity_args.seed, restored.take().as_ref(), sfnn2_pair_setting(args)?)?
            });
            if args.sfnn_threat_factorizer {
                let partners = args.threat_square_factorize.then(bulletou_lib::game::inputs::threat_square_partners);
                runner.as_ref().unwrap().configure_threat_factors(&ctx, partners,
                    args.threat_pair_virtual_lr_mult, args.threat_square_virtual_lr_mult).map_err(|e| e.to_string())?;
            }
        }
        let step = losses.len() + usize::from(pending_loss) + 1;
        let position = schedule.progress_for_step(step).ok_or("SFNNv20 schedule position missing")?;
        if cached_epoch_args.as_ref().is_none_or(|(epoch, _)| *epoch != position.epoch) {
            let at = args_at_epoch(args, position.epoch)?;
            let r = runner.as_ref().unwrap();
            r.set_ft_i8_clamp(args.ft_i8_clamp).map_err(|e| e.to_string())?;
            if cached_epoch_args.as_ref().is_none_or(|(_, previous)| previous.ft_grad_keep != at.ft_grad_keep) {
                r.set_ft_grad_keep_from_l1(at.ft_grad_keep_from_l1).map_err(|e| e.to_string())?;
                if at.ft_grad_keep_from_l1 && at.ft_grad_keep < 1.0 {
                    eprintln!("  FT sampling uses L1 input gradient norms for both weights and bias");
                }
                r.set_ft_gradient_sampling(&ctx, at.ft_grad_keep, at.teacher_shuffle_seed).map_err(|e| e.to_string())?;
                eprintln!("  SFNNv20 FT gradient sampling: keep={} seed={}", at.ft_grad_keep, at.teacher_shuffle_seed);
            }
            if at.ft_update_interval > 1 { eprintln!("  SFNNv20 FT update interval={}", at.ft_update_interval); }
            r.set_ft_half_moments(&ctx, at.sfnn_ft_fp16_moments).map_err(|e| e.to_string())?;
            r.set_ft_half_gradients(at.sfnn_ft_fp16_grad);
            eprintln!("  SFNNv20 epoch {}: exact integer qvalid, FP16 FT gradients={}, FP16 FT moments={}",
                position.epoch, at.sfnn_ft_fp16_grad, at.sfnn_ft_fp16_moments);
            if args.threat_square_factorize || args.threat_pair_virtual_lr_mult != 1.0 {
                eprintln!("  SFNNv20 Threat factor LR multipliers (base): pair={} square={} enabled={}",
                    args.threat_pair_virtual_lr_mult, at.threat_lr_mult * args.threat_square_virtual_lr_mult, args.threat_square_factorize);
            }
            eprintln!("  SFNNv20 FT LR multipliers: bucket={} threat={} shared=1 bias=1", at.ft_bucket_lr_mult, at.threat_lr_mult);
            eprintln!("  SFNNv20 weight decay: ft={} virtual_ft={} dense={} factorized={} bias=0", at.ft_weight_decay, at.virtual_ft_weight_decay, at.dense_weight_decay, at.factorized_weight_decay);
            cached_epoch_args = Some((position.epoch, at));
        }
        let epoch_args = &cached_epoch_args.as_ref().unwrap().1;
        let completed = prior_steps + step as u64 - 1;
        let dense_qat = epoch_args.sfnn_qat && completed >= qat_warmup;
        if position.batch_in_superbatch == 1 {
            global_sb += 1;
        }
        let ft_qat = dense_qat && global_sb >= args.ft_weight_qat_start_sb;
        let delay_ft = epoch_args.sfnn_qat && !ft_qat;
        if last_qat != Some((dense_qat, ft_qat, delay_ft)) {
            runner.as_ref().unwrap().set_training_ft_qat(!delay_ft);
            eprintln!("  SFNNv20 epoch {} sb {} batch {}: dense QAT={}, FT QAT={}, FT int8 clamp={}",
                position.epoch, position.superbatch, position.batch_in_superbatch,
                dense_qat, ft_qat, epoch_args.sfnn_qat && args.ft_i8_clamp);
            last_qat = Some((dense_qat, ft_qat, delay_ft));
        }
        let lr = schedule.lr_for_step(epoch_args, step - 1, identity_args.batch_size);
        let params = RangerUpdateParams {
            radam: scheduled_radam_params(epoch_args, prior_steps + step as u64, lr)?,
            lookahead_period: if epoch_args.optimizer == OptimizerKind::Ranger { 6 } else { u64::MAX },
            norm_loss_strength: epoch_args.sfnn_norm_loss_strength,
            ..Default::default()
        };
        let r = runner.as_ref().unwrap();
        let (loss_kind, output_inv_scale) = match loss_config {
            ReferenceLoss::Legacy => (ScalarLossKind::BceWithLogits, 1.0),
            ReferenceLoss::Bce { output_inv_scale, .. } => (cuda_cpp_scalar_loss_kind(epoch_args), output_inv_scale),
            ReferenceLoss::Wrm { output_inv_scale, offset, power, .. } => (
                ScalarLossKind::WinRateModel { pow_exp: power, in_offset_over_scaling: offset },
                output_inv_scale,
            ),
            ReferenceLoss::Stockfish2026 => {
                let p = bulletou_lib::stockfish_2026_loss::Params::default();
                (ScalarLossKind::Stockfish2026 { pow_exp: p.pow_exp as f32,
                    in_offset_over_scaling: (p.in_offset / p.in_scaling) as f32 }, (600.0 / p.in_scaling) as f32)
            },
        };
        let train_started = std::time::Instant::now();
        // The producer validates each emitted feature, fills trailing padding
        // with -1 and may retain just the packed representation.
        if b.stm.is_empty() && packed24.is_none() {
            return Err("missing SFNNv20 sparse training inputs".into());
        }
        let input = sfnn2_runner::Batch {
            stm: &b.stm, nstm: &b.nstm, buckets: &b.buckets, targets: &b.targets, entry_weights: &b.weights,
        };
        let global_step = prior_steps + step as u64;
        let clip_due = periodic_ft_clip_due(args.sfnn2_ft_clip_interval, global_step);
        // Checkpoints and validation must always see a completed FT update.
        let boundary = clip_due || position.batch_in_superbatch == position.batches_per_superbatch
            || step == *segment_end;
        r.set_ft_update_interval(epoch_args.ft_update_interval, boundary).map_err(|e| e.to_string())?;
        let flush = boundary || packed24.is_none();
        let bytes = packed24.as_ref().map(|p| p.slices());
        let lrs = scheduled_layer_lrs(epoch_args);
        let adamw = epoch_args.optimizer == OptimizerKind::AdamW;
        if let Some(timers) = &timers {
            timers[step % 2].0.record(&ctx).map_err(|e| e.to_string())?;
        }
        let (previous, current) = if let Some(transfer) = &transfer {
            unsafe { r.step_overlap_packed24(&ctx, transfer, input, params, loss_kind, output_inv_scale,
                dense_qat, lrs, adamw, bytes, pending_loss, flush) }.map_err(|e| e.to_string())?
        } else {
            let loss = unsafe { r.step_mean_packed24(&ctx, input, params, loss_kind, output_inv_scale,
                dense_qat, lrs, adamw, bytes) }.map_err(|e| e.to_string())?;
            (None, Some(loss))
        };
        if let Some(timers) = &timers {
            let (start, end) = &timers[step % 2];
            end.record(&ctx).map_err(|e| e.to_string())?;
            let elapsed = |a: &bulletou_cuda_cpp::Event, b: &bulletou_cuda_cpp::Event| {
                b.elapsed_ms_since(a).map(|ms| std::time::Duration::from_secs_f64(f64::from(ms) / 1000.0))
                    .map_err(|e| e.to_string())
            };
            if previous.is_some() {
                // The loss can be read during backward. Only wait for the
                // previous update after submitting the next batch.
                let (a, b) = &timers[(step - 1) % 2];
                b.synchronize().map_err(|e| e.to_string())?;
                train_elapsed += elapsed(a, b)?;
            }
            if current.is_some() {
                end.synchronize().map_err(|e| e.to_string())?;
                train_elapsed += elapsed(start, end)?;
            }
        } else {
            train_elapsed += train_started.elapsed();
        }
        pending_loss = current.is_none();
        if let Some(packed) = packed24 {
            if pin_sparse { packed.recycle_cuda(b, &ctx); } else { packed.recycle_host(b); }
        }
        if clip_due {
            let before = if args.verbose { Some(r.ft_range_stats(&ctx).map_err(|e| e.to_string())?) } else { None };
            let sample = if args.verbose { validation_positions.as_deref().map(|p| &p[..p.len().min(identity_args.batch_size)]) } else { None };
            let before_metrics = sample.map(|p| validate_reference(r, &ctx, identity_args.batch_size, model_active,
                layerstack, arch.feature(), p, config.hard_progress_params.as_ref(), loss_config, false)).transpose()?;
            let before_fake = sample.map(|p| validate_fake_sample(r, &ctx, identity_args.batch_size, model_active,
                layerstack, arch.feature(), p, config.hard_progress_params.as_ref(), loss_config)).transpose()?;
            let clip_started=std::time::Instant::now();
            r.clip_ft(&ctx).map_err(|e| format!("SFNNv20 periodic FT clip: {e}"))?;
            ctx.synchronize().map_err(|e| e.to_string())?;
            train_elapsed += clip_started.elapsed();
            if let Some(before) = before {
                let after = r.ft_range_stats(&ctx).map_err(|e| e.to_string())?;
                eprintln!("  [ft-clip] epoch {} sb {} batch {} update {} interval={} quantized_exceeded={}->{} raw_exceeded={}->{} max_abs={:.8}->{:.8}",
                    position.epoch, position.superbatch, position.batch_in_superbatch, global_step, args.sfnn2_ft_clip_interval,
                    before.quantized_exceeded, after.quantized_exceeded, before.raw_exceeded, after.raw_exceeded, before.max_abs, after.max_abs);
                if let (Some(p), Some(old)) = (sample, before_metrics) {
                    let new=validate_reference(r, &ctx, identity_args.batch_size, model_active,
                        layerstack, arch.feature(), p, config.hard_progress_params.as_ref(), loss_config, false)?;
                    let new_fake=validate_fake_sample(r, &ctx, identity_args.batch_size, model_active,
                        layerstack, arch.feature(), p, config.hard_progress_params.as_ref(), loss_config)?;
                    let old_fake=before_fake.ok_or("missing pre-clip fake quantization metrics")?;
                    let acc=|v: Option<f64>| v.map_or_else(|| "n/a".to_string(), |v| format!("{v:.7}"));
                    eprintln!("  [ft-clip-validation] positions={} fake_acc={}->{} fake_loss={:.8}->{:.8} qacc={}->{} qloss={:.8}->{:.8}",
                        p.len(),acc(old_fake.accuracy),acc(new_fake.accuracy),old_fake.loss,new_fake.loss,
                        acc(old.quantized_accuracy),acc(new.quantized_accuracy),old.quantized_loss,new.quantized_loss);
                }
            }
        }
        for loss in previous.into_iter().chain(current) {
            if !loss.is_finite() { return Err("non-finite SFNNv20 scheduled loss".into()); }
            losses.push(loss);
        }
        if position.batch_in_superbatch == position.batches_per_superbatch {
            if args.verbose {
                let stat=r.ft_range_stats(&ctx).map_err(|e| e.to_string())?;
                eprintln!("  [ft-weights] epoch {} sb {} total={} raw_exceeded={} quantized_exceeded={} max_abs={:.8}",
                    position.epoch,position.superbatch,stat.total,stat.raw_exceeded,stat.quantized_exceeded,stat.max_abs);
            }
            let [clipped, nan] = ctx.take_ft_half_grad_counts().map_err(|e| e.to_string())?;
            if clipped != 0 { eprintln!("  WARN: {clipped} scaled FT gradients exceeded FP16 range in this superbatch and were clipped"); }
            if nan != 0 { eprintln!("  WARN: {nan} scaled FT gradients were NaN in this superbatch and remain NaN"); }
            let [clipped, nan] = r.take_ft_half_moment_counts(&ctx).map_err(|e| e.to_string())?;
            if clipped != 0 { eprintln!("  WARN: {clipped} scaled FT optimizer moments exceeded FP16 range and were clipped"); }
            if nan != 0 { eprintln!("  WARN: {nan} scaled FT optimizer moments were NaN and remain NaN"); }
            let run_positions = step.saturating_mul(identity_args.batch_size);
            let stats = progress_meter.sample(run_positions, wall_started.elapsed().as_secs_f64(), train_elapsed.as_secs_f64());
            print_cuda_cpp_superbatch_progress_with_lr(Some(position), identity_args.batch_size,
                schedule.display_positions(run_positions), stats, Some(lr));
            if profile_queue {
                eprintln!("  [queue] wait={:.3}s producer_load={:.3}s producer_prepare={:.3}s",
                    queue_times[0], queue_times[1], queue_times[2]);
                queue_times = [0.0; 3];
            }
        }
        if let Some(chunk) = schedule.chunks.get(next_chunk).filter(|c| c.cumulative_steps == step) {
            next_chunk += 1;
            // Match SFNN2's Stockfish-style FT clipping schedule. Clip the live
            // model before both checkpointing and validation, including when
            // the end of an epoch is not a checkpoint boundary.
            clip_scheduled_epoch_end(args, chunk.epoch, chunk.superbatch, r, &ctx)?;
            let cursor = sample.dataloader_pos.unwrap_or(bulletou_lib::value::TeacherDataloaderPos { byte_offset: 0, plies: 0 });
            let log = CudaCppCheckpointLog {
                epoch: chunk.epoch, superbatch: chunk.superbatch, curr_batch: chunk.batches_per_superbatch,
                prior_positions: schedule.prior_positions, train_steps: step, test_metrics: None,
                lr_start: schedule.lr_for_step(epoch_args, step - chunk.batches_per_superbatch, identity_args.batch_size),
                lr_end: lr, dataloader_pos: cursor,
            };
            let validate = chunk.run_validation || chunk.run_quantized_validation;
            let mut evaluate = || -> Result<ReferenceValidation, String> {
                let positions = validation_positions.as_deref().ok_or("SFNNv20 validation teacher missing")?;
                if args.verbose {
                    validate_reference(r, &ctx, identity_args.batch_size, model_active,
                        layerstack, arch.feature(), positions, config.hard_progress_params.as_ref(), loss_config, true)
                } else {
                    validation_cache.evaluate(r, &ctx, identity_args.batch_size, model_active,
                        layerstack, arch.feature(), positions, config.hard_progress_params.as_ref(), loss_config,
                        chunk.run_validation, chunk.run_quantized_validation)
                }
                .map_err(|e| format!("SFNNv20 validation failed: {e}"))
            };
            let mut pending_metrics = None;
            let dir = if chunk.save_checkpoint {
                let cursor = sample.dataloader_pos.ok_or("SFNNv20 teacher cursor missing at checkpoint")?;
                let dir = if packed_layout.is_some() {
                    if *identity != input_identity(segment_args)? {
                        return Err("teacher or progress.bin changed; packed checkpoint not saved".into());
                    }
                    let saved_cursor = serde_json::to_vec(&SavedCursor { identity: identity.clone(),
                        cursor: sfnn2_cursor::encode(cursor).map_err(str::to_owned)?.to_vec() }).map_err(|e| e.to_string())?;
                    let state = r.packed_checkpoint(&ctx, chunk.epoch as u64, chunk.superbatch as u64,
                        prior_steps + step as u64, saved_cursor).map_err(|e| e.to_string())?;
                    // The snapshot owns all host tensors. Keep CUDA on this
                    // thread and join the writer even on validation failure.
                    let save = move || write_numbered_checkpoint_impl(epoch_args, segment_args,
                        &state.dense, Some(&state), global_sb, log, None, |path| export_packed_nn_bin(path, &state, arch));
                    if validate && !args.verbose {
                        std::thread::scope(|scope| {
                            let writer = scope.spawn(save);
                            pending_metrics = Some(evaluate());
                            writer.join().map_err(|_| "SFNNv20 checkpoint writer panicked".to_string())?
                        })?
                    } else {
                        save()?
                    }
                } else {
                    let state = make_checkpoint(segment_args, arch, identity, r, &ctx, model_active, cursor,
                        chunk.epoch as u64, chunk.superbatch as u64, prior_steps + step as u64)?;
                    write_numbered_checkpoint_impl(epoch_args, segment_args, &state, None, global_sb, log, None, |path| {
                        let mut weights = state.snapshot.weights.clone();
                        clip_export_ft(&mut weights[0], arch.rows(), 1629, arch.width(),
                            if arch.is_cyf() { sfnn2_file::FT_ROWS } else { arch.rows() })?;
                        export_nn_bin(path, &weights, arch)
                    })?
                };
                last_saved = Some(dir.clone());
                Some(dir)
            } else { None };
            if validate {
                let metrics = pending_metrics.unwrap_or_else(evaluate)?;
                print_sfnn2_scheduled_validation(chunk.epoch, chunk.superbatch, metrics,
                    chunk.run_validation, chunk.run_quantized_validation);
                if let Some(d) = metrics.diagnostics {
                    println!("  [loss-diagnostics] epoch {} sb {} positions={} target_entropy={:.8} float_excess={:.8} quantized_excess={:.8} float_mean_abs_logit={:.6} quantized_mean_abs_logit={:.6} quantized_probability_mae={:.6}",
                        chunk.epoch, chunk.superbatch, metrics.positions, d.target_entropy,
                        metrics.loss - d.target_entropy, metrics.quantized_loss - d.target_entropy,
                        d.float_mean_abs_logit, d.quantized_mean_abs_logit, d.quantized_probability_mae);
                    let display = |v: Option<f64>| v.map_or_else(|| "n/a".to_string(), |v| format!("{v:.6}"));
                    println!("  [loss-diagnostics-sign] teacher_non_neutral={} disagreement={} disagreement_loss={} agreement_loss={}",
                        d.non_neutral, d.sign_disagreement, display(d.sign_disagreement_loss), display(d.sign_agreement_loss));
                }
                if let Some(dir) = dir {
                    update_sfnn2_checkpoint_metrics(&dir, &output, chunk.epoch, chunk.superbatch, metrics,
                        chunk.run_validation, chunk.run_quantized_validation)?;
                } else {
                    append_sfnn2_validation_summary(epoch_args, log, metrics, chunk.run_validation, chunk.run_quantized_validation)?;
                }
            }
        }
        Ok(())
    });
        result.map_err(|e| match &last_saved {
            Some(path) => format!("last checkpoint saved at {}; {e}", path.display()),
            None => e,
        })?;
        if losses.len() != *segment_end { return Err("SFNNv20 teacher ended before the scheduled segment".into()); }
    }
    if losses.len() != schedule.total_steps { return Err("SFNNv20 teacher ended before the scheduled steps".into()); }
    Ok(losses)
}

#[derive(Debug, Clone, Copy)]
pub(super) struct ReferenceValidation {
    pub positions: usize,
    pub decisive: usize,
    pub accuracy: Option<f64>,
    pub quantized_accuracy: Option<f64>,
    pub loss: f64,
    pub quantized_loss: f64,
    diagnostics: Option<LossDiagnostics>,
}

#[derive(Debug, Clone, Copy)]
struct LossDiagnostics {
    target_entropy: f64,
    float_mean_abs_logit: f64,
    quantized_mean_abs_logit: f64,
    quantized_probability_mae: f64,
    non_neutral: usize,
    sign_disagreement: usize,
    sign_disagreement_loss: Option<f64>,
    sign_agreement_loss: Option<f64>,
}

pub(super) fn run(args: &ReferenceArgs) -> Result<ReferenceReport, String> {
    let reference_arch = ReferenceArch::parse(&args.arch)?;
    if args.steps == 0 || args.batch_size == 0 || args.batch_size > 65_536 || !args.lr.is_finite() || args.lr <= 0.0 {
        return Err(
            "steps and batch-size must be positive (batch-size <= 65536), and lr must be finite and positive".into()
        );
    }
    if args.test_teacher.is_some() && args.test_positions == 0 {
        return Err("test-positions must be positive".into());
    }
    if args.validation_every > 0 && args.test_teacher.is_none() {
        return Err("validation-every requires test-teacher".into());
    }
    if (args.checkpoint_every > 0) != args.checkpoint_dir.is_some() {
        return Err("checkpoint-every and checkpoint-dir must be specified together".into());
    }
    if args.checkpoint_dir.as_ref().is_some_and(|p| !p.is_dir()) {
        return Err("checkpoint-dir must be an existing directory".into());
    }
    if args.nn_bin_out.is_some() && (args.checkpoint_out.is_none() || args.nn_bin_out == args.checkpoint_out) {
        return Err("nn.bin output requires a distinct checkpoint path".into());
    }
    for path in [&args.checkpoint_out, &args.nn_bin_out].into_iter().flatten() {
        let mut partial = path.as_os_str().to_os_string();
        partial.push(".partial");
        if path.exists() || Path::new(&partial).exists() {
            return Err(format!("output already exists: {}", path.display()));
        }
        let parent = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
        if !parent.is_dir() {
            return Err(format!("output parent directory does not exist: {}", path.display()));
        }
    }
    let identity = if args.checkpoint_out.is_some() || args.checkpoint_dir.is_some() || args.resume_from.is_some() {
        Some(input_identity(args)?)
    } else {
        None
    };
    if let Some(id) = identity.as_ref() {
        check_checkpoint_cursor_size(id)?;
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
            || state.shape.rows != reference_arch.rows() + 1629
            || state.shape.width != reference_arch.width()
            || state.shape.stacks != reference_arch.stacks()
            || state.snapshot.weights.len() != 10
            || state.snapshot.ft_factorizer
                != Some(sfnn2_ft::Factorizer { base: reference_arch.rows(), virtual_rows: 1629, alpha: 1.0 })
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
        .ok_or("SFNNv20 reference step count overflow")?;
    if let Some(dir) = &args.checkpoint_dir {
        let end = prior_steps + args.steps as u64;
        let advance = args.checkpoint_every - (prior_steps % args.checkpoint_every);
        let mut next = prior_steps.checked_add(advance);
        while let Some(step) = next.filter(|&step| step <= end) {
            if !(step == end && args.checkpoint_out.is_some()) {
                let path = dir.join(format!("step{step:012}.state"));
                if args.checkpoint_out.as_ref() == Some(&path) || args.nn_bin_out.as_ref() == Some(&path) {
                    return Err(format!("periodic checkpoint conflicts with final output: {}", path.display()));
                }
                let mut partial = path.as_os_str().to_os_string();
                partial.push(".partial");
                if path.exists() || Path::new(&partial).exists() {
                    return Err(format!("periodic checkpoint already exists: {}", path.display()));
                }
            }
            next = step.checked_add(args.checkpoint_every);
        }
    }
    let progress = read_sfnn_progress_params_from_progress_bin(&args.progress_bin)?;
    let layerstack = reference_arch.layerstack()?;
    let validation_positions = if let Some(path) = &args.test_teacher {
        let mut positions = read_teacher_positions_prefix(path, args.test_positions)
            .map_err(|e| format!("validation teacher {path}: {e}"))?;
        filter_validation_scores(&mut positions, args.validation_score_drop_abs);
        if positions.is_empty() {
            return Err("validation teacher has no positions".into());
        }
        Some(positions)
    } else {
        None
    };
    let config = SfnnTeacherBatchConfig {
        skip_in_check: false,
        refill_score_drop_abs: None,
        teacher: &args.teacher,
        batch_size: args.batch_size,
        batch_index: usize::try_from(prior_steps).map_err(|_| "reference batch index overflow")?,
        dataloader_resume_pos: restored.as_ref().map(|(_, pos)| *pos),
        layerstack_bucket: layerstack.bucket_kind(),
        buffer_mb: 16,
        loader_threads: 1,
        threads: 1,
        queue_depth: 1,
        lambda: 1.0,
        scale: 400.0,
        win_rate_model: false,
        wrm_target: Default::default(),
        hard_progress_params: Some(progress),
        score_drop_abs: (args.score_drop_abs > 0).then_some(args.score_drop_abs),
        teacher_shuffle_buffer_batches: 0,
        teacher_shuffle_seed: args.seed,
        profile_prepare: false, compact_sparse: false,
    };
    let ctx = Context::new(args.device).map_err(|e| e.to_string())?;
    let mut runner: Option<sfnn2_runner::Runner> = None;
    let mut losses = Vec::new();
    let mut validation = None;
    let mut validation_steps = Vec::new();
    let mut validation_history = Vec::new();
    let mut probes: Option<Vec<Probe>> = None;
    let mut last_saved_path: Option<PathBuf> = None;
    let run_result = for_each_cuda_cpp_sfnn_teacher_batch(reference_arch.feature(), &config, args.steps, |sample| {
        let cursor = sample.dataloader_pos;
        let b = sample.batch;
        if runner.is_none() {
            let state = restored.take().map(|(state, _)| state);
            runner = Some(make_sfnn2_runner(&ctx, reference_arch, b.layout.batch_size, b.layout.max_active,
                args.seed, state.as_ref(), false)?);
        }
        if args.trace_updates && probes.is_none() {
            probes = Some(make_update_probes(runner.as_ref().unwrap(), &ctx, &b, reference_arch)?);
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
            return Err("non-finite SFNNv20 reference loss".into());
        }
        losses.push(loss);
        let step = prior_steps + losses.len() as u64;
        println!("[sfnn2-reference] step {step} (run {}/{}) loss={loss:.8}", losses.len(), args.steps);
        let is_final = losses.len() == args.steps;
        if args.trace_updates && (losses.len() == 1 || is_final) {
            let count = args.batch_size.min(64) * reference_arch.width();
            let offsets = (0..count).collect::<Vec<_>>();
            let samples = runner.as_ref().unwrap().probe_ft_outputs(&ctx, &offsets).map_err(|e| e.to_string())?;
            let nonzero = samples.iter().filter(|&&x| x != 0.0).count();
            println!("[sfnn2-reference sampled-ft] step={step} nonzero={nonzero}/{count}");
        }
        let periodic = args.checkpoint_every > 0 && step % args.checkpoint_every == 0;
        let save_path = if is_final && args.checkpoint_out.is_some() {
            args.checkpoint_out.clone()
        } else if periodic {
            Some(args.checkpoint_dir.as_ref().unwrap().join(format!("step{step:012}.state")))
        } else {
            None
        };
        if let Some(path) = save_path {
            let cursor = cursor.ok_or("teacher format did not supply a checkpoint cursor")?;
            save_reference_checkpoint(
                args,
                reference_arch,
                identity.as_ref().ok_or("missing reference input identity")?,
                runner.as_ref().unwrap(),
                &ctx,
                b.layout.max_active,
                cursor,
                step,
                &path,
            )?;
            last_saved_path = Some(path);
        }
        if let Some(positions) = validation_positions.as_deref() {
            if is_final || (args.validation_every > 0 && step % args.validation_every == 0) {
                let v = validate_reference(
                    runner.as_ref().unwrap(),
                    &ctx,
                    args.batch_size,
                    b.layout.max_active,
                    layerstack,
                    reference_arch.feature(),
                    positions,
                    config.hard_progress_params.as_ref(),
                    ReferenceLoss::Legacy,
                    false,
                )?;
                print_reference_validation(step, v);
                validation = Some(v);
                validation_steps.push(step);
                validation_history.push(v);
            }
        }
        Ok(())
    });
    run_result.map_err(|e| match &last_saved_path {
        Some(path) => format!("last checkpoint saved at {}; {e}", path.display()),
        None => e,
    })?;
    if losses.len() != args.steps {
        let error = format!("teacher produced {} of {} requested steps", losses.len(), args.steps);
        return Err(match &last_saved_path {
            Some(path) => format!("last checkpoint saved at {}; {error}", path.display()),
            None => error,
        });
    }
    let r = runner.as_ref().ok_or("missing SFNNv20 reference runner")?;
    let trace = if let Some(probes) = probes.as_deref() {
        let stats = read_update_probes(r, &ctx, probes)?;
        for s in &stats {
            println!(
                "[sfnn2-reference sampled-update] {} changed={}/{} max_abs_delta={:.9}",
                s.name, s.changed, s.total, s.max_abs_delta
            );
        }
        stats
    } else {
        Vec::new()
    };
    if let Some(nn_path) = &args.nn_bin_out {
        let path = args.checkpoint_out.as_ref().ok_or("nn.bin requires a checkpoint")?;
        // Keep the live training state unchanged, including between scheduled saves.
        let mut export_weights = r
            .download_weights(&ctx)
            .map_err(|e| format!("checkpoint saved at {}; export readback failed: {e}", path.display()))?;
        clip_export_ft(&mut export_weights[0], reference_arch.rows(), 1629, reference_arch.width(),
            if reference_arch.is_cyf() { sfnn2_file::FT_ROWS } else { reference_arch.rows() })
            .map_err(|e| format!("checkpoint saved at {}; FT export clip failed: {e}", path.display()))?;
        export_nn_bin(nn_path, &export_weights, reference_arch)
            .map_err(|e| format!("checkpoint saved at {}; nn.bin export failed: {e}", path.display()))?;
        println!("[sfnn2-reference] nn.bin saved: {}", nn_path.display());
    }
    Ok(ReferenceReport {
        steps: losses.len(),
        first_loss: losses[0],
        last_loss: *losses.last().unwrap(),
        validation,
        validation_steps,
        validation_history,
        trace,
    })
}

/// Project effective FT weights on a detached export copy. The factorizer is
/// applied only to piece rows; virtual rows and the live model are unchanged.
fn clip_export_ft(ft: &mut [f32], physical: usize, virtual_rows: usize, width: usize, factorized_rows: usize) -> Result<(), String> {
    let rows = physical.checked_add(virtual_rows).ok_or("FT export shape overflow")?;
    if virtual_rows == 0 || width == 0 || factorized_rows > physical || rows.checked_mul(width) != Some(ft.len()) {
        return Err("invalid FT export shape".into());
    }
    let limit = 127.0 / 256.0;
    for row in 0..physical {
        for col in 0..width {
            let i = row * width + col;
            let shared = if row < factorized_rows { ft[(physical + row % virtual_rows) * width + col] } else { 0.0 };
            let effective = ft[i] + shared;
            if !effective.is_finite() || !shared.is_finite() {
                return Err("non-finite FT export weight".into());
            }
            ft[i] = effective.clamp(-limit, limit) - shared;
        }
    }
    Ok(())
}

fn make_update_probes(
    runner: &sfnn2_runner::Runner,
    ctx: &Context,
    batch: &bulletou_lib::value::FastBatchHost,
    arch: ReferenceArch,
) -> Result<Vec<Probe>, String> {
    let mut pieces = BTreeSet::new();
    let mut threats = BTreeSet::new();
    let mut ek = BTreeSet::new();
    for &i in batch.stm.iter().chain(&batch.nstm) {
        if i < 0 {
            continue;
        }
        let i = i as usize;
        if i < 73_305 && pieces.len() < 8 {
            pieces.insert(i);
        } else if arch.is_cyf() && (73_305..290_025).contains(&i) && threats.len() < 8 {
            threats.insert(i);
        } else if arch.is_cyf() && (290_025..291_321).contains(&i) && ek.len() < 8 {
            ek.insert(i);
        }
    }
    let width = arch.width();
    let cells =
        |rows: &BTreeSet<usize>| rows.iter().flat_map(|&row| row * width..(row + 1) * width).collect::<Vec<_>>();
    let virtual_rows: BTreeSet<usize> = pieces.iter().map(|&row| arch.rows() + row % 1629).collect();
    let bucket = *batch.buckets.first().ok_or("empty batch for update probes")? as usize;
    let mut specs = vec![("FT-piece", 0, cells(&pieces)), ("FT-shared", 0, cells(&virtual_rows))];
    if arch.is_cyf() {
        specs.push(("FT-threat", 0, cells(&threats)));
        if arch.ek_rows() != 0 { specs.push(("FT-CYF_EK", 0, cells(&ek))); }
    }
    specs.push(("L1-bucket", 2, (bucket * 16 * width..(bucket + 1) * 16 * width).collect()));
    specs.push(("L1-shared", 8, (0..16 * width).collect()));
    specs.push(("L2-bucket", 4, (bucket * 1024..(bucket + 1) * 1024).collect()));
    specs.push(("output-bucket", 6, (bucket * 96..(bucket + 1) * 96).collect()));
    specs
        .into_iter()
        .map(|(name, group, offsets)| {
            let before = runner.probe_weights(ctx, group, &offsets).map_err(|e| e.to_string())?;
            Ok(Probe { name, group, offsets, before })
        })
        .collect()
}

fn read_update_probes(
    runner: &sfnn2_runner::Runner,
    ctx: &Context,
    probes: &[Probe],
) -> Result<Vec<TraceSummary>, String> {
    probes
        .iter()
        .map(|p| {
            let after = runner.probe_weights(ctx, p.group, &p.offsets).map_err(|e| e.to_string())?;
            let mut changed = 0;
            let mut max_abs_delta = 0.0_f32;
            for (&a, &b) in p.before.iter().zip(&after) {
                if a != b {
                    changed += 1;
                }
                max_abs_delta = max_abs_delta.max((a - b).abs());
            }
            Ok(TraceSummary { name: p.name, changed, total: after.len(), max_abs_delta })
        })
        .collect()
}

fn save_reference_checkpoint(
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

fn make_checkpoint(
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

/// Publish the state and metadata before attempting nn.bin export. This helper
/// is shared with the forthcoming scheduled runner; it never changes the live
/// training weights and never replaces an existing complete checkpoint.
#[allow(dead_code)]
fn write_numbered_checkpoint(
    args: &Args,
    identity_args: &ReferenceArgs,
    state: &sfnn2_checkpoint::Checkpoint,
    log: CudaCppCheckpointLog,
    quantized_metrics: Option<TestMetrics>,
    export: impl FnOnce(&Path) -> Result<(), String>,
) -> Result<PathBuf, String> {
    let completed = preceding_superbatches(args, log.epoch) + log.superbatch as u64;
    write_numbered_checkpoint_impl(args, identity_args, state, None, completed, log, quantized_metrics, export)
}

fn write_numbered_checkpoint_impl(
    args: &Args,
    identity_args: &ReferenceArgs,
    state: &sfnn2_checkpoint::Checkpoint,
    packed: Option<&bulletou_cuda_cpp::sfnn2_packed_checkpoint::PackedCheckpoint>,
    completed_sb: u64,
    log: CudaCppCheckpointLog,
    quantized_metrics: Option<TestMetrics>,
    export: impl FnOnce(&Path) -> Result<(), String>,
) -> Result<PathBuf, String> {
    if packed.is_some_and(|p| &p.dense != state) {
        return Err("packed and dense checkpoint metadata differ".into());
    }
    if !matches!(args.train_arch(), Some(TrainArch::Sfnn2(_))) {
        return Err("SFNNv20 checkpoint requires an SFNNv20 training architecture".into());
    }
    if state.epoch != log.epoch as u64 || state.superbatch != log.superbatch as u64 {
        return Err("SFNNv20 checkpoint position differs from log position".into());
    }
    if log.superbatch == 0 || log.superbatch > configured_epoch_superbatches(args, log.epoch)
        || args.lambda != 1.0 || !log.lr_start.is_finite() || log.lr_start <= 0.0
        || !log.lr_end.is_finite() || log.lr_end <= 0.0
    {
        return Err("invalid SFNNv20 checkpoint schedule, lambda or learning rate".into());
    }
    let epoch_args = args_at_epoch(args, log.epoch)?;
    if args.cuda_cpp_train_steps.is_some() || epoch_args.batches_per_update != 1
        || log.curr_batch != effective_batches_per_superbatch(&epoch_args)?
    {
        return Err("SFNNv20 numbered checkpoint must be at a complete superbatch with one batch per update".into());
    }
    let saved: SavedCursor = serde_json::from_slice(&state.teacher_cursor)
        .map_err(|_| "SFNNv20 checkpoint input identity is missing or invalid".to_string())?;
    let cursor = sfnn2_cursor::decode(&saved.cursor).map_err(str::to_owned)?;
    if cursor != log.dataloader_pos || saved.identity != input_identity(identity_args)? {
        return Err("SFNNv20 checkpoint teacher cursor or input identity differs".into());
    }
    let expected_arch = args.train_arch().unwrap().cli_name();
    let reference_arch = ReferenceArch::parse(&identity_args.arch)?;
    let requested_packed = args.sfnn_threat_width.is_some() || args.sfnn_threat_factorizer;
    if requested_packed != packed.is_some() || packed.is_some_and(|p|
        !reference_arch.is_cyf() || p.ft.shape.threat_width != args.sfnn_threat_width.unwrap_or(reference_arch.width()) ||
        p.ft.shape.threat_square_factorize != args.threat_square_factorize ||
        p.ft.shape.threat_factorizer != args.sfnn_threat_factorizer || p.ft.shape.piece_rows != sfnn2_file::FT_ROWS ||
        p.ft.shape.ek_rows != reference_arch.ek_rows() || p.ft.shape.shared_piece_rows != 1629) {
        return Err("SFNNv20 checkpoint Threat layout differs from its settings".into());
    }
    if !identity_args.arch.eq_ignore_ascii_case(&expected_arch)
        || args.teacher != identity_args.teacher
        || args.sfnn_progress_bin.as_deref().unwrap_or(Path::new("")) != identity_args.progress_bin
        || effective_batch_size(args) != state.shape.batch
        || state.shape.active != reference_arch.feature().max_active()
        || state.shape.rows != if packed.is_some() { 1 } else { reference_arch.rows() + 1629 }
        || state.shape.width != reference_arch.width()
        || state.shape.stacks != reference_arch.stacks()
        || state.snapshot.weights.len() != if sfnn2_pair_setting(args)? { 12 } else { 10 }
        || state.snapshot.ft_factorizer != if packed.is_some() { None } else { Some(sfnn2_ft::Factorizer {
            base: reference_arch.rows(), virtual_rows: 1629, alpha: 1.0,
        }) }
    {
        return Err("SFNNv20 checkpoint settings do not match its input identity".into());
    }
    if state.shape.batch == 0 || args.batches_per_update != 1 || log.prior_positions % state.shape.batch != 0
        || (log.prior_positions / state.shape.batch).checked_add(log.train_steps)
            .and_then(|n| u64::try_from(n).ok()) != Some(state.optimizer_step)
    {
        return Err("SFNNv20 checkpoint update count does not match recorded positions (batches_per_update must be 1)".into());
    }
    let recorded_positions = log.train_steps.checked_mul(state.shape.batch)
        .and_then(|n| log.prior_positions.checked_add(n)).and_then(|n| u64::try_from(n).ok());
    if state.optimizer_step == 0 || state.optimizer_step.checked_mul(state.shape.batch as u64) != recorded_positions
        || recorded_positions.is_none() {
        return Err("SFNNv20 checkpoint position count is invalid or overflows".into());
    }
    if log.test_metrics.into_iter().chain(quantized_metrics).any(|m|
        !m.accuracy.is_finite() || !(0.0..=1.0).contains(&m.accuracy) || !m.loss.is_finite()) {
        return Err("SFNNv20 checkpoint validation metrics are invalid".into());
    }
    let (output, name, dir, tmp) = prepare_cuda_cpp_numbered_checkpoint_dir(args, log.epoch, log.superbatch)?;
    let write_result = (|| -> Result<(), String> {
        if let Some(packed) = packed {
            packed.save_new(&tmp.join("state.bin"))
        } else {
            state.save_new(&tmp.join("state.bin"))
        }.map_err(|e| format!("failed to save SFNNv20 checkpoint state: {e}"))?;
        std::fs::write(tmp.join("dataloader_pos.txt"), format!("{},{}\n", cursor.byte_offset, cursor.plies))
            .map_err(|e| format!("failed to save SFNNv20 teacher cursor: {e}"))?;
        std::fs::write(tmp.join("teacher.txt"), format!("{}\n", args.teacher))
            .map_err(|e| format!("failed to save SFNNv20 teacher name: {e}"))?;
        if let Some(cycle) = GlobalCycle::from_args(args)? {
            std::fs::write(tmp.join(if cycle.wsd.is_some() { "wsd.json" } else { "one-cycle.json" }), serde_json::to_vec(&cycle).map_err(|e| e.to_string())?)
                .map_err(|e| format!("failed to save LR cycle settings: {e}"))?;
        }
        std::fs::write(tmp.join("sfnn2-optimizer.txt"), format!("{}\n", args.optimizer.cli_name()))
            .map_err(|e| format!("failed to save SFNNv20 optimizer identity: {e}"))?;
        std::fs::write(tmp.join("sfnn2-loss.txt"), format!("{}\n", args.loss.as_deref().unwrap_or("bce")))
            .map_err(|e| format!("failed to save SFNNv20 loss identity: {e}"))?;
        std::fs::write(tmp.join(CHECKPOINT_EPOCH_SUPERBATCHES_NAME),
            format!("{}\n", configured_epoch_superbatches(args, log.epoch)))
            .map_err(|e| format!("failed to save SFNNv20 epoch length: {e}"))?;
        std::fs::write(tmp.join(CHECKPOINT_COMPLETED_SB), format!("{completed_sb}\n"))
            .map_err(|e| format!("failed to save SFNNv20 cumulative superbatch count: {e}"))?;
        std::fs::write(tmp.join(CHECKPOINT_BATCHES_PER_SUPERBATCH), format!("{}\n", log.curr_batch))
            .map_err(|e| format!("failed to save SFNNv20 superbatch length: {e}"))?;
        std::fs::write(tmp.join("learn.log"), format!("{LEARN_LOG_HEADER}\n{}", sfnn2_learn_log_row(args, log, quantized_metrics)))
            .map_err(|e| format!("failed to save SFNNv20 learn log: {e}"))?;
        if !identity_args.progress_bin.as_os_str().is_empty() {
            std::fs::copy(&identity_args.progress_bin, tmp.join("progress.bin"))
                .map_err(|e| format!("failed to save SFNNv20 progress.bin: {e}"))?;
        }
        let saved_progress = if identity_args.progress_bin.as_os_str().is_empty() { (0,0) } else { progress_fingerprint(&tmp.join("progress.bin"))? };
        if saved_progress != (saved.identity.progress_size, saved.identity.progress_hash)
            || input_identity(identity_args)? != saved.identity
        {
            return Err("SFNNv20 teacher or progress.bin changed while saving".into());
        }
        write_build_info_file(&tmp).map_err(|e| format!("failed to save SFNNv20 build information: {e}"))?;
        if let Some(settings) = &args.settings_file {
            std::fs::copy(settings, tmp.join("bulletou-settings.json"))
                .map_err(|e| format!("failed to save SFNNv20 settings: {e}"))?;
        }
        Ok(())
    })();
    if let Err(error) = write_result {
        return Err(format!("{error}; checkpoint staging directory remains at {}", tmp.display()));
    }
    if let Err(error) = commit_checkpoint_then_export(&tmp, &dir, export) {
        if is_complete_checkpoint_dir(&dir) {
            if let Err(summary_error) = append_cuda_cpp_direct_checkpoint_summary(&output, &name, args) {
                return Err(format!("{error}; checkpoint summary update also failed: {summary_error}"));
            }
        }
        return Err(error);
    }
    append_cuda_cpp_direct_checkpoint_summary(&output, &name, args)
        .map_err(|e| format!("checkpoint state and nn.bin saved at {}; summary update failed: {e}", dir.display()))?;
    Ok(dir)
}

fn sfnn2_learn_log_row(args: &Args, log: CudaCppCheckpointLog, quantized: Option<TestMetrics>) -> String {
    let metrics = |value: Option<TestMetrics>| value.map_or_else(
        || ("-".to_string(), "-".to_string()),
        |m| (format!("{:.6}", m.accuracy), format!("{:.6}", m.loss)),
    );
    let (accuracy, loss) = metrics(log.test_metrics);
    let (qaccuracy, qloss) = metrics(quantized);
    let positions = log.prior_positions.saturating_add(log.train_steps.saturating_mul(effective_batch_size(args)));
    // Both summary and checkpoint rows must preserve small LR values exactly.
    format!("{}-{},{},{},{},{},{},{},{},{},{},{:.6},{},{}\n",
        args.eval_type().cli_name(), args.train_arch().unwrap().cli_name(), log.epoch, log.superbatch,
        log.curr_batch, accuracy, loss, qaccuracy, qloss, log.lr_start, log.lr_end, args.lambda,
        positions, csv_escape(&resolve_teacher_for_log(&args.teacher)))
}

/// Validate every independently stored resume position and sidecar before the
/// scheduled runner uses a numbered checkpoint.
#[allow(dead_code)]
fn load_numbered_checkpoint(dir: &Path, args: &ReferenceArgs) -> Result<sfnn2_checkpoint::Checkpoint, String> {
    let (state, _) = load_numbered_checkpoint_impl(dir, args, None)?;
    Ok(state)
}

fn load_numbered_checkpoint_impl(dir: &Path, args: &ReferenceArgs, packed_layout: Option<(usize, bool)>)
    -> Result<(sfnn2_checkpoint::Checkpoint, Option<bulletou_cuda_cpp::sfnn2_packed_checkpoint::PackedCheckpoint>), String> {
    if !is_complete_checkpoint_dir(dir) {
        return Err(format!("incomplete SFNNv20 checkpoint {}", dir.display()));
    }
    let (epoch, superbatch) = dir.file_name().and_then(|n| n.to_str()).and_then(parse_checkpoint_dir_name)
        .ok_or_else(|| format!("invalid SFNNv20 checkpoint directory {}", dir.display()))?;
    let arch = ReferenceArch::parse(&args.arch)?;
    let expected_size = 12 + arch.name().len() + 4 + 2*arch.width() + arch.rows()*arch.width()
        + arch.stacks()*(4 + 16*4 + 16*arch.width() + arch.h2()*4 + 32*arch.h2() + 4 + 32+2*arch.h2());
    let legacy_size = expected_size - ("SFNNV20".len() - "SFNN2".len());
    let compact_size = packed_layout.and_then(|(width, _)| {
        if width == 0 || width >= arch.width() || width % 2 != 0 { return None; }
        Some(expected_size - bulletou_lib::sfnn2_threat::THREAT_ROWS * (arch.width() - width)
            + format!(",ThreatWidth={width}").len())
    });
    match std::fs::metadata(dir.join("nn.bin")) {
        Ok(metadata) if !metadata.is_file() || (metadata.len() != expected_size as u64 && metadata.len() != legacy_size as u64
            && compact_size.is_none_or(|size| metadata.len() != size as u64)) =>
            return Err("SFNNv20 checkpoint nn.bin has an invalid size".into()),
        Ok(_) => {},
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}, // Export failure must not lose the saved training state.
        Err(error) => return Err(format!("SFNNv20 nn.bin: {error}")),
    }
    let identity = input_identity(args)?;
    let sidecar_progress = if args.progress_bin.as_os_str().is_empty() { (0,0) } else { progress_fingerprint(&dir.join("progress.bin"))? };
    if sidecar_progress != (identity.progress_size, identity.progress_hash)
        || saved_epoch_superbatches(dir, epoch).is_none_or(|count| superbatch == 0 || superbatch > count)
    {
        return Err("SFNNv20 checkpoint progress.bin or epoch length does not match".into());
    }
    let packed = if let Some((width, factorizer)) = packed_layout {
        let shape = bulletou_cuda_cpp::sfnn2_packed_checkpoint::peek_ft_shape(&dir.join("state.bin"))
            .map_err(|e| format!("SFNNv20 packed checkpoint header: {e}"))?;
        if shape.threat_width != width || shape.threat_factorizer != factorizer {
            return Err("SFNNv20 packed checkpoint Threat layout differs".into());
        }
        Some(bulletou_cuda_cpp::sfnn2_packed_checkpoint::PackedCheckpoint::load(&dir.join("state.bin"))
            .map_err(|e| format!("SFNNv20 packed checkpoint state: {e}"))?)
    } else { None };
    let state = if let Some(p) = &packed { p.dense.clone() } else {
        sfnn2_checkpoint::Checkpoint::load(&dir.join("state.bin"))
            .map_err(|e| format!("SFNNv20 checkpoint state: {e}"))?
    };
    let saved: SavedCursor = serde_json::from_slice(&state.teacher_cursor)
        .map_err(|_| "SFNNv20 checkpoint input identity is missing or invalid".to_string())?;
    let cursor = sfnn2_cursor::decode(&saved.cursor).map_err(str::to_owned)?;
    let sidecar_cursor = read_dataloader_pos_file(&dir.join("dataloader_pos.txt"))?;
    let log_text = std::fs::read_to_string(dir.join("learn.log")).map_err(|e| format!("SFNNv20 learn.log: {e}"))?;
    let last_row = log_text.lines().skip(1).filter(|line| !line.trim().is_empty()).last()
        .ok_or("SFNNv20 checkpoint learn.log has no data row")?;
    let fields = split_log_csv_row(last_row);
    let recorded_positions = fields.get(11).and_then(|value| value.parse::<u64>().ok());
    let recorded_batch = fields.get(3).and_then(|value| value.parse::<usize>().ok());
    let saved_batches = std::fs::read_to_string(dir.join(CHECKPOINT_BATCHES_PER_SUPERBATCH))
        .ok().and_then(|v| v.trim().parse::<usize>().ok()).filter(|&n| n > 0)
        .ok_or("SFNNv20 checkpoint superbatch length is missing or invalid")?;
    let expected_positions = state.optimizer_step.checked_mul(state.shape.batch as u64)
        .ok_or("SFNNv20 checkpoint position count overflow")?;
    if state.epoch != epoch as u64 || state.superbatch != superbatch as u64
        || state.shape.batch != args.batch_size || state.shape.active != arch.feature().max_active()
        || state.shape.rows != if packed.is_some() { 1 } else { arch.rows() + 1629 }
        || state.shape.width != arch.width() || state.shape.stacks != arch.stacks()
        || !matches!(state.snapshot.weights.len(), 10 | 12)
        || state.snapshot.ft_factorizer != if packed.is_some() { None } else { Some(sfnn2_ft::Factorizer { base: arch.rows(), virtual_rows: 1629, alpha: 1.0 }) }
        || packed.as_ref().zip(packed_layout).is_some_and(|(p, (width, factorizer))|
            p.ft.shape.threat_width != width || p.ft.shape.threat_factorizer != factorizer ||
            p.ft.shape.piece_rows != sfnn2_file::FT_ROWS || p.ft.shape.ek_rows != arch.ek_rows() || p.ft.shape.shared_piece_rows != 1629)
        || cursor != sidecar_cursor || saved.identity != identity
        || recorded_positions != Some(expected_positions) || recorded_batch != Some(saved_batches)
    {
        return Err("SFNNv20 checkpoint state, position or input identity does not match its sidecars".into());
    }
    Ok((state, packed))
}

fn print_reference_validation(step: u64, v: ReferenceValidation) {
    let percent = |x: Option<f64>| x.map_or_else(|| "n/a".to_string(), |v| format!("{:.4}%", 100.0 * v));
    println!(
        "[sfnn2-reference valid] step={step} positions={} decisive={} acc={} qacc(engine)={} loss={:.8} qloss(raw)={:.8}",
        v.positions,
        v.decisive,
        percent(v.accuracy),
        percent(v.quantized_accuracy),
        v.loss,
        v.quantized_loss
    );
}

fn print_sfnn2_scheduled_validation(epoch: usize, sb: usize, v: ReferenceValidation, float: bool, quantized: bool) {
    let accuracy = |x: Option<f64>| x.map_or_else(|| "n/a".to_string(), |n| format!("{n:.7}"));
    if float {
        println!("  {}  {}  {}, {}",
            paint_log_tag("[valid]", ConsoleColor::Yellow),
            paint(format!("epoch {epoch} sb {sb}"), ConsoleColor::BoldYellow),
            paint(format!("test_value_accuracy={}", accuracy(v.accuracy)), ConsoleColor::Magenta),
            paint(format!("test_value_loss={:.8}", v.loss), ConsoleColor::Magenta));
    }
    if quantized {
        println!("  {}  {}  {}, {}",
            paint_log_tag("[qvalid]", ConsoleColor::Cyan),
            paint(format!("epoch {epoch} sb {sb}"), ConsoleColor::BoldYellow),
            paint(format!("quantized_value_accuracy={}", accuracy(v.quantized_accuracy)), ConsoleColor::Magenta),
            paint(format!("quantized_value_loss={:.8}", v.quantized_loss), ConsoleColor::Magenta));
    }
}

fn append_sfnn2_validation_summary(args: &Args, log: CudaCppCheckpointLog, metrics: ReferenceValidation,
    float: bool, quantized: bool) -> Result<(), String> {
    use std::io::Write;
    if !metrics.loss.is_finite() || !metrics.quantized_loss.is_finite()
        || [metrics.accuracy, metrics.quantized_accuracy].into_iter().flatten()
            .any(|v| !v.is_finite() || !(0.0..=1.0).contains(&v)) {
        return Err("invalid SFNNv20 validation metrics".into());
    }
    let row = sfnn2_learn_log_row(args, log, None);
    let mut fields = split_log_csv_row(row.trim_end()).iter().map(|s| s.to_string()).collect::<Vec<_>>();
    let accuracy = |x: Option<f64>| x.map_or_else(|| "-".to_string(), |v| format!("{v:.6}"));
    if float { fields[4] = accuracy(metrics.accuracy); fields[5] = format!("{:.8}", metrics.loss); }
    if quantized { fields[6] = accuracy(metrics.quantized_accuracy); fields[7] = format!("{:.8}", metrics.quantized_loss); }
    fields.remove(3);
    fields.push(csv_escape(&resolve_test_teacher_for_summary(Some(args))));
    fields.push(args.batches_per_update.to_string());
    fields.extend((0..5).map(|_| String::new()));
    fields.push("-".to_string());
    let output = args.output_dir();
    std::fs::create_dir_all(&output).map_err(|e| e.to_string())?;
    let _lock = lock_summary_for_update(&output).map_err(|e| format!("summary lock: {e}"))?;
    let path = output.join(SUMMARY_LEARN_LOG_NAME);
    let exists = ensure_summary_log_schema(&path).map_err(|e| e.to_string())?;
    let mut file = std::fs::OpenOptions::new().create(true).append(true).open(&path).map_err(|e| e.to_string())?;
    if !exists { writeln!(file, "{SUMMARY_LEARN_LOG_HEADER}").map_err(|e| e.to_string())?; }
    writeln!(file, "{}", fields.join(",")).map_err(|e| format!("{}: {e}", path.display()))
}

fn update_sfnn2_checkpoint_metrics(
    checkpoint: &Path, output: &Path, epoch: usize, superbatch: usize, metrics: ReferenceValidation,
    update_float: bool, update_quantized: bool,
) -> Result<(), String> {
    if !update_float && !update_quantized { return Ok(()); }
    if !metrics.loss.is_finite() || !metrics.quantized_loss.is_finite()
        || [metrics.accuracy, metrics.quantized_accuracy].into_iter().flatten()
            .any(|value| !value.is_finite() || !(0.0..=1.0).contains(&value))
    {
        return Err("invalid SFNNv20 validation metrics".into());
    }
    let accuracy = |value: Option<f64>| value.map_or_else(|| "-".to_string(), |v| format!("{v:.6}"));
    let checkpoint_name = checkpoint.file_name().and_then(|n| n.to_str()).ok_or("invalid checkpoint name")?;
    let rewrite = |text: &str, header: &str, is_summary: bool| -> Result<String, String> {
        let mut lines = text.lines().map(str::to_string).collect::<Vec<_>>();
        if lines.first().map(String::as_str) != Some(header) { return Err("unexpected validation log header".into()); }
        let mut updated = false;
        for line in lines.iter_mut().skip(1).rev() {
            let mut fields = split_log_csv_row(line).iter().map(|s| s.to_string()).collect::<Vec<_>>();
            let expected_count = header.split(',').count();
            if fields.len() != expected_count { return Err("invalid validation log row".into()); }
            if fields[1].parse::<usize>().ok() != Some(epoch) || fields[2].parse::<usize>().ok() != Some(superbatch) {
                continue;
            }
            if is_summary && fields.last().map(String::as_str) != Some(checkpoint_name) { continue; }
            let index = if is_summary { 3 } else { 4 };
            if update_float {
                fields[index] = accuracy(metrics.accuracy);
                fields[index + 1] = format!("{:.8}", metrics.loss);
            }
            if update_quantized {
                fields[index + 2] = accuracy(metrics.quantized_accuracy);
                fields[index + 3] = format!("{:.8}", metrics.quantized_loss);
            }
            *line = fields.join(",");
            updated = true;
            break;
        }
        if !updated { return Err("matching checkpoint validation row not found".into()); }
        Ok(format!("{}\n", lines.join("\n")))
    };
    let learn = checkpoint.join("learn.log");
    let old = std::fs::read_to_string(&learn).map_err(|e| format!("{}: {e}", learn.display()))?;
    let updated = rewrite(&old, LEARN_LOG_HEADER, false)?;
    atomic_replace_file(&learn, updated.as_bytes()).map_err(|e| format!("{}: {e}", learn.display()))?;
    let _lock = lock_summary_for_update(output).map_err(|e| format!("summary lock: {e}"))?;
    let summary = output.join(SUMMARY_LEARN_LOG_NAME);
    let old = std::fs::read_to_string(&summary).map_err(|e| format!("{}: {e}", summary.display()))?;
    let updated = rewrite(&old, SUMMARY_LEARN_LOG_HEADER, true)?;
    atomic_replace_file(&summary, updated.as_bytes()).map_err(|e| format!("{}: {e}", summary.display()))?;
    Ok(())
}

fn reference_metrics(
    float: &[f32],
    quantized: &[f32],
    scores: &[i16],
    outcomes: &[i8],
    loss_config: ReferenceLoss,
    collect_diagnostics: bool,
) -> Result<ReferenceValidation, String> {
    let n = scores.len();
    if n == 0 || float.len() != n || quantized.len() != n || outcomes.len() != n {
        return Err("invalid SFNNv20 validation output lengths".into());
    }
    let mut loss = 0.0f64;
    let mut qloss = 0.0f64;
    let mut decisive = 0usize;
    let mut correct = 0usize;
    let mut qcorrect = 0usize;
    let mut entropy = 0.0f64;
    let mut float_abs = 0.0f64;
    let mut quantized_abs = 0.0f64;
    let mut probability_error = 0.0f64;
    let mut disagree_count = 0usize;
    let mut agree_count = 0usize;
    let mut disagree_loss = 0.0f64;
    let mut agree_loss = 0.0f64;
    let collect_diagnostics = collect_diagnostics && !matches!(loss_config, ReferenceLoss::Stockfish2026 | ReferenceLoss::Wrm { .. });
    // Expensive transcendental functions are independent. Retain the original
    // serial summation order for bit-identical reported losses.
    let samples = if matches!(loss_config, ReferenceLoss::Stockfish2026) && n >= 4096 {
        let p = bulletou_lib::stockfish_2026_loss::Params::default();
        let same = std::ptr::eq(float, quantized);
        Some((0..n).into_par_iter().map(|i| {
            let sample = |x: f32| p.sample(f64::from(x) * 600.0, f64::from(scores[i])).0;
            let a = sample(float[i]);
            (a, if same { a } else { sample(quantized[i]) })
        }).collect::<Vec<_>>())
    } else { None };
    for i in 0..n {
        if !float[i].is_finite() || !quantized[i].is_finite() {
            return Err(format!("non-finite validation output at position {i}"));
        }
        let (target, scale) = match loss_config {
            ReferenceLoss::Legacy => (1.0 / (1.0 + (-(f32::from(scores[i]) / 400.0)).exp()), 1.0),
            ReferenceLoss::Bce { target, output_inv_scale } | ReferenceLoss::Wrm { target, output_inv_scale, .. } => (target.probability(f32::from(scores[i])), output_inv_scale),
            ReferenceLoss::Stockfish2026 => (stockfish_teacher_target().probability(f32::from(scores[i])), 1.0),
        };
        let (sample_loss, q_sample_loss) = if let Some(values) = &samples {
            values[i]
        } else if let ReferenceLoss::Wrm { offset, power, .. } = loss_config {
            let sample = |x: f32| {
                let p = bulletou_lib::stockfish_2026_loss::Params::probability(
                    f64::from(x * scale), f64::from(offset), 1.0);
                let error = (p - f64::from(target)).abs();
                if power == 2.0 { error * error } else { error.powf(f64::from(power)) }
            };
            (sample(float[i]), sample(quantized[i]))
        } else if matches!(loss_config, ReferenceLoss::Stockfish2026) {
            let p = bulletou_lib::stockfish_2026_loss::Params::default();
            (p.sample(f64::from(float[i]) * 600.0, f64::from(scores[i])).0,
             p.sample(f64::from(quantized[i]) * 600.0, f64::from(scores[i])).0)
        } else {
            (f64::from(bulletou_lib::validate::bce_with_logits(float[i] * scale, target)),
             f64::from(bulletou_lib::validate::bce_with_logits(quantized[i] * scale, target)))
        };
        loss += sample_loss;
        qloss += q_sample_loss;
        if collect_diagnostics {
            let t = f64::from(target);
            if t > 0.0 { entropy -= t * t.ln(); }
            if t < 1.0 { entropy -= (1.0 - t) * (1.0 - t).ln(); }
            let f = f64::from(float[i] * scale);
            let q = f64::from(quantized[i] * scale);
            float_abs += f.abs(); quantized_abs += q.abs();
            let probability = if q >= 0.0 { 1.0 / (1.0 + (-q).exp()) } else { let e = q.exp(); e / (1.0 + e) };
            probability_error += (probability - t).abs();
            if t != 0.5 {
                if (t > 0.5) == (q >= 0.0) { agree_count += 1; agree_loss += q_sample_loss; }
                else { disagree_count += 1; disagree_loss += q_sample_loss; }
            }
        }
        if outcomes[i] != 0 {
            decisive += 1;
            let truth = outcomes[i] > 0;
            correct += usize::from((float[i] >= 0.0) == truth);
            // SFNN2 default engine score truncates network output * 600 toward zero.
            let engine_score = (f64::from(quantized[i]) * 600.0).trunc();
            qcorrect += usize::from((engine_score >= 0.0) == truth);
        }
    }
    Ok(ReferenceValidation {
        positions: n,
        decisive,
        accuracy: (decisive > 0).then(|| correct as f64 / decisive as f64),
        quantized_accuracy: (decisive > 0).then(|| qcorrect as f64 / decisive as f64),
        loss: loss / n as f64,
        quantized_loss: qloss / n as f64,
        diagnostics: collect_diagnostics.then_some(LossDiagnostics {
            target_entropy: entropy / n as f64, float_mean_abs_logit: float_abs / n as f64,
            quantized_mean_abs_logit: quantized_abs / n as f64, quantized_probability_mae: probability_error / n as f64,
            non_neutral: agree_count + disagree_count, sign_disagreement: disagree_count,
            sign_disagreement_loss: (disagree_count > 0).then(|| disagree_loss / disagree_count as f64),
            sign_agreement_loss: (agree_count > 0).then(|| agree_loss / agree_count as f64),
        }),
    })
}

fn score_is_included(score: i16, cap: u16) -> bool {
    cap == 0 || score.unsigned_abs() < cap
}

fn filter_validation_scores(positions: &mut Vec<bulletou_lib::shogi::PackedSfenValue>, cap: u16) {
    if cap != 0 { positions.retain(|p| score_is_included(p.score(), cap)); }
}

fn build_packed_validation_batch(
    feature: CudaCppSfnnFeatureKind, layerstack: LayerStackMode,
    positions: &[bulletou_lib::shogi::PackedSfenValue],
    progress: Option<&ShogiSfnnProgressQ16Params>, limit: usize,
) -> Result<bulletou_lib::value::FastBatchHost, String> {
    use bulletou_lib::value::{FastBatchHost, FastBatchLayout};
    let options = match feature {
        CudaCppSfnnFeatureKind::Halfka2hmCyf | CudaCppSfnnFeatureKind::Halfka2hmCyfMixed =>
            ShogiHalfKaHm2CyfOptions::new(true, true, true),
        CudaCppSfnnFeatureKind::CyfFull { symdedup } => ShogiHalfKaHm2CyfOptions::full_threat(symdedup),
        CudaCppSfnnFeatureKind::CyfVariant(a) => CudaCppSfnnFeatureKind::options(a),
        _ => return build_sfnn_validation_fast_batch(feature, layerstack, positions, progress),
    };
    if positions.is_empty() || limit == 0 { return Err("invalid packed validation batch size".into()); }
    let max_active = limit.min(feature.max_active());
    let sparse_len = positions.len().checked_mul(max_active).ok_or("validation sparse batch length overflow")?;
    let mut stm = vec![-1; sparse_len];
    let mut nstm = vec![-1; sparse_len];
    let mut buckets = vec![0; positions.len()];
    let (largest, overflow, invalid) = positions.par_iter()
        .zip(stm.par_chunks_mut(max_active))
        .zip(nstm.par_chunks_mut(max_active))
        .zip(buckets.par_iter_mut())
        .map(|(((pos, first), second), bucket)| {
            let board = pos.decode();
            let (a, b) = options.fill(&board, first, second);
            if a > max_active || b > max_active { return (0, true, false); }
            let invalid = first[..a].iter().chain(&second[..b])
                .any(|&v| v < 0 || v as usize >= feature.base_input_size());
            *bucket = layerstack.bucket_kind().bucket_from_board_with_progress_params(&board, progress) as i32;
            (a.max(b), false, invalid)
        })
        .reduce(|| (0, false, false), |a, b| (a.0.max(b.0), a.1 || b.1, a.2 || b.2));
    if overflow { return build_sfnn_validation_fast_batch(feature, layerstack, positions, progress); }
    if invalid { return Err("packed validation feature index exceeded input size".into()); }
    let compact_active = largest.max(1);
    if compact_active < max_active {
        for i in 1..positions.len() {
            stm.copy_within(i * max_active..i * max_active + compact_active, i * compact_active);
            nstm.copy_within(i * max_active..i * max_active + compact_active, i * compact_active);
        }
        stm.truncate(positions.len() * compact_active);
        nstm.truncate(positions.len() * compact_active);
    }
    let batch = FastBatchHost { layout: FastBatchLayout { batch_size: positions.len(), max_active: compact_active, output_size: 1, hand_count_dim: 0 },
        stm, nstm, buckets, targets: vec![0.0; positions.len()], weights: vec![1.0; positions.len()], hand_count: None, progress: None };
    batch.validate()?;
    Ok(batch)
}

fn reference_validation_batch(runner: &sfnn2_runner::Runner, feature: CudaCppSfnnFeatureKind,
    layerstack: LayerStackMode, positions: &[bulletou_lib::shogi::PackedSfenValue],
    progress: Option<&ShogiSfnnProgressQ16Params>) -> Result<bulletou_lib::value::FastBatchHost, String> {
    if runner.has_packed_ft() { build_packed_validation_batch(feature, layerstack, positions, progress, 256) }
    else { build_sfnn_validation_fast_batch(feature, layerstack, positions, progress) }
}

fn validate_fake_sample(runner: &sfnn2_runner::Runner, ctx: &Context, batch_size: usize,
    max_active: usize, layerstack: LayerStackMode, feature: CudaCppSfnnFeatureKind,
    positions: &[bulletou_lib::shogi::PackedSfenValue], progress: Option<&ShogiSfnnProgressQ16Params>,
    loss_config: ReferenceLoss) -> Result<ReferenceValidation, String> {
    if positions.is_empty() || positions.len()>batch_size { return Err("invalid SFNNv20 fake validation sample size".into()); }
    let mut b=reference_validation_batch(runner,feature,layerstack,positions,progress)?;
    if b.layout.max_active > max_active { return Err("validation sparse layout exceeds training".into()); }
    let stride = b.layout.max_active;
    b.stm.resize(batch_size*stride,-1); b.nstm.resize(batch_size*stride,-1);
    b.buckets.resize(batch_size,0); b.targets.resize(batch_size,0.0); b.weights.resize(batch_size,0.0);
    let values=runner.forward_fake_quant(ctx,sfnn2_runner::Batch { stm:&b.stm,nstm:&b.nstm,
        buckets:&b.buckets,targets:&b.targets,entry_weights:&b.weights }).map_err(|e| e.to_string())?;
    let scores: Vec<i16>=positions.iter().map(|p| p.score()).collect();
    let outcomes: Vec<i8>=positions.iter().map(|p| p.game_result()).collect();
    reference_metrics(&values[..positions.len()],&values[..positions.len()],&scores,&outcomes,loss_config,false)
}

#[derive(Default)]
struct ValidationCache {
    batches: Vec<(sfnn2_runner::ValidationBatch, Vec<usize>)>,
    bytes: usize,
}

impl ValidationCache {
    fn evaluate(&mut self, runner: &sfnn2_runner::Runner, ctx: &Context, batch_size: usize,
        max_active: usize, layerstack: LayerStackMode, feature: CudaCppSfnnFeatureKind,
        positions: &[bulletou_lib::shogi::PackedSfenValue], progress: Option<&ShogiSfnnProgressQ16Params>,
        loss: ReferenceLoss, float: bool, integer: bool) -> Result<ReferenceValidation, String> {
        let mut f = Vec::new();
        let mut q = Vec::new();
        for (i, chunk) in positions.chunks(batch_size).enumerate() {
            let transient;
            let data = if let Some(cached) = self.batches.get(i) {
                cached
            } else {
                // The first 15 PackedSfen bits encode turn and both kings.
                // Nearby inputs reuse FT rows. Restore the original order
                // before scoring to preserve labels and loss summation order.
                let mut order: Vec<_> = (0..chunk.len()).collect();
                order.sort_unstable_by_key(|&j| {
                    let bytes = chunk[j].as_bytes();
                    u16::from_le_bytes([bytes[0], bytes[1]]) & 0x7fff
                });
                let sorted: Vec<_> = order.iter().map(|&j| chunk[j]).collect();
                let mut b = reference_validation_batch(runner, feature, layerstack, &sorted, progress)?;
                let stride = b.layout.max_active;
                if stride > max_active { return Err("validation sparse layout exceeds training".into()); }
                b.stm.resize(batch_size * stride, -1);
                b.nstm.resize(batch_size * stride, -1);
                b.buckets.resize(batch_size, 0);
                b.targets.resize(batch_size, 0.0);
                b.weights.resize(batch_size, 0.0);
                let bytes = 4 * (b.stm.capacity() + b.nstm.capacity() + b.buckets.capacity()
                    + b.targets.capacity() + b.weights.capacity()) + order.capacity() * std::mem::size_of::<usize>();
                let prepared = runner.prepare_validation(b.stm, b.nstm, b.buckets, b.targets, b.weights)
                    .map_err(|e| e.to_string())?;
                let prepared = (prepared, order);
                // Cache a contiguous prefix only. Stream oversized sets as before.
                if i == self.batches.len() && self.bytes + bytes <= 2usize << 30 {
                    self.bytes += bytes;
                    self.batches.push(prepared);
                    &self.batches[i]
                } else {
                    transient = prepared;
                    &transient
                }
            };
            let (inputs, order) = data;
            let append = |dst: &mut Vec<f32>, output: &[f32]| {
                let base = dst.len();
                dst.resize(base + order.len(), 0.0);
                for (&j, &value) in order.iter().zip(output) { dst[base + j] = value; }
            };
            if float && integer {
                let (a, b) = runner.forward_validation_pair(ctx, inputs).map_err(|e| e.to_string())?;
                append(&mut f, &a);
                append(&mut q, &b);
            } else {
                let out = runner.forward_validation(ctx, inputs, integer).map_err(|e| e.to_string())?;
                append(if integer { &mut q } else { &mut f }, &out);
            }
        }
        let scores: Vec<_> = positions.iter().map(|p| p.score()).collect();
        let outcomes: Vec<_> = positions.iter().map(|p| p.game_result()).collect();
        // The summary writer omits disabled columns. Reuse the computed slice
        // for the unused side of the shared metrics routine.
        reference_metrics(if float { &f } else { &q }, if integer { &q } else { &f },
            &scores, &outcomes, loss, false)
    }
}

fn validate_reference(
    runner: &sfnn2_runner::Runner,
    ctx: &Context,
    batch_size: usize,
    max_active: usize,
    layerstack: LayerStackMode,
    feature: CudaCppSfnnFeatureKind,
    positions: &[bulletou_lib::shogi::PackedSfenValue],
    progress: Option<&ShogiSfnnProgressQ16Params>,
    loss_config: ReferenceLoss,
    collect_diagnostics: bool,
) -> Result<ReferenceValidation, String> {
    let mut float = Vec::with_capacity(positions.len());
    let mut quantized = Vec::with_capacity(positions.len());
    let mut saturation = sfnn2_runner::SaturationCounts::default();
    for chunk in positions.chunks(batch_size) {
        let mut b = reference_validation_batch(runner, feature, layerstack, chunk, progress)?;
        if b.layout.max_active > max_active {
            return Err("validation sparse layout exceeds training".into());
        }
        let stride = b.layout.max_active;
        b.stm.resize(batch_size * stride, -1);
        b.nstm.resize(batch_size * stride, -1);
        b.buckets.resize(batch_size, 0);
        b.targets.resize(batch_size, 0.0);
        b.weights.resize(batch_size, 0.0);
        let host = || sfnn2_runner::Batch {
            stm: &b.stm,
            nstm: &b.nstm,
            buckets: &b.buckets,
            targets: &b.targets,
            entry_weights: &b.weights,
        };
        let f = runner.forward(ctx, host(), false).map_err(|e| e.to_string())?;
        let q = if collect_diagnostics {
            let (values, counts) = runner.forward_quantized_saturation(ctx, host(), chunk.len())
                .map_err(|e| e.to_string())?;
            saturation.positions += counts.positions;
            saturation.ft_upper += counts.ft_upper;
            saturation.l1_upper += counts.l1_upper;
            saturation.l1_square_upper += counts.l1_square_upper;
            saturation.l2_upper += counts.l2_upper;
            saturation.l2_square_upper += counts.l2_square_upper;
            values
        } else {
            runner.forward(ctx, host(), true).map_err(|e| e.to_string())?
        };
        if collect_diagnostics && float.is_empty() {
            let fake = runner.forward_fake_quant(ctx, host()).map_err(|e| e.to_string())?;
            let n=chunk.len();
            let scores: Vec<i16> = chunk.iter().map(|p| p.score()).collect();
            let outcomes: Vec<i8> = chunk.iter().map(|p| p.game_result()).collect();
            let m=reference_metrics(&fake[..n],&q[..n],&scores,&outcomes,loss_config,false)?;
            let mae=fake[..n].iter().zip(&q[..n]).map(|(&a,&b)| f64::from((a-b).abs())).sum::<f64>()/n as f64;
            let signs=fake[..n].iter().zip(&q[..n]).filter(|&(&a,&b)| (a>=0.0)!=(b>=0.0)).count();
            let accuracy=|v: Option<f64>| v.map_or_else(|| "n/a".to_string(),|x| format!("{x:.7}"));
            println!("  [qat-compare] positions={} fake_accuracy={} fake_loss={:.8} integer_accuracy={} integer_loss={:.8} output_abs_diff_mean={:.8} sign_disagreements={}",
                n,accuracy(m.accuracy),m.loss,accuracy(m.quantized_accuracy),m.quantized_loss,mae,signs);
        }
        float.extend_from_slice(&f[..chunk.len()]);
        quantized.extend_from_slice(&q[..chunk.len()]);
    }
    if collect_diagnostics {
        let n = saturation.positions as f64;
        println!("  [qstats] mode=gpu-sfnn2 positions={} ft_upper={:.4}% l1_upper={:.4}% l1_square_upper={:.4}% l2_upper={:.4}% l2_square_upper={:.4}%",
            saturation.positions, 100.0 * saturation.ft_upper as f64 / (n * (2 * runner.width()) as f64),
            100.0 * saturation.l1_upper as f64 / (n * 16.0), 100.0 * saturation.l1_square_upper as f64 / (n * 16.0),
            100.0 * saturation.l2_upper as f64 / (n * runner.h2() as f64), 100.0 * saturation.l2_square_upper as f64 / (n * runner.h2() as f64));
    }
    let scores: Vec<i16> = positions.iter().map(|p| p.score()).collect();
    let outcomes: Vec<i8> = positions.iter().map(|p| p.game_result()).collect();
    reference_metrics(&float, &quantized, &scores, &outcomes, loss_config, collect_diagnostics)
}

fn fold_sfnn2_pair_l1(arch: ReferenceArch, residual: &[f32], shared: &[f32], axis: &[f32], stride: usize) -> Result<Vec<f32>, String> {
        let stacks = arch.stacks();
        let axes = arch.pair_axes()?;
        let hand_king = arch.hand_king();
        let king_side = arch.king_stack().map(|_| stacks.isqrt());
        if residual.len() != stacks*stride || shared.len() != stride || axis.len() != axes*stride {
            return Err("invalid SFNNv20 pair L1 export shape".into());
        }
        let mut out = vec![0.0; residual.len()];
        for b in 0..stacks {
            let p = b % 8; let king = (b / 8) % 64; let hand = b / 512;
            let terms = if let Some((n,h)) = hand_king {
                let k = b%(n*n);
                let hand = b/(n*n);
                vec![k/n, n+k%n, 2*n+hand/h, 2*n+h+hand%h, 2*n+2*h+k]
            } else if let Some(n) = king_side { vec![b/n, n+b%n] }
                else if stacks == 72 { vec![king/3, 3+king%3, 6+p*9+king, 78+p] }
                else if stacks == 200 { vec![king/5, 5+king%5, 10+p*25+king, 210+p] }
                else if stacks == 512 { vec![king/8, 8+king%8, 16+p*64+king, 528+p] }
                else if stacks == 2048 { vec![king/8, 8+king%8, 16+hand/2, 18+hand%2, 20+hand*64+king, 276+p*64+king, 788+p*4+hand, 820+p] } else { vec![p] };
            for i in 0..stride {
                let mut factor = shared[i];
                for &a in &terms { factor += axis[a*stride+i]; }
                out[b*stride+i] = residual[b*stride+i] + factor;
            }
        }
        Ok(out)
}

/// The optimizer bounds components independently. Saturate the sum only for
/// the int8 view, exactly as in QAT and qvalid. Bias stays in the i32 path.
fn export_l1(arch: ReferenceArch, groups: &[Vec<f32>]) -> Result<(Vec<f32>, Vec<f32>), String> {
    let fold = |i: usize, stride: usize| {
        if groups.len() == 12 {
            return fold_sfnn2_pair_l1(arch, &groups[i], &groups[i+6], &groups[i+8], stride);
        }
        let shared = &groups[i+6];
        if shared.len() != stride || groups[i].len() != arch.stacks()*stride {
            return Err("invalid SFNNv20 shared L1 export shape".to_string());
        }
        Ok(groups[i].iter().zip(shared.iter().cycle()).map(|(r,s)| r + s).collect())
    };
    let mut weights = fold(2, 16*arch.width())?;
    for w in &mut weights {
        if !w.is_finite() { return Err("non-finite SFNNv20 L1 weight".into()); }
        *w = w.clamp(-127.0/128.0, 127.0/128.0);
    }
    Ok((weights, fold(3, 16)?))
}

fn export_nn_bin(path: &Path, groups: &[Vec<f32>], arch: ReferenceArch) -> Result<(), String> {
    use std::io::Write;
    if !matches!(groups.len(), 10 | 12) {
        return Err("SFNNv20 reference expects FT and L1 factorizers".into());
    }
    let (l1, l1_bias) = export_l1(arch, groups)?;
    let w = sfnn2_file::FloatWeights {
        ft: &groups[0],
        ft_bias: &groups[1],
        l1: &l1,
        l1_bias: &l1_bias,
        l2: &groups[4],
        l2_bias: &groups[5],
        output: &groups[6],
        output_bias: &groups[7],
    };
    let network = sfnn2_file::Network::from_float_layout(&w, Some(1.0), None,
        arch.rows(), arch.stacks(), if arch.is_cyf() { sfnn2_file::FT_ROWS } else { arch.rows() }, arch.width())
        .map_err(|e| e.to_string())?;
    let mut partial_name = path.file_name().ok_or("invalid nn.bin path")?.to_os_string();
    partial_name.push(".partial");
    let partial = path.with_file_name(partial_name);
    let file = std::fs::OpenOptions::new().write(true).create_new(true).open(&partial).map_err(|e| e.to_string())?;
    let result = (|| -> std::io::Result<()> {
        let mut out = std::io::BufWriter::new(file);
        network.write_layout(&mut out, &arch.name(), arch.rows(), arch.stacks(), arch.width())?;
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

fn fold_square_weights(layout: bulletou_lib::sfnn2_threat::PackedLayout, raw: &[f32]) -> Result<Vec<f32>, String> {
    use rayon::prelude::*;
    let tw = layout.threat_width;
    if layout.threat_factorizer || raw.len() != layout.elements + (324 + 55584) * tw {
        return Err("invalid Threat square export shape".into());
    }
    let (base, shared) = raw.split_at(layout.elements);
    let mut folded = base.to_vec();
    let partners = bulletou_lib::game::inputs::threat_square_partners();
    folded[layout.threat_offset..layout.ek_offset].par_chunks_mut(tw).enumerate().for_each(|(row, dst)| {
        let pair = bulletou_lib::sfnn2_threat::threat_pair(row).unwrap();
        let [a,b,c] = partners[row].map(|id| (324 + id as usize)*tw);
        for col in 0..tw {
            dst[col] += shared[pair*tw+col] + shared[a+col] + shared[b+col] + shared[c+col];
        }
    });
    Ok(folded)
}

/// Export compact Threat rows, recording partial width in the network header.
fn export_packed_nn_bin(path: &Path, state: &bulletou_cuda_cpp::sfnn2_packed_checkpoint::PackedCheckpoint,
    arch: ReferenceArch) -> Result<(), String> {
    use std::io::Write;
    let s = state.ft.shape;
    if !arch.is_cyf() || s.width != arch.width() || s.piece_rows != sfnn2_file::FT_ROWS ||
        s.ek_rows != arch.ek_rows() || s.shared_piece_rows != 1629 || state.dense.shape.stacks != arch.stacks() {
        return Err("packed Threat export architecture differs from checkpoint".into());
    }
    let groups = &state.dense.snapshot.weights;
    if !matches!(groups.len(), 10 | 12) { return Err("packed Threat export requires shared or pair L1".into()); }
    let (l1, l1_bias) = export_l1(arch, groups)?;
    let layout = bulletou_lib::sfnn2_threat::PackedLayout::new(s.width, s.threat_width,
        s.piece_rows, s.ek_rows, s.shared_piece_rows, s.threat_factorizer && !s.threat_square_factorize).map_err(str::to_owned)?;
    let folded;
    let ft = if s.threat_square_factorize {
        folded = fold_square_weights(layout, &state.ft.weights)?;
        &folded
    } else { &state.ft.weights };
    let weights = sfnn2_file::FloatWeights { ft, ft_bias: &state.ft.bias,
        l1: &l1,
        l1_bias: &l1_bias, l2: &groups[4], l2_bias: &groups[5],
        output: &groups[6], output_bias: &groups[7] };

    let mut name = path.file_name().ok_or("invalid nn.bin path")?.to_os_string(); name.push(".partial");
    let partial = path.with_file_name(name);
    let file = std::fs::OpenOptions::new().write(true).create_new(true).open(&partial).map_err(|e| e.to_string())?;
    let result = (|| -> std::io::Result<()> {
        let mut out = std::io::BufWriter::new(file);
        sfnn2_file::write_compact_threat_network_from_float_clipped(&mut out, &arch.name(), layout, &weights,
            None, arch.stacks())?;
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

    #[cfg(windows)]
    unsafe extern "C" { fn _putenv_s(name: *const std::ffi::c_char, value: *const std::ffi::c_char) -> i32; }

    fn set_native_test_env(name: &str, enabled: bool) {
        #[cfg(windows)] {
            let name = std::ffi::CString::new(name).unwrap();
            let value = std::ffi::CString::new(if enabled { "1" } else { "" }).unwrap();
            assert_eq!(unsafe { _putenv_s(name.as_ptr(), value.as_ptr()) }, 0);
        }
        #[cfg(not(windows))] unsafe {
            if enabled { std::env::set_var(name, "1"); } else { std::env::remove_var(name); }
        }
    }

    #[test]
    fn full_threat_profiles_roundtrip_and_agree_in_both_validation_paths() {
        // Two opposing pawns on 16 and 17, kings on 4 and 76, rest in the piece box.
        let mut pos = bulletou_lib::shogi::PackedSfenValue::default();
        pos.as_bytes_mut()[0] = 8;
        pos.as_bytes_mut()[1] = 76;
        for bit in [30, 33, 34].into_iter().chain((101..256).step_by(3)) {
            pos.as_bytes_mut()[bit / 8] |= 1 << (bit % 8);
        }
        for (profile, count, label) in [
            ("", 2, "halfkahm2_cyf_threat"),
            ("SD", 1, "halfkahm2_cyf_threat_symdedup"),
            ("_NEE", 2, "halfkahm2_cyf"),
        ] {
            for tail in ["1024_16_32_Progress8", "1536_16_32_Progress8", "2048_16_32_Progress8",
                "2304_16_32_Progress8", "1024_16_64_k4k4", "1536_16_64_k4k4",
                "2048_16_64_k4k4", "2304_16_64_k4k4"] {
                if profile == "_NEE" && tail.ends_with("k4k4") && !tail.starts_with("1536_") {
                    continue;
                }
                let name = if profile == "_NEE" {
                    format!("SFNNv20_halfkahm2_CYF_ThreatFull_NEE_CYF_EK_{tail}")
                } else {
                    format!("SFNNv20_halfkahm2_ThreatFull{profile}_{tail}")
                };
                let parsed: TrainArch = name.parse().unwrap();
                assert_eq!(parsed.cli_name(), name);
                let arch = ReferenceArch::parse(&name).unwrap();
                assert_eq!(arch.name(), name.to_ascii_uppercase());
                let feature = arch.feature();
                assert_eq!(feature.input_label(), label);
                assert_eq!(arch.rows(), if profile == "_NEE" { 291_321 } else { 290_025 });
                if !tail.ends_with("k4k4") { continue; }
                let layer = arch.layerstack().unwrap();
                let full = build_sfnn_validation_fast_batch(feature, layer, &[pos], None).unwrap();
                let packed = build_packed_validation_batch(feature, layer, &[pos], None, 256).unwrap();
                for (a, b) in [(&full.stm, &packed.stm), (&full.nstm, &packed.nstm)] {
                    assert_eq!(b, &a[..b.len()]);
                    assert_eq!(a.iter().filter(|&&i| (73305..290025).contains(&i)).count(), count);
                }
            }
        }
        assert!("SFNNv20_halfkahm2_CYF_ThreatFull_NEE_SymDedup_CYF_EK_1536_16_64_k4k4"
            .parse::<TrainArch>().is_err());
    }

    #[test]
    fn packed_validation_matches_full_and_retries_large_rows() {
        let mut pos = bulletou_lib::shogi::PackedSfenValue::default();
        pos.as_bytes_mut()[0] = 8; pos.as_bytes_mut()[1] = 76;
        for i in 0..54 { let bit = 94 + i * 3 + 1; pos.as_bytes_mut()[bit / 8] |= 1 << (bit % 8); }
        let mut other = pos;
        other.as_bytes_mut()[32..34].copy_from_slice(&(-600i16).to_le_bytes());
        let positions = [pos, other];
        let feature = ReferenceArch::Cyf1536H64K4.feature();
        let layer = ReferenceArch::Cyf1536H64K4.layerstack().unwrap();
        let full = build_sfnn_validation_fast_batch(feature, layer, &positions, None).unwrap();
        let short = build_packed_validation_batch(feature, layer, &positions, None, 256).unwrap();
        let stride = short.layout.max_active;
        assert!(stride <= 256);
        assert_eq!(short.buckets, full.buckets);
        for i in 0..positions.len() {
            for (a,b) in [(&short.stm, &full.stm), (&short.nstm, &full.nstm)] {
                let row = &b[i*full.layout.max_active..(i+1)*full.layout.max_active];
                assert_eq!(&a[i*stride..(i+1)*stride], &row[..stride]);
                assert!(row[stride..].iter().all(|&v| v == -1));
            }
        }
        let retry = build_packed_validation_batch(feature, layer, &positions, None, 1).unwrap();
        assert_eq!(retry.layout.max_active, full.layout.max_active);
        assert_eq!(retry.stm, full.stm); assert_eq!(retry.nstm, full.nstm);
        assert_eq!(retry.buckets, full.buckets);
    }

    #[test]
    #[ignore = "real validation fixture and 65536-position allocation"]
    fn packed_validation_real_positions_match_and_timing() {
        let teacher = std::env::var("BULLETOU_SFNN2_TEST_TEACHER").unwrap();
        let positions = read_teacher_positions_prefix(&teacher, 65_536).unwrap();
        assert_eq!(positions.len(), 65_536);
        let feature = ReferenceArch::Cyf1536H64K4.feature();
        let layer = ReferenceArch::Cyf1536H64K4.layerstack().unwrap();
        let started = std::time::Instant::now();
        let full = build_sfnn_validation_fast_batch(feature, layer, &positions, None).unwrap();
        let full_elapsed = started.elapsed();
        let started = std::time::Instant::now();
        let short = build_packed_validation_batch(feature, layer, &positions, None, 256).unwrap();
        let short_elapsed = started.elapsed();
        let stride = short.layout.max_active;
        assert!(stride <= 256);
        assert_eq!(short.buckets, full.buckets);
        for i in 0..positions.len() {
            for (a,b) in [(&short.stm, &full.stm), (&short.nstm, &full.nstm)] {
                let row = &b[i*full.layout.max_active..(i+1)*full.layout.max_active];
                assert_eq!(&a[i*stride..(i+1)*stride], &row[..stride], "position {i}");
                assert!(row[stride..].iter().all(|&v| v == -1), "position {i}");
            }
        }
        eprintln!("validation batch: full={full_elapsed:?}, compact={short_elapsed:?}, positions={}", positions.len());
    }

    #[test]
    #[ignore = "full FT1536 Threat512 CUDA integration; writes temporary checkpoints"]
    fn cyf_1536_16_64_k4_saved_training_resumes_without_progress() {
        let teacher=std::env::var("BULLETOU_SFNN2_TEST_TEACHER").unwrap();
        let nonce=std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root=std::env::temp_dir().join(format!("bulletou-k4-1536-h64-{}-{nonce}",std::process::id()));
        let arch=ReferenceArch::Cyf1536H64K4.name();
        let batch_size: usize = std::env::var("BULLETOU_PACKED_TEST_BATCH").ok().map(|v| v.parse().unwrap()).unwrap_or(1024);
        assert!(batch_size >= 4);
        let batch_arg = batch_size.to_string();
        let mut args=Args::try_parse_from(["bulletou","--teacher",&teacher,"--arch",&arch,
            "--batch-size",&batch_arg,"--positions-per-superbatch",&batch_arg,"--superbatches","1","--max-epochs","1",
            "--save-rate","1","--output",root.to_str().unwrap(),"--resume","false","--teacher-shuffle-buffer-sbs","0",
            "--buffer-mb","1","--threads","2","--loader-threads","2","--batch-queue-size","1","--optimizer","adamw",
            "--lr","0.001","--lr-min","0.0001","--loss","stockfish-2026","--score-drop-abs","0",
            "--sfnn-threat-width","512","--sfnn-threat-factorizer","--sfnn-l1-factorizer","pair","--sfnn-qat","true",
            "--test-teacher",&teacher,"--test-positions","5","--test-sample","sequential",
            "--validation-rate","1","--quantized-validation-rate","1"]).unwrap();
        if let Ok(keep) = std::env::var("BULLETOU_PACKED_TEST_FT_GRAD_KEEP") {
            args.ft_grad_keep = keep.parse().unwrap();
        }
        args.all_optim=std::env::var("BULLETOU_PACKED_TEST_ALL_OPTIM").map_or(true,|v| v!="false");
        if std::env::var_os("BULLETOU_PACKED_TEST_NO_QAT").is_some() { args.sfnn_qat = false; }
        args.epoch_settings_json = match std::env::var("BULLETOU_PACKED_TEST_SWITCH").as_deref() {
            Ok("true-false") => Some(r#"{"all_optim":{"epoch1":true,"epoch2":false}}"#.into()),
            Ok("false-true") => Some(r#"{"all_optim":{"epoch1":false,"epoch2":true}}"#.into()),
            _ if std::env::var_os("BULLETOU_PACKED_TEST_QAT_SWITCH").is_some() =>
                Some(r#"{"sfnn_qat":{"epoch1":false,"epoch2":true}}"#.into()),
            _ => None,
        };
        let identity=ReferenceArgs {arch:arch.clone(),teacher:teacher.clone(),progress_bin:PathBuf::new(),steps:2,batch_size,
            lr:0.001,device:0,seed:1,score_drop_abs:0, validation_score_drop_abs: 0,checkpoint_out:None,nn_bin_out:None,resume_from:None,
            test_teacher:Some(teacher),test_positions:5,validation_every:0,checkpoint_every:0,checkpoint_dir:None,trace_updates:false};
        let first=run_scheduled_batches(&args,&identity).unwrap(); assert_eq!(first.len(),1);
        let checkpoint=root.join("0001-0001sb");
        assert!(checkpoint.join("nn.bin").is_file()); assert!(!checkpoint.join("progress.bin").exists());
        let (_,packed)=load_numbered_checkpoint_impl(&checkpoint,&identity,Some((512,true))).unwrap();
        let packed=packed.unwrap(); assert_eq!(packed.dense.snapshot.weights[5].len(),16*64);
        // Compare integer evaluation of the exported file against the live
        // quantized GPU path, including both king buckets and Threat rows.
        let net=sfnn2_file::Network::read_layout_with_h2(std::io::BufReader::new(std::fs::File::open(checkpoint.join("nn.bin")).unwrap()),
            &arch,ReferenceArch::Cyf1536H64K4.rows(),16,1536,64).unwrap();
        let positions=read_teacher_positions_prefix(&identity.teacher,4).unwrap();
        let mut features=build_sfnn_validation_fast_batch(ReferenceArch::Cyf1536H64K4.feature(),ReferenceArch::Cyf1536H64K4.layerstack().unwrap(),&positions,None).unwrap();
        let ctx=Context::new(0).unwrap();
        let runner=make_sfnn2_packed_runner(&ctx,ReferenceArch::Cyf1536H64K4,batch_size,features.layout.max_active,1,512,true,packed.ft.shape.threat_square_factorize,true,Some(&packed)).unwrap();
        let mut short=build_packed_validation_batch(ReferenceArch::Cyf1536H64K4.feature(),ReferenceArch::Cyf1536H64K4.layerstack().unwrap(),&positions,None,256).unwrap();
        for b in [&mut features, &mut short] {
            b.stm.resize(batch_size*b.layout.max_active,-1); b.nstm.resize(batch_size*b.layout.max_active,-1);
            b.buckets.resize(batch_size,0); b.targets.resize(batch_size,0.0); b.weights.resize(batch_size,0.0);
        }
        fn batch(b: &bulletou_lib::value::FastBatchHost) -> sfnn2_runner::Batch<'_> {
            sfnn2_runner::Batch {stm:&b.stm,nstm:&b.nstm,buckets:&b.buckets,targets:&b.targets,entry_weights:&b.weights}
        }
        for quantized in [false,true] {
            assert_eq!(runner.forward(&ctx,batch(&features),quantized).unwrap(),runner.forward(&ctx,batch(&short),quantized).unwrap());
        }
        assert_eq!(runner.forward_fake_quant(&ctx,batch(&features)).unwrap(),runner.forward_fake_quant(&ctx,batch(&short)).unwrap());
        if batch_size == 65536 {
            set_native_test_env("BULLETOU_PACKED_F32_PIECE_CACHE_REFERENCE",true);
            let direct_float = runner.forward(&ctx,batch(&short),false).unwrap();
            set_native_test_env("BULLETOU_PACKED_F32_PIECE_CACHE_REFERENCE",false);
            let cached_float = runner.forward(&ctx,batch(&short),false).unwrap();
            assert_eq!(direct_float, cached_float);
            set_native_test_env("BULLETOU_PACKED_PIECE_CACHE_REFERENCE",true);
            let direct = runner.forward_fake_quant(&ctx,batch(&short)).unwrap();
            set_native_test_env("BULLETOU_PACKED_PIECE_CACHE_REFERENCE",false);
            set_native_test_env("BULLETOU_PACKED_THREAT_CACHE_REFERENCE",true);
            let piece_only = runner.forward_fake_quant(&ctx,batch(&short)).unwrap();
            set_native_test_env("BULLETOU_PACKED_THREAT_CACHE_REFERENCE",false);
            let both = runner.forward_fake_quant(&ctx,batch(&short)).unwrap();
            assert_eq!(direct, piece_only); assert_eq!(direct, both);
        }
        let gpu=runner.forward(&ctx,sfnn2_runner::Batch {stm:&features.stm,nstm:&features.nstm,buckets:&features.buckets,
            targets:&features.targets,entry_weights:&features.weights},true).unwrap();
        for i in 0..4 {
            let start=i*features.layout.max_active; let end=start+features.layout.max_active;
            let active=|v:&[i32]| v[start..end].iter().copied().filter(|x| *x>=0).map(|x| x as usize).collect::<Vec<_>>();
            let us=bulletou_lib::sfnn2_reference::integer_ft(1536,&net.ft_weights,&net.ft_bias,&active(&features.stm)).unwrap();
            let them=bulletou_lib::sfnn2_reference::integer_ft(1536,&net.ft_weights,&net.ft_bias,&active(&features.nstm)).unwrap();
            let b=&net.buckets[features.buckets[i] as usize];
            let raw=bulletou_lib::sfnn2_reference::integer_forward(&[us,them].concat(),16,64,&b.w1,&b.b1,&b.w2,&b.b2,&b.w3,b.b3).unwrap();
            assert!((gpu[i]-raw as f32/16384.0).abs()<1e-6,"position {i}");
        }
        drop(runner); drop(net); drop(packed);
        args.resume=Some(true); args.max_epochs=Some(2);
        let second=run_scheduled_batches(&args,&identity).unwrap(); assert_eq!(second.len(),1);
        assert!(root.join("0002-0001sb").join("nn.bin").is_file());
        let mut continuous = args.clone();
        continuous.resume = Some(false); continuous.output = Some(root.join("continuous"));
        continuous.save_rate = Some(0); continuous.save_epoch_end = false;
        let uninterrupted = run_scheduled_batches(&continuous, &identity).unwrap();
        assert_eq!(uninterrupted.len(), 2);
        assert!((uninterrupted[0]-first[0]).abs() < 1e-6);
        assert!((uninterrupted[1]-second[0]).abs() < 1e-6);
        assert!(root.starts_with(std::env::temp_dir())); std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    #[ignore = "CUDA test allocates a full FT1024 CYF model"]
    fn packed_cyf_ft1024_runner_builds_and_updates() {
        check_packed_export(ReferenceArch::Cyf, 32, false);
    }

    #[test]
    #[ignore = "CUDA test allocates a full FT1024 CYF model"]
    fn square_factor_export_matches_integer_forward() {
        check_packed_export(ReferenceArch::Cyf, 32, true);
    }

    #[test]
    #[ignore = "CUDA test allocates a full FT1536 Threat512 model"]
    fn square_factor_export_matches_full_sd() {
        let arch = ReferenceArch::parse("SFNNv20_halfkahm2_ThreatFullSD_1536_16_64_k29k29").unwrap();
        check_packed_export(arch, 512, true);
    }

    fn check_packed_export(arch: ReferenceArch, tw: usize, square: bool) {
        let ctx = Context::new(0).unwrap();
        let runner = make_sfnn2_packed_runner(&ctx, arch, 1, 2, 1, tw, true, square, true, None).unwrap();
        if square {
            runner.configure_threat_factors(&ctx, Some(bulletou_lib::game::inputs::threat_square_partners()), 1.0, 0.15).unwrap();
            runner.set_ft_half_gradients(true);
            runner.set_ft_half_moments(&ctx, true).unwrap();
            runner.set_ft_i8_clamp(true).unwrap();
        }
        let batch = || sfnn2_runner::Batch { stm: &[0, 73305], nstm: &[0, -1], buckets: &[0],
            targets: &[0.8], entry_weights: &[1.0] };
        let before = runner.forward(&ctx, batch(), true).unwrap()[0];
        let params = RangerUpdateParams { radam: RAdamUpdateParams { step: 1, learning_rate: 0.001, ..Default::default() },
            lookahead_period: u64::MAX, ..Default::default() };
        let loss = runner.step_with_qat_lrs_optimizer(&ctx, batch(), params, ScalarLossKind::BceWithLogits,
            1.0, true, sfnn2_runner::LayerLrMultipliers::default(), true).unwrap();
        let after = runner.forward(&ctx, batch(), true).unwrap()[0];
        assert!(before.is_finite() && after.is_finite() && loss.mean.is_finite());
        assert_ne!(before, after);
        let checkpoint = runner.packed_checkpoint(&ctx, 1, 1, 1, vec![1, 2, 3]).unwrap();
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("bulletou-packed-cyf-{}-{nonce}.bin", std::process::id()));
        if square {
            let offset = checkpoint.ft.weights.len() - 55584 * tw;
            assert!(checkpoint.ft.weights[offset..].iter().any(|&x| x != 0.0));
            let restored = make_sfnn2_packed_runner(&ctx, arch, 1, 2, 1, tw, true, true, true, Some(&checkpoint)).unwrap();
            restored.configure_threat_factors(&ctx, Some(bulletou_lib::game::inputs::threat_square_partners()), 1.0, 0.15).unwrap();
            assert_eq!(after, restored.forward(&ctx, batch(), true).unwrap()[0]);
        }
        export_packed_nn_bin(&path, &checkpoint, arch).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        let network = sfnn2_file::Network::read_layout_with_h2(std::io::BufReader::new(file),
            &arch.name(), arch.rows(), arch.stacks(), arch.width(), arch.h2()).unwrap();
        std::fs::remove_file(&path).unwrap();
        let a = bulletou_lib::sfnn2_reference::integer_ft(arch.width(), &network.ft_weights, &network.ft_bias, &[0, 73305]).unwrap();
        let b = bulletou_lib::sfnn2_reference::integer_ft(arch.width(), &network.ft_weights, &network.ft_bias, &[0]).unwrap();
        let bucket = &network.buckets[0];
        let raw = bulletou_lib::sfnn2_reference::integer_forward(&[a, b].concat(), 16, arch.h2(),
            &bucket.w1, &bucket.b1, &bucket.w2, &bucket.b2, &bucket.w3, bucket.b3).unwrap();
        assert_eq!(after, raw as f32 / 16384.0);
    }

    #[test]
    #[ignore = "CUDA and real input fixture; writes temporary full-sized checkpoints"]
    fn packed_cyf_scheduled_save_validate_and_resume() {
        let teacher = std::env::var("BULLETOU_SFNN2_TEST_TEACHER").unwrap();
        let progress = PathBuf::from(std::env::var("BULLETOU_SFNN2_PROGRESS").unwrap());
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("bulletou-packed-scheduled-{}-{nonce}", std::process::id()));
        let mut args = Args::try_parse_from([
            "bulletou", "--teacher", &teacher, "--arch", CYF_ARCH, "--sfnn-progress-bin", progress.to_str().unwrap(),
            "--batch-size", "32", "--positions-per-superbatch", "32", "--superbatches", "1", "--max-epochs", "1",
            "--save-rate", "1", "--output", root.to_str().unwrap(), "--resume", "false", "--teacher-shuffle-buffer-sbs", "0",
            "--buffer-mb", "1", "--threads", "2", "--loader-threads", "2", "--batch-queue-size", "2", "--optimizer", "adamw",
            "--lr", "0.001", "--lr-min", "0.0001", "--loss", "stockfish-2026", "--score-drop-abs", "0", "--sfnn-threat-width", "32",
            "--sfnn-threat-factorizer", "--sfnn-l1-factorizer", "pair", "--all-optim", "--sfnn-qat", "true",
            "--test-teacher", &teacher, "--test-positions", "17", "--test-sample", "sequential",
            "--validation-rate", "1", "--quantized-validation-rate", "1", "--verbose",
        ]).unwrap();
        let enabled = |name: &str| std::env::var(name).map_or(true, |value| value != "false");
        args.all_optim = enabled("BULLETOU_PACKED_TEST_ALL_OPTIM");
        args.sfnn_qat = enabled("BULLETOU_PACKED_TEST_QAT");
        args.sfnn_threat_factorizer = enabled("BULLETOU_PACKED_TEST_FACTORIZER");
        if let Ok(keep) = std::env::var("BULLETOU_PACKED_TEST_FT_GRAD_KEEP") {
            args.ft_grad_keep = keep.parse().unwrap();
        }
        let scheduled = std::env::var_os("BULLETOU_PACKED_TEST_FT_GRAD_SCHEDULE").is_some();
        if scheduled {
            args.epoch_settings_json = Some(r#"{"ft_grad_keep":{"epoch1":1.0,"epoch3":0.5}}"#.into());
            args.max_epochs = Some(2);
        }
        let factorizer = args.sfnn_threat_factorizer;
        let identity = ReferenceArgs { arch: CYF_ARCH.into(), teacher: teacher.clone(), progress_bin: progress,
            steps: 2, batch_size: 32, lr: 0.001, device: 0, seed: 1, score_drop_abs: 0, validation_score_drop_abs: 0,
            checkpoint_out: None, nn_bin_out: None, resume_from: None, test_teacher: Some(teacher),
            test_positions: 17, validation_every: 0, checkpoint_every: 0, checkpoint_dir: None, trace_updates: false };
        let first_losses = run_scheduled_batches(&args, &identity).unwrap();
        let first_epoch = if scheduled { 2 } else { 1 };
        assert_eq!(first_losses.len(), first_epoch);
        let first = root.join(format!("{first_epoch:04}-0001sb"));
        assert!(is_complete_checkpoint_dir(&first));
        assert!(first.join("nn.bin").is_file());
        let (_, packed) = load_numbered_checkpoint_impl(&first, &identity, Some((32, factorizer))).unwrap();
        assert_eq!(packed.unwrap().ft.optimizer_step, first_epoch as u64);
        assert!(load_numbered_checkpoint_impl(&first, &identity, Some((64, factorizer))).is_err());
        args.resume = Some(true); args.max_epochs = Some(first_epoch + 1);
        let resumed_losses = run_scheduled_batches(&args, &identity).unwrap();
        assert_eq!(resumed_losses.len(), 1);
        let second = root.join(format!("{:04}-0001sb", first_epoch + 1));
        assert!(is_complete_checkpoint_dir(&second));
        assert_eq!(load_numbered_checkpoint_impl(&second, &identity, Some((32, factorizer))).unwrap().1.unwrap().ft.optimizer_step, (first_epoch + 1) as u64);
        let mut continuous = args.clone();
        continuous.resume = Some(false); continuous.output = Some(root.join("continuous"));
        continuous.save_rate = Some(0); continuous.save_epoch_end = false;
        let losses = run_scheduled_batches(&continuous, &identity).unwrap();
        assert_eq!(losses.len(), first_epoch + 1);
        for (continuous, saved) in losses.iter().zip(&first_losses) {
            assert!((continuous - saved).abs() < 1e-6);
        }
        assert!((losses[first_epoch] - resumed_losses[0]).abs() < 1e-6);
        assert!(root.starts_with(std::env::temp_dir()));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    #[ignore = "GPU throughput measurement with real teacher; no checkpoint"]
    fn packed_cyf_real_teacher_four_batches() {
        let teacher = std::env::var("BULLETOU_SFNN2_TEST_TEACHER").unwrap();
        let progress = PathBuf::from(std::env::var("BULLETOU_SFNN2_PROGRESS").unwrap());
        let batch_size = std::env::var("BULLETOU_PACKED_SPEED_BATCH").ok()
            .map(|s| s.parse::<usize>().unwrap()).unwrap_or(4096);
        let batch_text = batch_size.to_string();
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("bulletou-packed-speed-{}-{nonce}", std::process::id()));
        let mut args = Args::try_parse_from([
            "bulletou", "--teacher", &teacher, "--arch", CYF_ARCH, "--sfnn-progress-bin", progress.to_str().unwrap(),
            "--batch-size", &batch_text, "--positions-per-superbatch", &batch_text, "--superbatches", "4", "--max-epochs", "1",
            "--save-rate", "0", "--save-epoch-end", "false", "--output", root.to_str().unwrap(), "--resume", "false",
            "--teacher-shuffle-buffer-sbs", "0", "--buffer-mb", "64", "--threads", "4", "--loader-threads", "2",
            "--batch-queue-size", "1", "--optimizer", "adamw", "--lr", "0.001", "--lr-min", "0.0001",
            "--loss", "stockfish-2026", "--sfnn-threat-width", "256", "--sfnn-threat-factorizer",
            "--sfnn-l1-factorizer", "pair", "--all-optim", "--sfnn-qat", "true",
        ]).unwrap();
        if std::env::var_os("BULLETOU_PACKED_SPEED_FULL_WIDTH").is_some() {
            args.sfnn_threat_width = None;
            args.sfnn_threat_factorizer = false;
        }
        let identity = ReferenceArgs { arch: CYF_ARCH.into(), teacher, progress_bin: progress,
            steps: 4, batch_size, lr: 0.001, device: 0, seed: 1, score_drop_abs: 0, validation_score_drop_abs: 0,
            checkpoint_out: None, nn_bin_out: None, resume_from: None, test_teacher: None,
            test_positions: 1, validation_every: 0, checkpoint_every: 0, checkpoint_dir: None, trace_updates: false };
        let losses = run_scheduled_batches(&args, &identity).unwrap();
        assert_eq!(losses.len(), 4);
        assert!(losses.iter().all(|x| x.is_finite()));
        if root.exists() {
            assert!(root.starts_with(std::env::temp_dir()));
            std::fs::remove_dir_all(root).unwrap();
        }
    }
    #[test]
    fn one_cycle_qat_warmup_rounds_to_exact_updates() {
        let cycle = GlobalCycle { steps: 3662400, peak: 0.000875, warmup: 1.0 / 30.0, div: 25., final_div: 40., wsd: None };
        assert_eq!(cycle.warmup_updates(), 20 * 6104);
        assert_eq!(GlobalCycle { warmup: 0., ..cycle }.warmup_updates(), 0);
        assert_eq!(GlobalCycle { steps: 5108000, warmup: 0.05, ..cycle }.warmup_updates(), 255400);
    }

    #[test]
    fn ft_qat_counts_variable_epoch_lengths() {
        let mut args = Args::try_parse_from(["bulletou", "--teacher", "missing.bin", "--arch", sfnn2_file::ARCH,
            "--ft-weight-qat-start-sb", "10", "--superbatches", "4", "--max-epochs", "3"]).unwrap();
        args.epoch_settings_json = Some(r#"{"superbatches":{"epoch1":4,"epoch2":5}}"#.into());
        assert_eq!(preceding_superbatches(&args, 1), 0);
        assert_eq!(preceding_superbatches(&args, 2) + 5, 9);
        assert_eq!(preceding_superbatches(&args, 3) + 1, args.ft_weight_qat_start_sb);
    }

    #[test]
    fn ft_qat_resume_keeps_completed_count_when_epoch_lengths_change() {
        let dir = std::env::temp_dir().join(format!("bulletou-qat-count-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        std::fs::write(dir.join(CHECKPOINT_BATCHES_PER_SUPERBATCH), "6104").unwrap();
        // Epoch 1 ended at 4 SB. The edited schedule would now count 8.
        assert_eq!(restored_superbatches(&dir, 4 * 6104, 4, || 8).unwrap() + 1, 5);
        // Older mixed-size runs can lack an integral quotient.
        assert_eq!(restored_superbatches(&dir, 4 * 6104 + 1, 1, || 5).unwrap(), 5);
        let count = dir.join(CHECKPOINT_COMPLETED_SB);
        std::fs::write(&count, "6\n").unwrap();
        assert_eq!(restored_superbatches(&dir, 8 * 6104, 2, || 10).unwrap() + 1, 7);
        for bad in ["", "x", "1", "999999"] {
            std::fs::write(&count, bad).unwrap();
            assert!(restored_superbatches(&dir, 100, 2, || 10).is_err());
        }
        std::fs::remove_file(count).unwrap();
        std::fs::remove_file(dir.join(CHECKPOINT_BATCHES_PER_SUPERBATCH)).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn periodic_ft_clip_uses_global_update_count_across_resume() {
        assert!(!periodic_ft_clip_due(0,16384));
        assert!(!periodic_ft_clip_due(16384,0));
        assert!(!periodic_ft_clip_due(16384,16383));
        assert!(periodic_ft_clip_due(16384,16384));
        let prior_steps=16000;
        assert!(periodic_ft_clip_due(16384,prior_steps+384));
        assert!(!periodic_ft_clip_due(16384,prior_steps+385));
        assert!(periodic_ft_clip_due(16384,32768));
    }
    #[test]
    #[ignore = "provide a local SFNNv20 settings file via BULLETOU_CYCLE_SETTINGS"]
    fn one_cycle_settings_preflight_without_device() {
        let path = std::env::var_os("BULLETOU_CYCLE_SETTINGS").unwrap();
        let raw = expand_settings_file_args(vec!["bulletou".into(), "--settings-file".into(), path]).unwrap();
        let args = Args::try_parse_from(raw.clone()).unwrap();
        validate_cli_options(&args, &raw).unwrap();
        let cycle = GlobalCycle::from_args(&args).unwrap().unwrap();
        for epoch in 1..=args.max_epochs.unwrap() {
            check_scheduled_epoch_settings(&args, epoch).unwrap();
        }
        let schedule = cuda_cpp_run_schedule(&args).unwrap();
        let batches = effective_batches_per_superbatch(&args).unwrap() as u64;
        if let Some(path) = std::env::var_os("BULLETOU_EXPECTED_LR_F32LE") {
            let expected = std::fs::read(path).unwrap();
            let size = effective_batch_size(&args);
            let prior = schedule.prior_positions / size;
            assert_eq!(expected.len(), (prior + schedule.total_steps) * 4);
            let check = |step: usize, actual: f32| {
                let offset = (step + prior) * 4;
                assert_eq!(actual.to_le_bytes(), expected[offset..offset+4],
                    "learning rate mismatch at update {}", prior + step + 1);
            };
            for step in 0..schedule.total_steps {
                check(step, schedule.lr_for_step(&args, step, size));
            }
            for chunk in &schedule.chunks {
                check(chunk.cumulative_steps - chunk.steps, chunk.lr_start);
                check(chunk.cumulative_steps - 1, chunk.lr_end);
            }
            eprintln!("matched {} updates and {} chunk boundaries (f32 bits)",
                schedule.total_steps, schedule.chunks.len() * 2);
        }
        eprintln!("updates per sb={batches}, cycle={cycle:?}");
        for sb in 1..=cycle.steps / batches {
            if sb <= 2 || sb % 10 == 0 {
                eprintln!("sb {sb} lr={:.12}", cycle.lr(sb * batches - 1));
            }
        }
    }

    #[test]
    fn cycle_metadata_rejects_missing_mislabeled_and_conflicting_schedules() {
        let root = std::env::temp_dir().join(format!("wsd-meta-{}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        let c = GlobalCycle { steps: 12, peak: 0.001, warmup: 0.25, div: 10., final_div: 100.,
            wsd: Some(WsdPhases::new(12, 0.25, 0.5)) };
        check_cycle_metadata(&root, None).unwrap();
        std::fs::write(root.join("bulletou-settings.json"), r#"{"lr_schedule":"wsd"}"#).unwrap();
        assert!(check_cycle_metadata(&root, None).is_err());
        assert!(check_cycle_metadata(&root, Some(c)).is_err());
        let bytes = serde_json::to_vec(&c).unwrap();
        std::fs::write(root.join("one-cycle.json"), &bytes).unwrap();
        assert!(check_cycle_metadata(&root, Some(c)).is_err());
        std::fs::write(root.join("wsd.json"), &bytes).unwrap();
        assert!(check_cycle_metadata(&root, Some(c)).is_err());
        std::fs::remove_file(root.join("one-cycle.json")).unwrap();
        check_cycle_metadata(&root, Some(c)).unwrap();
        assert!(check_cycle_metadata(&root, Some(GlobalCycle { steps: 14, ..c })).is_err());
        std::fs::remove_file(root.join("wsd.json")).unwrap();
        std::fs::remove_file(root.join("bulletou-settings.json")).unwrap();
        std::fs::remove_dir(root).unwrap();
    }

    #[test]
    fn wsd_schedule_resumes_across_teacher_and_epoch_boundaries() {
        let raw: Vec<std::ffi::OsString> = ["bulletou", "--teacher", "test.bin", "--backend", "cuda-cpp",
            "--arch", sfnn2_file::ARCH, "--superbatches", "4", "--max-epochs", "2",
            "--optimizer", "ranger", "--loss", "wrm", "--batch-size", "1024",
            "--positions-per-superbatch", "2048", "--lr", "0.001",
            "--lr-schedule", "wsd", "--lr-warmup-pct", "0.25", "--lr-decay-pct", "0.5",
            "--lr-div-factor", "10", "--lr-final-div-factor", "100"].into_iter().map(Into::into).collect();
        let mut args = Args::try_parse_from(raw.clone()).unwrap();
        validate_cli_options(&args, &raw).unwrap();
        args.epoch_settings_json = Some(r#"{"teacher":{"epoch1":"test.bin","epoch2":"next.bin"},"superbatches":{"epoch1":4,"epoch2":2}}"#.into());
        let c = GlobalCycle::from_args(&args).unwrap().unwrap();
        assert_eq!(c.steps, 12);
        assert_eq!(c.warmup_updates(), 3);
        assert_eq!(c.wsd.unwrap().decay_start, 6);
        assert_eq!(c.lr(0), (f64::from(args.lr) / 10.) as f32);
        assert!((c.lr(2) - 0.0007).abs() < 1e-9);
        for i in 3..=6 { assert_eq!(c.lr(i), args.lr); }
        for i in 7..=11 { assert!(c.lr(i) < c.lr(i - 1)); }
        assert_eq!(c.lr(11), (f64::from(args.lr) / 1000.) as f32);
        assert_eq!(c.lr(900), c.lr(11));
        let mut schedule = cuda_cpp_run_schedule(&args).unwrap();
        for i in 0..12 { assert_eq!(schedule.lr_for_step(&args, i, 1024), c.lr(i as u64)); }
        schedule.prior_positions = 8 * 1024;
        assert_eq!(schedule.lr_for_step(&args, 0, 1024), c.lr(8));
        let restored: GlobalCycle = serde_json::from_slice(&serde_json::to_vec(&c).unwrap()).unwrap();
        assert_eq!(restored, c);
        args.lr = 0.000005;
        check_scheduled_epoch_settings(&args, 2).unwrap();
        assert_eq!(GlobalCycle::from_args(&args).unwrap().unwrap().lr(5), args.lr);
        args.lr_decay_pct = None;
        assert_eq!(GlobalCycle::from_args(&args).unwrap().unwrap().wsd.unwrap().decay_start, 9);
        args.lr_decay_pct = Some(1.01);
        assert!(GlobalCycle::from_args(&args).is_err());
        args.lr_decay_pct = Some(0.5);
        args.lr_warmup_pct = Some(1.0);
        assert!(GlobalCycle::from_args(&args).is_err());
        args.lr_schedule = LrScheduleKind::OneCycle;
        assert!(GlobalCycle::from_args(&args).is_err());
        assert_eq!(WsdPhases::new(10, 0.7, 1.0), WsdPhases { warmup_steps: 7, decay_start: 7 });
        assert_eq!(WsdPhases::new(10, 0., 0.), WsdPhases { warmup_steps: 1, decay_start: 9 });
    }

    #[test]
    fn one_cycle_uses_global_updates_and_preserves_shape_on_resume() {
        let raw: Vec<std::ffi::OsString> = ["bulletou", "--teacher", "test.bin", "--backend", "cuda-cpp",
            "--arch", sfnn2_file::ARCH, "--superbatches", "2", "--max-epochs", "2",
            "--optimizer", "ranger", "--sfnn-norm-loss-strength", "0.0002", "--loss", "stockfish-2026",
            "--batch-size", "1024", "--positions-per-superbatch", "2048", "--lr", "0.001",
            "--lr-schedule", "one-cycle", "--lr-warmup-pct", "0.25", "--lr-div-factor", "10",
            "--lr-final-div-factor", "100"].into_iter().map(Into::into).collect();
        let mut args = Args::try_parse_from(raw.clone()).unwrap();
        validate_cli_options(&args, &raw).unwrap();
        check_scheduled_epoch_settings(&args, 1).unwrap();
        assert_eq!(scheduled_radam_params(&args, 3, args.lr).unwrap().beta1, 0.99);
        let c = GlobalCycle::from_args(&args).unwrap().unwrap();
        assert_eq!(c.steps, 8);
        let schedule = cuda_cpp_run_schedule(&args).unwrap();
        assert_eq!(schedule.chunks.first().unwrap().lr_start, c.lr(0));
        assert_eq!(schedule.chunks.last().unwrap().lr_end, c.lr(7));
        assert_eq!(schedule.lr_for_step(&args, 4, 1024), c.lr(4));
        let mut resumed = schedule.clone();
        resumed.prior_positions = 4 * 1024;
        assert_eq!(resumed.lr_for_step(&args, 0, 1024), c.lr(4));
        assert_eq!(c.lr(0), args.lr / 10.);
        assert_eq!(c.lr(1), args.lr);
        assert!(c.lr(4) < c.lr(3));
        assert!((c.lr(4) - 0.0005005).abs() < 1e-9);
        assert_eq!(c.lr(7), args.lr / 10. / 100.);
        assert_eq!(c.lr(8), c.lr(7));
        let restored: GlobalCycle = serde_json::from_slice(&serde_json::to_vec(&c).unwrap()).unwrap();
        assert_eq!(restored.lr(6), c.lr(6));
        args.epoch_settings_json = Some(r#"{"superbatches":{"epoch1":2,"epoch2":4}}"#.into());
        assert_eq!(GlobalCycle::from_args(&args).unwrap().unwrap().steps, 12);
        args.lr_total_steps = Some(16);
        assert_eq!(GlobalCycle::from_args(&args).unwrap().unwrap().steps, 16);
        args.warmup = true;
        assert!(GlobalCycle::from_args(&args).is_err());
        args.warmup = false;
        args.lr_warmup_pct = Some(1.1);
        assert!(GlobalCycle::from_args(&args).is_err());
        args.optimizer = OptimizerKind::AdamW;
        assert!(check_scheduled_epoch_settings(&args, 1).is_err());
    }

    #[test]
    fn normal_sfnn2_cli_requires_supported_options_and_bce() {
        let raw: Vec<std::ffi::OsString> = ["bulletou", "--teacher", "missing.bin", "--backend", "cuda-cpp",
            "--arch", sfnn2_file::ARCH, "--superbatches", "1", "--max-epochs", "1",
            "--optimizer", "radam", "--loss-bce-with-logits", "--wrm-in-offset", "0"]
            .into_iter().map(Into::into).collect();
        let args = Args::try_parse_from(raw.clone()).unwrap();
        validate_cli_options(&args, &raw).unwrap();
        let mut adam_raw = raw.clone();
        let name = adam_raw.iter().position(|s| s == "radam").unwrap();
        adam_raw[name] = "adamw".into();
        let adam = Args::try_parse_from(adam_raw.clone()).unwrap();
        assert_eq!(adam.optimizer, OptimizerKind::AdamW);
        validate_cli_options(&adam, &adam_raw).unwrap();
        check_scheduled_epoch_settings(&adam, 1).unwrap();
        let mut invalid = raw.clone();
        invalid.push("--sfnn-bn-ft".into());
        assert!(validate_cli_options(&args, &invalid).unwrap_err().contains("sfnn-bn-ft"));
        let mut other = args.clone();
        other.loss_bce_with_logits = false;
        assert!(validate_cli_options(&other, &raw).is_err());
        other.loss_bce_with_logits = true;
        other.epoch_settings_json = Some(r#"{"sfnn_ft_fp16":{"epoch1":false,"epoch2":true}}"#.into());
        validate_cli_options(&other, &raw).unwrap();
        other.epoch_settings_json = Some(r#"{"teacher":{"epoch1":"old.bin","epoch9":"new.bin"}}"#.into());
        validate_cli_options(&other, &raw).unwrap();
        other.epoch_settings_json = Some(r#"{"sfnn_l1_factorizer":{"epoch1":"pair","epoch99":"shared"}}"#.into());
        validate_cli_options(&other, &raw).unwrap();
        assert!(sfnn2_pair_setting(&other).unwrap());
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("bulletou-sfnn2-cli-options-{}-{nonce}.json", std::process::id()));
        other.epoch_settings_json = None;
        other.settings_file = Some(path.clone());
        std::fs::write(&path, r#"{"all_optim":false}"#).unwrap();
        validate_cli_options(&other, &raw).unwrap();
        std::fs::write(&path, r#"{"sfnn_bn_ft":false}"#).unwrap();
        assert!(validate_cli_options(&other, &raw).unwrap_err().contains("sfnn_bn_ft"));
        assert!(path.is_absolute() && path.starts_with(std::env::temp_dir()));
        std::fs::remove_file(path).unwrap();
    }
    #[test]
    fn scheduled_sfnn2_effective_clip_with_epoch_settings_does_not_use_legacy_arch() {
        let mut args = Args::try_parse_from([
            "bulletou", "--teacher", "missing.bin", "--backend", "cuda-cpp", "--arch", sfnn2_file::ARCH,
            "--sfnn-l1-effective-weight-clip", "--optimizer", "radam", "--lr", "0.001", "--lr-min", "0.0001",
        ]).unwrap();
        args.epoch_settings_json = Some(r#"{"lr":{"epoch1":0.001,"epoch2":0.0005}}"#.into());
        assert!(args_at_epoch(&args, 1).unwrap().sfnn_l1_effective_weight_clip);
        assert_eq!(args_at_epoch(&args, 2).unwrap().lr, 0.0005);
        check_scheduled_epoch_settings(&args, 2).unwrap();
        args.sfnn_bn_ft = true;
        assert!(args_at_epoch(&args, 1).unwrap_err().contains("not supported"));
        args.sfnn_bn_ft = false;
        args.sfnn_l1_center = true;
        assert!(args_at_epoch(&args, 1).is_err());
    }
    #[test]
    fn scheduled_factorizer_rejects_configuration_that_would_be_ignored() {
        let args = Args::try_parse_from(["bulletou", "--teacher", "missing.bin", "--arch", sfnn2_file::ARCH]).unwrap();
        assert!(validate_sfnn2_factorizer_settings(&args).is_ok());
        let mut shared = args.clone();
        shared.sfnn_factorizer = Some(SfnnFactorizerSpec::SHARED);
        assert!(validate_sfnn2_factorizer_settings(&shared).is_ok());
        let mut pair = args.clone();
        pair.sfnn_factorizer = Some(SfnnFactorizerSpec::PAIR);
        assert!(validate_sfnn2_factorizer_settings(&pair).is_ok());
        let mut none = args.clone();
        none.sfnn_factorized = Some(false);
        assert!(validate_sfnn2_factorizer_settings(&none).is_err());
        let mut alpha = args.clone();
        alpha.sfnn_factorizer_alpha = Some(SfnnFactorizerAlphaSpec { shared: 0.5, ..SfnnFactorizerAlphaSpec::ONE });
        assert!(validate_sfnn2_factorizer_settings(&alpha).is_err());
        let mut scheduled = args;
        scheduled.epoch_settings_json = Some(r#"{"sfnn_l1_factorizer":{"epoch1":"shared","epoch3":"pair"}}"#.into());
        assert!(validate_sfnn2_factorizer_settings(&scheduled).unwrap_err().contains("changes"));
        scheduled.max_epochs = Some(30);
        scheduled.epoch_settings_json = Some(r#"{"sfnn_l1_factorizer":{"epoch1":"pair","epoch99":"shared"}}"#.into());
        assert!(sfnn2_pair_setting(&scheduled).unwrap());
        scheduled.max_epochs = Some(99);
        assert!(sfnn2_pair_setting(&scheduled).unwrap_err().contains("changes"));
    }
    #[test]
    fn wrm_defaults_and_custom_parameters_match_validation() {
        let mut args = Args::try_parse_from(["bulletou", "--teacher", "missing.bin", "--arch", sfnn2_file::ARCH,
            "--loss", "wrm", "--score-drop-abs", "4144", "--superbatches", "1", "--max-epochs", "1"]).unwrap();
        let loss = scheduled_loss(&args).unwrap();
        let ReferenceLoss::Wrm { target, output_inv_scale, offset, power } = loss else { panic!() };
        assert_eq!((target.offset, target.scaling, output_inv_scale, offset, power), (0., 600., 2., 0., 2.));
        let v = reference_metrics(&[0.5], &[-0.5], &[600], &[1], loss, true).unwrap();
        assert!(v.loss < 1e-12);
        assert!((v.quantized_loss - (0.5_f64.tanh()).powi(2)).abs() < 1e-6);
        args.wrm_in_offset = 300.;
        args.loss_pow_exp = 1.5;
        let v = reference_metrics(&[0.5], &[0.0], &[0], &[1], scheduled_loss(&args).unwrap(), false).unwrap();
        let expected = (0.5 / (1.0 + (-0.5_f64).exp()) - 0.5 / (1.0 + 1.5_f64.exp())).powf(1.5);
        assert!((v.loss - expected).abs() < 1e-6);
        args.loss_pow_exp = 0.0;
        assert!(scheduled_loss(&args).is_err());
        args.loss = Some("stockfish-2026".into());
        assert!(scheduled_loss(&args).is_ok());
    }

    #[test]
    fn stockfish_2026_selection_and_validation_use_same_loss() {
        let mut args = Args::try_parse_from(["bulletou", "--teacher", "missing.bin", "--arch", sfnn2_file::ARCH,
            "--loss", "stockfish-2026", "--score-drop-abs", "0", "--superbatches", "1", "--max-epochs", "1"]).unwrap();
        let selected = scheduled_loss(&args).unwrap();
        assert!(matches!(selected, ReferenceLoss::Stockfish2026));
        let v = reference_metrics(&[-800.0 / 600.0], &[800.0 / 600.0], &[100], &[1], selected, true).unwrap();
        let p = bulletou_lib::stockfish_2026_loss::Params::default();
        assert!((v.loss - p.sample((-800.0_f32 / 600.0) as f64 * 600.0, 100.0).0).abs() < 1e-12);
        assert!((v.quantized_loss - p.sample((800.0_f32 / 600.0) as f64 * 600.0, 100.0).0).abs() < 1e-12);
        assert!(v.diagnostics.is_none());
        args.loss_bce_with_logits = true;
        assert!(scheduled_loss(&args).is_err());
    }

    #[test]
    fn scheduled_bce_uses_configured_teacher_and_output_scaling() {
        let mut args = Args::try_parse_from([
            "bulletou", "--teacher", "missing.bin", "--arch", sfnn2_file::ARCH,
            "--loss-bce-with-logits", "--wrm-nnue2score", "600", "--wrm-in-offset", "0", "--wrm-in-scaling", "340",
            "--wrm-target-offset", "80", "--wrm-target-scaling", "380", "--wrm-target-epsilon", "0.02",
            "--bce-error-weight-k", "0.5",
        ]).unwrap();
        let mode = scheduled_loss(&args).unwrap();
        let v = reference_metrics(&[0.4], &[-0.3], &[200], &[1], mode, true).unwrap();
        let target = 0.02 + 0.96 * (0.5 * (1.0 + 1.0 / (1.0 + (-120.0f32 / 380.0).exp())
            - 1.0 / (1.0 + (280.0f32 / 380.0).exp())));
        let bce = |logit: f32| (1.0 + logit.exp()).ln() - target * logit;
        assert!((v.loss - f64::from(bce(0.4 * 600.0 / 340.0))).abs() < 1e-6);
        assert!((v.quantized_loss - f64::from(bce(-0.3 * 600.0 / 340.0))).abs() < 1e-6);
        let d = v.diagnostics.unwrap();
        let t = f64::from(target);
        assert!((d.target_entropy + t * t.ln() + (1.0 - t) * (1.0 - t).ln()).abs() < 1e-6);
        assert!((d.quantized_mean_abs_logit - f64::from(0.3f32 * 600.0 / 340.0)).abs() < 1e-6);
        assert_eq!((d.non_neutral, d.sign_disagreement), (1, 1));
        assert_eq!(d.sign_disagreement_loss, Some(v.quantized_loss));
        assert_eq!(d.sign_agreement_loss, None);
        let mixed = reference_metrics(&[0.0; 3], &[0.4, 0.4, 0.0], &[200, -200, 0], &[1, -1, 0], mode, true).unwrap();
        let split = mixed.diagnostics.unwrap();
        assert_eq!((split.non_neutral, split.sign_disagreement), (2, 1));
        assert!(split.sign_disagreement_loss.unwrap() > split.sign_agreement_loss.unwrap());
        assert!(matches!(cuda_cpp_scalar_loss_kind(&args), ScalarLossKind::BceErrorWeighted { k } if k == 0.5));
        args.wrm_in_scaling = 0.0;
        assert!(scheduled_loss(&args).is_err());
    }
    #[test]
    #[ignore = "requires CUDA device"]
    fn scheduled_bce_gpu_loss_matches_teacher_probability_and_logits() {
        let args = Args::try_parse_from([
            "bulletou", "--teacher", "missing.bin", "--arch", sfnn2_file::ARCH,
            "--loss-bce-with-logits", "--wrm-nnue2score", "600", "--wrm-in-offset", "0",
            "--wrm-in-scaling", "340", "--wrm-target-offset", "80", "--wrm-target-scaling", "380",
            "--wrm-target-epsilon", "0.02",
        ]).unwrap();
        let ReferenceLoss::Bce { target, output_inv_scale } = scheduled_loss(&args).unwrap() else { panic!("expected BCE") };
        let ctx = Context::new(0).unwrap();
        let runner = sfnn2_runner::Runner::new(&ctx, 1, 1, 1, 4, 1, sfnn2_runner::InitialWeights {
            ft: &[0.1; 4], ft_bias: &[0.2; 4], l1: &[0.01; 64], l1_bias: &[0.15; 16],
            l2: &[0.02; 1024], l2_bias: &[0.1; 32], output: &[0.01; 96], output_bias: &[0.1],
        }).unwrap();
        let expected_target = [target.probability(200.0)];
        let batch = || sfnn2_runner::Batch { stm: &[0], nstm: &[0], buckets: &[0],
            targets: &expected_target, entry_weights: &[1.0] };
        let prediction = runner.forward(&ctx, batch(), true).unwrap()[0];
        let expected = bulletou_lib::validate::bce_with_logits(prediction * output_inv_scale, expected_target[0]);
        let params = RangerUpdateParams { radam: RAdamUpdateParams { learning_rate: 0.0, ..Default::default() },
            lookahead_period: u64::MAX, ..Default::default() };
        let actual = runner.step_with_qat(&ctx, batch(), params, cuda_cpp_scalar_loss_kind(&args), output_inv_scale, true).unwrap();
        assert!((actual.mean - expected).abs() < 1e-6, "GPU={} CPU={expected}", actual.mean);
    }
    #[test]
    fn scheduled_prefetch_requires_fixed_record_teacher() {
        for format in [DataFormat::Hcpe, DataFormat::Psv] { assert!(validate_sfnn2_prefetch(format, 3).is_ok()); }
        for format in [DataFormat::Hcpe3, DataFormat::Pack] {
            assert!(validate_sfnn2_prefetch(format, 1).is_ok());
            assert!(validate_sfnn2_prefetch(format, 3).is_err());
        }
    }
    #[test]
    fn scheduled_training_rejects_unimplemented_shuffle_before_reading_teacher() {
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("bulletou-sfnn2-no-shuffle-{}-{nonce}", std::process::id()));
        let args = Args::try_parse_from([
            "bulletou", "--teacher", "missing.bin", "--arch", sfnn2_file::ARCH,
            "--sfnn-progress-bin", "missing-progress.bin", "--batch-size", "16",
            "--positions-per-superbatch", "16", "--superbatches", "1", "--max-epochs", "1",
            "--output", root.to_str().unwrap(), "--resume", "false", "--optimizer", "radam",
            "--score-drop-abs", "0", "--lr", "0.001",
        ]).unwrap();
        let identity = ReferenceArgs {
            arch: sfnn2_file::ARCH.into(), teacher: "missing.bin".into(), progress_bin: "missing-progress.bin".into(),
            steps: 1, batch_size: 16, lr: 0.001, device: 0, seed: 1,
            checkpoint_out: None, nn_bin_out: None, resume_from: None, test_teacher: None,
            test_positions: 17, validation_every: 0, checkpoint_every: 0, checkpoint_dir: None,
            trace_updates: false, score_drop_abs: 0, validation_score_drop_abs: 0,
        };
        assert!(run_scheduled_batches(&args, &identity).unwrap_err().contains("does not support teacher shuffle"));
        assert!(!root.exists());
    }
    #[test]
    fn score_filters_are_independent() {
        let parse = |extra: &[&str]| Args::try_parse_from(["bulletou", "--teacher", "missing.bin",
            "--arch", sfnn2_file::ARCH, "--score-drop-abs", "4144"].into_iter().chain(extra.iter().copied())).unwrap();
        let args = parse(&[]);
        assert_eq!((args.score_drop_abs, args.validation_score_drop_abs), (4144, 0));
        let args = parse(&["--validation-score-drop-abs", "32000"]);
        assert_eq!((args.score_drop_abs, args.validation_score_drop_abs), (4144, 32000));
        assert!(score_is_included(4144, args.validation_score_drop_abs));
        assert!(!score_is_included(4144, args.score_drop_abs));
    }

    #[test]
    fn score_filter_handles_boundary_and_i16_min() {
        assert!(score_is_included(i16::MIN, 0));
        assert!(score_is_included(31999, 32000));
        assert!(score_is_included(-31999, 32000));
        assert!(!score_is_included(32000, 32000));
        assert!(!score_is_included(-32000, 32000));
        assert!(!score_is_included(i16::MIN, 32000));
        let mut positions = [0i16, 31999, -32000, i16::MIN].into_iter().map(|score| {
            let mut p = bulletou_lib::shogi::PackedSfenValue::default();
            p.as_bytes_mut()[32..34].copy_from_slice(&score.to_le_bytes());
            p
        }).collect::<Vec<_>>();
        filter_validation_scores(&mut positions, 32000);
        assert_eq!(positions.iter().map(|p| p.score()).collect::<Vec<_>>(), vec![0, 31999]);
    }
    #[test]
    #[ignore = "requires BULLETOU_SFNN2_TEACHER and BULLETOU_SFNN2_PROGRESS"]
    fn actual_teacher_batch_zero_weights_scores_at_limit() {
        use std::io::Read;
        let teacher = std::env::var("BULLETOU_SFNN2_TEACHER").unwrap();
        let progress = PathBuf::from(std::env::var("BULLETOU_SFNN2_PROGRESS").unwrap());
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("bulletou-sfnn2-score-{}-{nonce}.hcpe", std::process::id()));
        let mut rec = [0u8; 38];
        std::fs::File::open(teacher).unwrap().read_exact(&mut rec).unwrap();
        let mut data = Vec::new();
        for i in 0..64 {
            let score = if i % 2 == 0 { 0i16 } else { 32000i16 };
            rec[32..34].copy_from_slice(&score.to_le_bytes());
            data.extend_from_slice(&rec);
        }
        std::fs::write(&path, data).unwrap();
        let teacher = path.to_str().unwrap();
        let config = SfnnTeacherBatchConfig {
            skip_in_check: false,
            refill_score_drop_abs: None,
            teacher, batch_size: 16, batch_index: 0, dataloader_resume_pos: None,
            layerstack_bucket: ReferenceArch::Halfka.layerstack().unwrap().bucket_kind(),
            buffer_mb: 16, loader_threads: 1, threads: 1, queue_depth: 1,
            lambda: 1.0, scale: 400.0, win_rate_model: false, wrm_target: Default::default(),
            hard_progress_params: Some(read_sfnn_progress_params_from_progress_bin(&progress).unwrap()),
            score_drop_abs: Some(32000), teacher_shuffle_buffer_batches: 0,
            teacher_shuffle_seed: 1, profile_prepare: false, compact_sparse: false,
        };
        let mut seen = 0;
        for_each_cuda_cpp_sfnn_teacher_batch(ReferenceArch::Halfka.feature(), &config, 1, |sample| {
            assert_eq!(sample.batch.targets.len(), 16);
            assert_eq!(sample.batch.weights.iter().filter(|&&v| v == 0.0).count(), 8);
            for (&target, &weight) in sample.batch.targets.iter().zip(&sample.batch.weights) {
                if weight == 0.0 { assert!(target > 0.99); }
                else { assert_eq!(weight, 1.0); assert!((target - 0.5).abs() < 1e-6); }
            }
            seen += 1;
            Ok(())
        }).unwrap();
        assert_eq!(seen, 1);
        assert!(path.is_absolute() && path.starts_with(std::env::temp_dir()));
        std::fs::remove_file(path).unwrap();
    }
    #[test]
    #[ignore = "requires CUDA device"]
    fn scheduled_ft_clip_only_runs_at_epoch_end() {
        let args = Args::try_parse_from(["bulletou", "--teacher", "missing.bin", "--arch", sfnn2_file::ARCH,
            "--superbatches", "2"]).unwrap();
        let ctx = Context::new(0).unwrap();
        let ft = vec![1.0; 4];
        let ft_bias = vec![0.0; 4];
        let l1 = vec![0.0; 64];
        let l1_bias = vec![0.0; 16];
        let l2 = vec![0.0; 1024];
        let l2_bias = vec![0.0; 32];
        let output = vec![0.0; 96];
        let output_bias = vec![0.0];
        let runner = sfnn2_runner::Runner::new(&ctx, 1, 1, 1, 4, 1, sfnn2_runner::InitialWeights {
            ft: &ft, ft_bias: &ft_bias, l1: &l1, l1_bias: &l1_bias,
            l2: &l2, l2_bias: &l2_bias, output: &output, output_bias: &output_bias,
        }).unwrap();
        clip_scheduled_epoch_end(&args, 1, 1, &runner, &ctx).unwrap();
        assert_eq!(runner.download_weights(&ctx).unwrap()[0], ft);
        clip_scheduled_epoch_end(&args, 1, 2, &runner, &ctx).unwrap();
        assert!(runner.download_weights(&ctx).unwrap()[0].iter().all(|v| *v == 127.0 / 256.0));
        let mut periodic_args=args.clone();
        periodic_args.sfnn2_ft_clip_interval=10;
        let runner = sfnn2_runner::Runner::new(&ctx, 1, 1, 1, 4, 1, sfnn2_runner::InitialWeights {
            ft: &ft, ft_bias: &ft_bias, l1: &l1, l1_bias: &l1_bias,
            l2: &l2, l2_bias: &l2_bias, output: &output, output_bias: &output_bias,
        }).unwrap();
        clip_scheduled_epoch_end(&periodic_args, 1, 2, &runner, &ctx).unwrap();
        assert_eq!(runner.download_weights(&ctx).unwrap()[0], ft);
    }
    #[test]
    fn scheduled_radam_settings_and_future_epoch_safety_are_checked() {
        let mut args = Args::try_parse_from([
            "bulletou", "--teacher", "missing.bin", "--arch", sfnn2_file::ARCH,
            "--optimizer", "radam", "--optimizer-beta1", "0.8", "--optimizer-beta2", "0.98",
            "--optimizer-epsilon", "0.00001",
        ]).unwrap();
        args.optimizer_weight_decay = 0.02;
        let p = scheduled_radam_params(&args, 7, 0.0005).unwrap();
        assert_eq!((p.step, p.learning_rate, p.beta1, p.beta2, p.epsilon, p.decay),
            (7, 0.0005, 0.8, 0.98, 0.00001, 0.02));
        args.optimizer_weight_decay = 0.0;
        check_scheduled_epoch_settings(&args, 1).unwrap();
        args.epoch_settings_json = Some(r#"{"warmup":{"epoch1":true,"epoch2":false},"sfnn_qat":{"epoch1":false,"epoch2":true}}"#.into());
        check_scheduled_epoch_settings(&args, 1).unwrap();
        check_scheduled_epoch_settings(&args, 2).unwrap();
        assert!(!args_at_epoch(&args, 1).unwrap().sfnn_qat);
        assert!(args_at_epoch(&args, 2).unwrap().sfnn_qat);
        args.epoch_settings_json = Some(r#"{"all_optim":{"epoch1":false,"epoch2":true}}"#.into());
        check_scheduled_epoch_settings(&args, 1).unwrap();
        check_scheduled_epoch_settings(&args, 2).unwrap();
        let enabled = args_at_epoch(&args, 2).unwrap();
        assert!(enabled.sfnn_ft_fp16 && enabled.sfnn_ft_fp16_grad && enabled.sfnn_ft_fp16_act && enabled.sfnn_ft_fp16_moments);
        args.epoch_settings_json = Some(r#"{"all_optim":{"epoch1":true,"epoch2":false}}"#.into());
        assert!(args_at_epoch(&args, 1).unwrap().sfnn_ft_fp16_moments);
        assert!(!args_at_epoch(&args, 2).unwrap().sfnn_ft_fp16_moments);
        check_scheduled_epoch_settings(&args, 2).unwrap();
        args.epoch_settings_json = Some(r#"{"ft_bucket_lr_mult":{"epoch1":0.25,"epoch2":0.5}}"#.into());
        check_scheduled_epoch_settings(&args, 2).unwrap();
        assert_eq!(scheduled_layer_lrs(&args_at_epoch(&args, 1).unwrap()).ft_bucket, 0.25);
        assert_eq!(scheduled_layer_lrs(&args_at_epoch(&args, 2).unwrap()).ft_bucket, 0.5);
        args.sfnn_threat_width = Some(32);
        args.epoch_settings_json = Some(r#"{"ft_grad_keep":{"epoch1":1.0,"epoch3":0.5,"epoch5":1.0}}"#.into());
        for (epoch, expected) in [(1, 1.0), (2, 1.0), (3, 0.5), (4, 0.5), (5, 1.0)] {
            assert_eq!(args_at_epoch(&args, epoch).unwrap().ft_grad_keep, expected);
            check_scheduled_epoch_settings(&args, epoch).unwrap();
        }
        args.epoch_settings_json = Some(r#"{"ft_grad_keep":{"epoch1":1.0,"epoch3":0.01}}"#.into());
        assert!(args_at_epoch(&args, 1).is_err());
        args.epoch_settings_json = None;
        args.ft_bucket_lr_mult = -0.5;
        assert!(check_scheduled_epoch_settings(&args, 2).is_err());
        args.optimizer_beta1 = Some(1.0);
        assert!(scheduled_radam_params(&args, 1, 0.001).is_err());
    }
    #[test]
    fn unsaved_validation_summary_keeps_float_and_quantized_results_separate() {
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("bulletou-sfnn2-val-boundary-{}-{nonce}", std::process::id()));
        let args = Args::try_parse_from([
            "bulletou", "--teacher", "missing.bin", "--arch", sfnn2_file::ARCH,
            "--sfnn-progress-bin", "missing-progress.bin", "--batch-size", "16", "--score-drop-abs", "0",
            "--output", root.to_str().unwrap(), "--resume", "false", "--optimizer", "radam", "--lr", "0.001",
            "--superbatches", "2", "--max-epochs", "1", "--save-rate", "2", "--validation-rate", "1",
            "--test-teacher", "missing-validation.bin",
        ]).unwrap();
        let log = CudaCppCheckpointLog {
            epoch: 1, superbatch: 1, curr_batch: 1, prior_positions: 0, train_steps: 1,
            test_metrics: None, lr_start: 0.001, lr_end: 0.001,
            dataloader_pos: bulletou_lib::value::TeacherDataloaderPos { byte_offset: 0, plies: 0 },
        };
        let metrics = ReferenceValidation { positions: 17, decisive: 17, accuracy: Some(0.6),
            quantized_accuracy: Some(0.5), loss: 0.7, quantized_loss: 0.8, diagnostics: None };
        append_sfnn2_validation_summary(&args, log, metrics, true, false).unwrap();
        append_sfnn2_validation_summary(&args, log, metrics, false, true).unwrap();
        let content = std::fs::read_to_string(root.join(SUMMARY_LEARN_LOG_NAME)).unwrap();
        let rows: Vec<_> = content.lines().skip(1).map(split_log_csv_row).collect();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].len(), 20);
        assert_eq!(&rows[0][3..7], &["0.600000", "0.70000000", "-", "-"]);
        assert_eq!(&rows[1][3..7], &["-", "-", "0.500000", "0.80000000"]);
        assert_eq!(rows[0][19], "-");
        assert!(root.is_absolute() && root.starts_with(std::env::temp_dir()));
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn checkpoint_metric_updates_preserve_csv_and_saved_state_on_failure() {
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("bulletou-sfnn2-metrics-{}-{nonce}", std::process::id()));
        let checkpoint = root.join("0001-0002sb");
        std::fs::create_dir_all(&checkpoint).unwrap();
        std::fs::write(checkpoint.join("state.bin"), b"saved state").unwrap();
        std::fs::write(checkpoint.join("learn.log"), format!(
            "{LEARN_LOG_HEADER}\neval,1,2,3,-,-,-,-,0.001,0.001,1,100,\"a,b\"\n"
        )).unwrap();
        let row = ["eval", "1", "2", "-", "-", "-", "-", "0.001", "0.001", "1", "100",
            "\"a,b\"", "-", "1", "", "", "", "", "", "0001-0002sb"].join(",");
        std::fs::write(root.join(SUMMARY_LEARN_LOG_NAME), format!("{SUMMARY_LEARN_LOG_HEADER}\n{row}\n")).unwrap();
        let metrics = ReferenceValidation {
            positions: 17, decisive: 0, accuracy: None, quantized_accuracy: None,
            loss: 0.7, quantized_loss: 0.8, diagnostics: None,
        };
        update_sfnn2_checkpoint_metrics(&checkpoint, &root, 1, 2, metrics, true, true).unwrap();
        for (path, index) in [(checkpoint.join("learn.log"), 4), (root.join(SUMMARY_LEARN_LOG_NAME), 3)] {
            let content = std::fs::read_to_string(path).unwrap();
            let fields = split_log_csv_row(content.lines().nth(1).unwrap());
            assert_eq!(&fields[index..index + 4], &["-", "0.70000000", "-", "0.80000000"]);
            assert!(content.contains("\"a,b\""));
        }
        std::fs::write(root.join(SUMMARY_LEARN_LOG_NAME), b"bad header\n").unwrap();
        assert!(update_sfnn2_checkpoint_metrics(&checkpoint, &root, 1, 2, metrics, true, true).is_err());
        assert_eq!(std::fs::read(checkpoint.join("state.bin")).unwrap(), b"saved state");
        assert!(root.is_absolute() && root.starts_with(std::env::temp_dir()));
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn scheduled_fresh_run_rejects_existing_summary_before_opening_teacher() {
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("bulletou-sfnn2-existing-{}-{nonce}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        let summary = root.join(SUMMARY_LEARN_LOG_NAME);
        std::fs::write(&summary, b"keep existing summary").unwrap();
        let args = Args::try_parse_from([
            "bulletou", "--teacher", "missing.bin", "--arch", sfnn2_file::ARCH,
            "--sfnn-progress-bin", "missing-progress.bin", "--batch-size", "16",
            "--score-drop-abs", "0",
            "--output", root.to_str().unwrap(), "--resume", "false", "--optimizer", "radam",
            "--lr", "0.001", "--superbatches", "1", "--max-epochs", "1",
        ]).unwrap();
        let identity = ReferenceArgs {
            arch: sfnn2_file::ARCH.into(), teacher: "missing.bin".into(), progress_bin: "missing-progress.bin".into(),
            steps: 1, batch_size: 16, lr: 0.001, device: 0, seed: 1,
            checkpoint_out: None, nn_bin_out: None, resume_from: None,
            test_teacher: None, test_positions: 1024, validation_every: 0,
            checkpoint_every: 0, checkpoint_dir: None, trace_updates: false, score_drop_abs: 0, validation_score_drop_abs: 0,
        };
        assert!(run_scheduled_batches(&args, &identity).unwrap_err().contains("existing checkpoints or summary"));
        assert_eq!(std::fs::read(&summary).unwrap(), b"keep existing summary");
        assert!(root.is_absolute() && root.starts_with(std::env::temp_dir()));
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    #[ignore = "requires BULLETOU_SFNN2_TEACHER, BULLETOU_SFNN2_PROGRESS and BULLETOU_SFNN2_TEST_TEACHER; writes temporary checkpoints"]
    fn stockfish_2026_training_saves_validates_and_resumes() {
        let teacher = std::env::var("BULLETOU_SFNN2_TEACHER").unwrap();
        let progress = PathBuf::from(std::env::var("BULLETOU_SFNN2_PROGRESS").unwrap());
        let test_teacher = std::env::var("BULLETOU_SFNN2_TEST_TEACHER").unwrap();
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("bulletou-sfnn2-sf-loss-{}-{nonce}", std::process::id()));
        let mut args = Args::try_parse_from([
            "bulletou", "--teacher", &teacher, "--arch", sfnn2_file::ARCH, "--loss", "stockfish-2026",
            "--sfnn-progress-bin", progress.to_str().unwrap(), "--batch-size", "32",
            "--positions-per-superbatch", "32", "--superbatches", "1", "--max-epochs", "1",
            "--save-rate", "1", "--output", root.to_str().unwrap(), "--resume", "false",
            "--teacher-shuffle-buffer-sbs", "0", "--buffer-mb", "1", "--threads", "2",
            "--loader-threads", "2", "--batch-queue-size", "3", "--optimizer", "radam",
            "--lr", "0.001", "--lr-min", "0.0001", "--test-teacher", &test_teacher,
            "--test-positions", "17", "--test-sample", "sequential", "--validation-rate", "1",
            "--quantized-validation-rate", "1", "--score-drop-abs", "0",
        ]).unwrap();
        let identity = ReferenceArgs {
            arch: sfnn2_file::ARCH.into(), teacher, progress_bin: progress,
            steps: 2, batch_size: 32, lr: 0.001, device: 0, seed: 1,
            checkpoint_out: None, nn_bin_out: None, resume_from: None,
            test_teacher: Some(test_teacher), test_positions: 17, validation_every: 0,
            checkpoint_every: 0, checkpoint_dir: None, trace_updates: false, score_drop_abs: 0, validation_score_drop_abs: 0,
        };
        assert_eq!(run_scheduled_batches(&args, &identity).unwrap().len(), 1);
        let checkpoint = root.join("0001-0001sb");
        assert_eq!(std::fs::read_to_string(checkpoint.join("sfnn2-loss.txt")).unwrap().trim(), "stockfish-2026");
        args.resume = Some(true);
        args.max_epochs = Some(2);
        let mut mismatch = args.clone(); mismatch.loss = None; mismatch.loss_bce_with_logits = true;
        assert!(run_scheduled_batches(&mismatch, &identity).unwrap_err().contains("checkpoint loss"));
        assert_eq!(run_scheduled_batches(&args, &identity).unwrap().len(), 1);
        let summary = std::fs::read_to_string(root.join(SUMMARY_LEARN_LOG_NAME)).unwrap();
        assert!(summary.contains("0001-0001sb") && summary.contains("0002-0001sb"));
        assert!(root.is_absolute() && root.starts_with(std::env::temp_dir()));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    #[ignore = "requires BULLETOU_SFNN2_TEACHER, BULLETOU_SFNN2_PROGRESS and BULLETOU_SFNN2_TEST_TEACHER; writes temporary checkpoints"]
    fn k5_sfnn2_pair_training_checkpoint_and_resume() {
        let teacher = std::env::var("BULLETOU_SFNN2_TEACHER").unwrap();
        let progress = PathBuf::from(std::env::var("BULLETOU_SFNN2_PROGRESS").unwrap());
        let test_teacher = std::env::var("BULLETOU_SFNN2_TEST_TEACHER").unwrap();
        let name = "SFNNv20_halfkahm2_1024_16_32_k5k5_progress8";
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("bulletou-sfnn2-k5-{}-{nonce}", std::process::id()));
        let mut args = Args::try_parse_from([
            "bulletou", "--teacher", &teacher, "--arch", name, "--loss", "stockfish-2026",
            "--sfnn-progress-bin", progress.to_str().unwrap(), "--batch-size", "32",
            "--positions-per-superbatch", "32", "--superbatches", "1", "--max-epochs", "1",
            "--save-rate", "1", "--output", root.to_str().unwrap(), "--resume", "false",
            "--teacher-shuffle-buffer-sbs", "0", "--buffer-mb", "1", "--threads", "2",
            "--loader-threads", "2", "--batch-queue-size", "1", "--optimizer", "radam",
            "--lr", "0.001", "--lr-min", "0.0001", "--test-teacher", &test_teacher,
            "--test-positions", "17", "--test-sample", "sequential", "--validation-rate", "1",
            "--quantized-validation-rate", "1", "--sfnn-l1-factorizer", "pair",
        ]).unwrap();
        let identity = ReferenceArgs {
            arch: name.into(), teacher, progress_bin: progress, steps: 2, batch_size: 32,
            lr: 0.001, device: 0, seed: 1, checkpoint_out: None, nn_bin_out: None, resume_from: None,
            test_teacher: Some(test_teacher), test_positions: 17, validation_every: 0,
            checkpoint_every: 0, checkpoint_dir: None, trace_updates: false, score_drop_abs: 0, validation_score_drop_abs: 0,
        };
        assert_eq!(run_scheduled_batches(&args, &identity).unwrap().len(), 1);
        let checkpoint = root.join("0001-0001sb");
        assert!(is_complete_checkpoint_dir(&checkpoint));
        assert!(checkpoint.join("nn.bin").is_file());
        args.resume = Some(true); args.max_epochs = Some(2);
        assert_eq!(run_scheduled_batches(&args, &identity).unwrap().len(), 1);
        assert!(is_complete_checkpoint_dir(&root.join("0002-0001sb")));
        assert!(root.is_absolute() && root.starts_with(std::env::temp_dir()));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    #[ignore = "requires BULLETOU_SFNN2_TEST_TEACHER (HCPE), BULLETOU_SFNN2_PROGRESS and CUDA; writes temporary checkpoints"]
    fn scheduled_teacher_switch_starts_at_zero_and_resumes() {
        let source = std::env::var("BULLETOU_SFNN2_TEST_TEACHER").unwrap();
        let progress = PathBuf::from(std::env::var("BULLETOU_SFNN2_PROGRESS").unwrap());
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("bulletou-teacher-switch-{}-{nonce}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let record_size = bulletou_lib::value::loader::hcpe::HCPE_RECORD_SIZE;
        let mut records = vec![0u8; record_size * 256];
        std::io::Read::read_exact(&mut std::fs::File::open(source).unwrap(), &mut records).unwrap();
        let a = root.join("a.hcpe");
        let b = root.join("b.hcpe");
        std::fs::write(&a, &records[..record_size * 128]).unwrap();
        std::fs::write(&b, &records[record_size * 128..]).unwrap();
        let a = a.to_str().unwrap();
        let b = b.to_str().unwrap();
        let output = root.join("output");
        let settings_path = root.join("settings.json");
        std::fs::write(&settings_path, serde_json::json!({
            "arch": sfnn2_file::ARCH, "teacher": {"epoch1": a, "epoch2": b, "epoch4": a}
        }).to_string()).unwrap();
        let mut cli = vec![std::ffi::OsString::from("bulletou")];
        cli.extend(bulletou_settings_json_args(&settings_path).unwrap());
        let parsed = Args::try_parse_from(cli).unwrap();
        for (epoch, expected) in [(1, a), (2, b), (3, b), (4, a)] {
            assert_eq!(args_at_epoch(&parsed, epoch).unwrap().teacher, expected);
        }
        let mut args = Args::try_parse_from([
            "bulletou", "--teacher", a, "--arch", sfnn2_file::ARCH,
            "--sfnn-progress-bin", progress.to_str().unwrap(), "--batch-size", "32",
            "--positions-per-superbatch", "32", "--superbatches", "1", "--max-epochs", "1",
            "--save-rate", "1", "--output", output.to_str().unwrap(), "--resume", "false",
            "--teacher-shuffle-buffer-sbs", "0", "--buffer-mb", "1", "--threads", "2",
            "--loader-threads", "2", "--batch-queue-size", "1", "--optimizer", "radam",
            "--lr", "0.001", "--lr-min", "0.0001", "--score-drop-abs", "0",
        ]).unwrap();
        let identity = ReferenceArgs {
            arch: sfnn2_file::ARCH.into(), teacher: a.into(), progress_bin: progress,
            steps: 1, batch_size: 32, lr: 0.001, device: 0, seed: 1, score_drop_abs: 0, validation_score_drop_abs: 0,
            checkpoint_out: None, nn_bin_out: None, resume_from: None, test_teacher: None,
            test_positions: 1, validation_every: 0, checkpoint_every: 0, checkpoint_dir: None,
            trace_updates: false,
        };
        assert_eq!(run_scheduled_batches(&args, &identity).unwrap().len(), 1);
        args.resume = Some(true);
        args.epoch_settings_json = Some(serde_json::json!({"teacher": {"epoch1": a, "epoch2": b, "epoch4": a}}).to_string());
        validate_cli_options(&args, &[std::ffi::OsString::from("bulletou")]).unwrap();
        args.max_epochs = Some(2);
        assert_eq!(run_scheduled_batches(&args, &identity).unwrap().len(), 1);
        args.max_epochs = Some(4);
        assert_eq!(run_scheduled_batches(&args, &identity).unwrap().len(), 2);
        for (epoch, teacher, records_read) in [(1, a, 32), (2, b, 32), (3, b, 64), (4, a, 32)] {
            let dir = output.join(format!("{epoch:04}-0001sb"));
            assert_eq!(std::fs::read_to_string(dir.join("teacher.txt")).unwrap().trim(), teacher);
            let pos = read_dataloader_pos_file(&dir.join("dataloader_pos.txt")).unwrap();
            assert_eq!(pos.byte_offset, (records_read * record_size) as u64);
            assert_eq!(pos.plies, 0);
        }
        let summary = std::fs::read_to_string(output.join(SUMMARY_LEARN_LOG_NAME)).unwrap();
        for epoch in 1..=4 { assert!(summary.contains(&format!("{epoch:04}-0001sb"))); }
        assert!(root.starts_with(std::env::temp_dir()));
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    #[ignore = "requires BULLETOU_SFNN2_TEACHER and BULLETOU_SFNN2_PROGRESS; writes ~2.5 GiB"]
    fn actual_adamw_saves_and_resumes_without_optimizer_mismatch() {
        let teacher = std::env::var("BULLETOU_SFNN2_TEACHER").unwrap();
        let progress = PathBuf::from(std::env::var("BULLETOU_SFNN2_PROGRESS").unwrap());
        let cyf = std::env::var_os("BULLETOU_SFNN2_TEST_CYF").is_some();
        let arch = if cyf { CYF_ARCH } else { sfnn2_file::ARCH };
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("bulletou-sfnn2-adamw-{}-{nonce}", std::process::id()));
        let mut args = Args::try_parse_from([
            "bulletou", "--teacher", &teacher, "--arch", arch,
            "--sfnn-progress-bin", progress.to_str().unwrap(), "--batch-size", "32",
            "--positions-per-superbatch", "32", "--superbatches", "1", "--max-epochs", "1",
            "--save-rate", "1", "--output", root.to_str().unwrap(), "--resume", "false",
            "--teacher-shuffle-buffer-sbs", "0", "--buffer-mb", "1", "--threads", "2",
            "--loader-threads", "2", "--batch-queue-size", "1",
            "--optimizer", "adamw", "--lr", "0.001", "--lr-min", "0.0001", "--score-drop-abs", "0",
        ]).unwrap();
        if std::env::var_os("BULLETOU_SFNN2_TEST_PAIR").is_some() {
            args.epoch_settings_json = Some(r#"{"sfnn_l1_factorizer":{"epoch1":"pair","epoch99":"shared"}}"#.into());
        }
        let chosen = if std::env::var_os("BULLETOU_SFNN2_TEST_RADAM").is_some() { OptimizerKind::RAdam } else { OptimizerKind::AdamW };
        args.optimizer = chosen;
        if std::env::var_os("BULLETOU_SFNN2_TEST_ALL_OPTIM").is_some() { args.all_optim = true; }
        if std::env::var_os("BULLETOU_SFNN2_TEST_CLIP").is_some() {
            args.sfnn2_ft_clip_interval=2;
            args.verbose=true;
            args.test_teacher=Some(PathBuf::from(&teacher));
            args.test_positions=Some(ValidationPositionCount::Count(17));
            args.validation_rate=Some(1);
            args.quantized_validation_rate=Some(1);
        }
        let identity = ReferenceArgs {
            arch: arch.into(), teacher, progress_bin: progress,
            steps: 2, batch_size: 32, lr: 0.001, device: 0, seed: 1,
            checkpoint_out: None, nn_bin_out: None, resume_from: None,
            test_teacher: None, test_positions: 17, validation_every: 0,
            checkpoint_every: 0, checkpoint_dir: None, trace_updates: false, score_drop_abs: 0, validation_score_drop_abs: 0,
        };
        assert_eq!(run_scheduled_batches(&args, &identity).unwrap().len(), 1);
        let checkpoint = root.join("0001-0001sb");
        assert_eq!(std::fs::read_to_string(checkpoint.join("sfnn2-optimizer.txt")).unwrap().trim(), chosen.cli_name());
        if std::env::var_os("BULLETOU_SFNN2_TEST_PAIR").is_some() {
            let state = sfnn2_checkpoint::Checkpoint::load(&checkpoint.join("state.bin")).unwrap();
            let w = &state.snapshot.weights;
            assert_eq!(w.len(), 12);
            let file = std::fs::File::open(checkpoint.join("nn.bin")).unwrap();
            let nn = if cyf { sfnn2_file::CyfNetwork::read(file).unwrap().inner } else { sfnn2_file::Network::read(file).unwrap() };
            let stride = 16*sfnn2_file::FT_WIDTH;
            for i in 0..32 {
                let mut factor = w[8][i];
                let terms: &[usize] = if cyf { &[0] } else { &[0,3,6,78] };
                for &a in terms { factor += w[10][a*stride+i]; }
                let expected = sfnn2_file::quantize(w[2][i] + factor,128.0,127).unwrap() as i8;
                assert_eq!(nn.buckets[0].w1[i], expected);
            }
        }
        args.resume = Some(true);
        args.max_epochs = Some(2);
        args.optimizer = if chosen == OptimizerKind::RAdam { OptimizerKind::AdamW } else { OptimizerKind::RAdam };
        assert!(run_scheduled_batches(&args, &identity).unwrap_err().contains("checkpoint optimizer is"));
        args.optimizer = chosen;
        assert_eq!(run_scheduled_batches(&args, &identity).unwrap().len(), 1);
        assert!(is_complete_checkpoint_dir(&root.join("0002-0001sb")));
        assert!(root.starts_with(std::env::temp_dir()));
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    #[ignore = "requires BULLETOU_SFNN2_TEACHER and BULLETOU_SFNN2_PROGRESS; writes ~2.5 GiB"]
    fn actual_scheduled_training_saves_and_resumes_across_epochs() {
        let teacher = std::env::var("BULLETOU_SFNN2_TEACHER").unwrap();
        let progress = PathBuf::from(std::env::var("BULLETOU_SFNN2_PROGRESS").unwrap());
        let test_teacher = std::env::var("BULLETOU_SFNN2_TEST_TEACHER").unwrap();
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("bulletou-sfnn2-scheduled-{}-{nonce}", std::process::id()));
        let mut args = Args::try_parse_from([
            "bulletou", "--teacher", &teacher, "--arch", sfnn2_file::ARCH,
            "--sfnn-progress-bin", progress.to_str().unwrap(), "--batch-size", "32",
            "--positions-per-superbatch", "32", "--superbatches", "1", "--max-epochs", "1",
            "--save-rate", "1", "--output", root.to_str().unwrap(), "--resume", "false",
            "--teacher-shuffle-buffer-sbs", "0", "--buffer-mb", "1", "--threads", "2",
            "--loader-threads", "2", "--batch-queue-size", "3",
            "--optimizer", "radam", "--lr", "0.001", "--lr-min", "0.0001",
            "--test-teacher", &test_teacher, "--test-positions", "17", "--test-sample", "sequential",
            "--score-drop-abs", "32000", "--validation-rate", "1", "--quantized-validation-rate", "1",
        ]).unwrap();
        let identity = ReferenceArgs {
            arch: sfnn2_file::ARCH.into(), teacher, progress_bin: progress,
            steps: 2, batch_size: 32, lr: 0.001, device: 0, seed: 1,
            checkpoint_out: None, nn_bin_out: None, resume_from: None,
            test_teacher: Some(test_teacher), test_positions: 17, validation_every: 0,
            checkpoint_every: 0, checkpoint_dir: None, trace_updates: false, score_drop_abs: 32000, validation_score_drop_abs: 0,
        };
        let first = run_scheduled_batches(&args, &identity).unwrap();
        assert_eq!(first.len(), 1);
        assert!(is_complete_checkpoint_dir(&root.join("0001-0001sb")));
        args.resume = Some(true);
        args.max_epochs = Some(2);
        let resumed = run_scheduled_batches(&args, &identity).unwrap();
        assert_eq!(resumed.len(), 1);
        assert!(is_complete_checkpoint_dir(&root.join("0002-0001sb")));
        let continuous = run(&identity).unwrap();
        assert!((first[0] - continuous.first_loss).abs() < 1e-7);
        assert!((resumed[0] - continuous.last_loss).abs() < 1e-7);
        let summary = std::fs::read_to_string(root.join(SUMMARY_LEARN_LOG_NAME)).unwrap();
        assert!(summary.contains("0001-0001sb") && summary.contains("0002-0001sb"));
        let final_line = summary.lines().find(|line| line.contains("0002-0001sb")).unwrap();
        let fields = split_log_csv_row(final_line);
        let expected = continuous.validation.unwrap();
        for (index, value) in [(3, expected.accuracy.unwrap()), (4, expected.loss),
            (5, expected.quantized_accuracy.unwrap()), (6, expected.quantized_loss)] {
            assert!((fields[index].parse::<f64>().unwrap() - value).abs() < 1e-6);
        }
        let learn = std::fs::read_to_string(root.join("0002-0001sb").join("learn.log")).unwrap();
        let fields = split_log_csv_row(learn.lines().nth(1).unwrap());
        for (index, value) in [(4, expected.accuracy.unwrap()), (5, expected.loss),
            (6, expected.quantized_accuracy.unwrap()), (7, expected.quantized_loss)] {
            assert!((fields[index].parse::<f64>().unwrap() - value).abs() < 1e-6);
        }
        assert!(root.is_absolute() && root.starts_with(std::env::temp_dir()));
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    #[ignore = "requires real teacher and progress; writes ~3.8 GiB temporary checkpoints"]
    fn actual_scheduled_all_optim_switches_and_resumes() {
        let teacher = std::env::var("BULLETOU_SFNN2_TEACHER").unwrap();
        let progress = PathBuf::from(std::env::var("BULLETOU_SFNN2_PROGRESS").unwrap());
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("bulletou-sfnn2-all-optim-{}-{nonce}", std::process::id()));
        let mut args = Args::try_parse_from([
            "bulletou", "--teacher", &teacher, "--arch", sfnn2_file::ARCH,
            "--sfnn-progress-bin", progress.to_str().unwrap(), "--batch-size", "32",
            "--positions-per-superbatch", "32", "--superbatches", "1", "--max-epochs", "1",
            "--save-rate", "1", "--output", root.to_str().unwrap(), "--resume", "false",
            "--teacher-shuffle-buffer-sbs", "0", "--buffer-mb", "1", "--threads", "2",
            "--loader-threads", "2", "--batch-queue-size", "3", "--optimizer", "radam",
            "--lr", "0.001", "--lr-min", "0.0001", "--loss-bce-with-logits", "--wrm-in-offset", "0",
        ]).unwrap();
        args.epoch_settings_json = Some(r#"{"all_optim":{"epoch1":true,"epoch2":false,"epoch3":true}}"#.into());
        let identity = ReferenceArgs {
            arch: sfnn2_file::ARCH.into(), teacher, progress_bin: progress, steps: 3, batch_size: 32,
            lr: 0.001, device: 0, seed: 1, checkpoint_out: None, nn_bin_out: None, resume_from: None,
            test_teacher: None, test_positions: 1, validation_every: 0, checkpoint_every: 0,
            checkpoint_dir: None, trace_updates: false, score_drop_abs: 0, validation_score_drop_abs: 0,
        };
        let first = run_scheduled_batches(&args, &identity).unwrap();
        assert!(is_complete_checkpoint_dir(&root.join("0001-0001sb")));
        args.resume = Some(true); args.max_epochs = Some(3);
        let resumed = run_scheduled_batches(&args, &identity).unwrap();
        assert_eq!(resumed.len(), 2);
        assert!(is_complete_checkpoint_dir(&root.join("0002-0001sb")));
        assert!(is_complete_checkpoint_dir(&root.join("0003-0001sb")));
        let mut continuous_args = args.clone();
        continuous_args.resume = Some(false); continuous_args.save_rate = Some(0);
        continuous_args.save_epoch_end = false; continuous_args.output = Some(root.join("continuous"));
        let continuous = run_scheduled_batches(&continuous_args, &identity).unwrap();
        assert_eq!(continuous.len(), 3);
        assert!((continuous[0] - first[0]).abs() < 1e-7);
        for i in 0..2 { assert!((continuous[i+1] - resumed[i]).abs() < 1e-7); }
        let summary = std::fs::read_to_string(root.join(SUMMARY_LEARN_LOG_NAME)).unwrap();
        for epoch in 1..=3 { assert!(summary.contains(&format!("{epoch:04}-0001sb"))); }
        assert!(root.is_absolute() && root.starts_with(std::env::temp_dir()));
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    #[ignore = "requires real teacher and progress; writes ~1.3 GiB temporary checkpoint"]
    fn actual_all_optim_resumes_within_epoch() {
        let teacher = std::env::var("BULLETOU_SFNN2_TEACHER").unwrap();
        let progress = PathBuf::from(std::env::var("BULLETOU_SFNN2_PROGRESS").unwrap());
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("bulletou-sfnn2-all-optim-mid-{}-{nonce}", std::process::id()));
        let mut args = Args::try_parse_from([
            "bulletou", "--teacher", &teacher, "--arch", sfnn2_file::ARCH,
            "--sfnn-progress-bin", progress.to_str().unwrap(), "--batch-size", "32",
            "--positions-per-superbatch", "32", "--superbatches", "3", "--max-epochs", "1",
            "--save-rate", "2", "--save-epoch-end", "false", "--output", root.to_str().unwrap(),
            "--resume", "false", "--teacher-shuffle-buffer-sbs", "0", "--buffer-mb", "1",
            "--threads", "2", "--loader-threads", "2", "--batch-queue-size", "3",
            "--optimizer", "radam", "--lr", "0.001", "--lr-min", "0.0001",
            "--loss-bce-with-logits", "--wrm-in-offset", "0", "--all-optim",
            "--test-teacher", &teacher, "--test-positions", "17", "--test-sample", "sequential",
            "--validation-rate", "1", "--quantized-validation-rate", "1",
        ]).unwrap();
        args.apply_all_optim();
        let identity = ReferenceArgs {
            arch: sfnn2_file::ARCH.into(), teacher, progress_bin: progress, steps: 3, batch_size: 32,
            lr: 0.001, device: 0, seed: 1, checkpoint_out: None, nn_bin_out: None, resume_from: None,
            test_teacher: None, test_positions: 1, validation_every: 0, checkpoint_every: 0,
            checkpoint_dir: None, trace_updates: false, score_drop_abs: 0, validation_score_drop_abs: 0,
        };
        let initial = run_scheduled_batches(&args, &identity).unwrap();
        assert_eq!(initial.len(), 3);
        assert!(is_complete_checkpoint_dir(&root.join("0001-0002sb")));
        let before = std::fs::read_to_string(root.join(SUMMARY_LEARN_LOG_NAME)).unwrap();
        let rows: Vec<_> = before.lines().skip(1).map(split_log_csv_row).collect();
        args.resume = Some(true);
        let resumed = run_scheduled_batches(&args, &identity).unwrap();
        assert_eq!(resumed.len(), 1);
        assert!((initial[2] - resumed[0]).abs() < 1e-7);
        let after = std::fs::read_to_string(root.join(SUMMARY_LEARN_LOG_NAME)).unwrap();
        let after_rows: Vec<_> = after.lines().skip(1).map(split_log_csv_row).collect();
        assert_eq!(&rows[2][1..7], &after_rows[2][1..7]);
        assert!(root.is_absolute() && root.starts_with(std::env::temp_dir()));
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    #[ignore = "requires real teacher, progress and CYF-sized GPU memory"]
    fn actual_cyf_all_optim_trains() {
        let teacher = std::env::var("BULLETOU_SFNN2_TEACHER").unwrap();
        let progress = PathBuf::from(std::env::var("BULLETOU_SFNN2_PROGRESS").unwrap());
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("bulletou-sfnn2-cyf-all-optim-{}-{nonce}", std::process::id()));
        let mut args = Args::try_parse_from([
            "bulletou", "--teacher", &teacher, "--arch", CYF_ARCH,
            "--sfnn-progress-bin", progress.to_str().unwrap(), "--batch-size", "16",
            "--positions-per-superbatch", "16", "--superbatches", "2", "--max-epochs", "1",
            "--save-rate", "0", "--save-epoch-end", "false", "--output", root.to_str().unwrap(),
            "--resume", "false", "--teacher-shuffle-buffer-sbs", "0", "--buffer-mb", "1",
            "--threads", "2", "--loader-threads", "2", "--batch-queue-size", "1",
            "--optimizer", "radam", "--lr", "0.001", "--lr-min", "0.0001",
            "--loss-bce-with-logits", "--wrm-in-offset", "0", "--all-optim",
            "--test-teacher", &teacher, "--test-positions", "17", "--test-sample", "sequential",
            "--validation-rate", "1", "--quantized-validation-rate", "1",
        ]).unwrap();
        args.apply_all_optim();
        let identity = ReferenceArgs {
            arch: CYF_ARCH.into(), teacher, progress_bin: progress, steps: 2, batch_size: 16,
            lr: 0.001, device: 0, seed: 1, checkpoint_out: None, nn_bin_out: None, resume_from: None,
            test_teacher: None, test_positions: 1, validation_every: 0, checkpoint_every: 0,
            checkpoint_dir: None, trace_updates: false, score_drop_abs: 0, validation_score_drop_abs: 0,
        };
        let losses = run_scheduled_batches(&args, &identity).unwrap();
        assert_eq!(losses.len(), 2);
        assert!(losses.iter().all(|v| v.is_finite()));
        let summary = std::fs::read_to_string(root.join(SUMMARY_LEARN_LOG_NAME)).unwrap();
        let rows: Vec<_> = summary.lines().skip(1).map(split_log_csv_row).collect();
        assert_eq!(rows.len(), 2);
        for row in rows { for index in 3..=6 { assert!(row[index].parse::<f64>().unwrap().is_finite()); } }
        if root.exists() {
            assert!(root.is_absolute() && root.starts_with(std::env::temp_dir()));
            std::fs::remove_dir_all(root).unwrap();
        }
    }
    #[test]
    #[ignore = "requires SFNNv20 teacher, validation teacher and progress environment variables; writes ~1.3 GiB"]
    fn actual_scheduled_validation_between_saves_rolls_back_on_resume() {
        let teacher = std::env::var("BULLETOU_SFNN2_TEACHER").unwrap();
        let test_teacher = std::env::var("BULLETOU_SFNN2_TEST_TEACHER").unwrap();
        let progress = PathBuf::from(std::env::var("BULLETOU_SFNN2_PROGRESS").unwrap());
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("bulletou-sfnn2-rollback-{}-{nonce}", std::process::id()));
        let mut args = Args::try_parse_from([
            "bulletou", "--teacher", &teacher, "--arch", sfnn2_file::ARCH,
            "--sfnn-progress-bin", progress.to_str().unwrap(), "--batch-size", "16",
            "--positions-per-superbatch", "16", "--superbatches", "3", "--max-epochs", "1",
            "--save-rate", "2", "--save-epoch-end", "false", "--output", root.to_str().unwrap(),
            "--teacher-shuffle-buffer-sbs", "0", "--buffer-mb", "1", "--threads", "2",
            "--loader-threads", "2", "--batch-queue-size", "3",
            "--resume", "false", "--optimizer", "radam", "--lr", "0.001", "--lr-min", "0.0001",
            "--loss-bce-with-logits", "--wrm-nnue2score", "600", "--wrm-in-offset", "0", "--wrm-in-scaling", "340",
            "--wrm-target-offset", "80", "--wrm-target-scaling", "380", "--wrm-target-epsilon", "0.02",
            "--bce-error-weight-k", "0.5",
            "--ft-bucket-lr-mult", "0.25", "--threat-lr-mult", "0.5",
            "--sfnn-l2-bias-lr-mult", "0.6", "--sfnn-l3-lr-mult", "0.9",
            "--test-teacher", &test_teacher, "--test-positions", "17", "--test-sample", "sequential",
            "--score-drop-abs", "0", "--validation-rate", "1", "--quantized-validation-rate", "1",
        ]).unwrap();
        let identity = ReferenceArgs {
            arch: sfnn2_file::ARCH.into(), teacher, progress_bin: progress,
            steps: 3, batch_size: 16, lr: 0.001, device: 0, seed: 1,
            checkpoint_out: None, nn_bin_out: None, resume_from: None,
            test_teacher: Some(test_teacher), test_positions: 17, validation_every: 0,
            checkpoint_every: 0, checkpoint_dir: None, trace_updates: false, score_drop_abs: 0, validation_score_drop_abs: 0,
        };
        let first = run_scheduled_batches(&args, &identity).unwrap();
        assert_eq!(first.len(), 3);
        assert!(is_complete_checkpoint_dir(&root.join("0001-0002sb")));
        let before = std::fs::read_to_string(root.join(SUMMARY_LEARN_LOG_NAME)).unwrap();
        let before_rows: Vec<_> = before.lines().skip(1).map(split_log_csv_row).collect();
        assert_eq!(before_rows.len(), 3);
        assert_eq!(before_rows[0][19], "-");
        assert_eq!(before_rows[1][19], "0001-0002sb");
        assert_eq!(before_rows[2][19], "-");
        args.resume = Some(true);
        let resumed = run_scheduled_batches(&args, &identity).unwrap();
        assert_eq!(resumed.len(), 1);
        assert!((resumed[0] - first[2]).abs() < 1e-7);
        let after = std::fs::read_to_string(root.join(SUMMARY_LEARN_LOG_NAME)).unwrap();
        let after_rows: Vec<_> = after.lines().skip(1).map(split_log_csv_row).collect();
        assert_eq!(after_rows.len(), 3);
        assert_eq!(&after_rows[2][1..7], &before_rows[2][1..7]);
        assert!(std::fs::read_dir(&root).unwrap().any(|entry| entry.unwrap().file_name().to_string_lossy().contains("before-rollback")));
        assert!(root.is_absolute() && root.starts_with(std::env::temp_dir()));
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn numbered_checkpoint_log_keeps_float_and_quantized_metrics_distinct() {
        let args = Args::try_parse_from([
            "bulletou", "--teacher", "missing.bin", "--arch", sfnn2_file::ARCH,
            "--batch-size", "16",
        ]).unwrap();
        let log = CudaCppCheckpointLog {
            epoch: 2, superbatch: 3, curr_batch: 4, prior_positions: 32, train_steps: 4,
            test_metrics: Some(TestMetrics { accuracy: 0.62, loss: 0.68 }),
            lr_start: 0.0004379375, lr_end: 0.000000875,
            dataloader_pos: bulletou_lib::value::TeacherDataloaderPos { byte_offset: 0, plies: 0 },
        };
        let row = sfnn2_learn_log_row(&args, log, Some(TestMetrics { accuracy: 0.61, loss: 0.67 }));
        let fields = split_log_csv_row(row.trim_end());
        assert_eq!(fields.len(), 13);
        assert_eq!(&fields[1..8], &["2", "3", "4", "0.620000", "0.680000", "0.610000", "0.670000"]);
        assert_eq!(fields[8].parse::<f32>().unwrap(), 0.0004379375);
        assert_eq!(fields[9].parse::<f32>().unwrap(), 0.000000875);
        assert_eq!(fields[11], "96");
    }
    #[test]
    fn numbered_checkpoint_rejects_wrong_position_before_creating_output() {
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("bulletou-sfnn2-invalid-{}-{nonce}", std::process::id()));
        let args = Args::try_parse_from([
            "bulletou", "--teacher", "missing.bin", "--arch", sfnn2_file::ARCH,
            "--output", root.to_str().unwrap(),
        ]).unwrap();
        let reference = ReferenceArgs {
            arch: sfnn2_file::ARCH.into(), teacher: "missing.bin".into(), progress_bin: "missing-progress.bin".into(),
            steps: 1, batch_size: 1, lr: 0.001, device: 0, seed: 1,
            checkpoint_out: None, nn_bin_out: None, resume_from: None,
            test_teacher: None, test_positions: 1024, validation_every: 0,
            checkpoint_every: 0, checkpoint_dir: None, trace_updates: false, score_drop_abs: 0, validation_score_drop_abs: 0,
        };
        let state = sfnn2_checkpoint::Checkpoint {
            shape: sfnn2_checkpoint::Shape { batch: 1, active: 1, rows: 1, width: 2, stacks: 1 },
            epoch: 1, superbatch: 2, optimizer_step: 1, teacher_cursor: vec![],
            snapshot: sfnn2_runner::Snapshot { weights: vec![], optimizer: vec![], ft_factorizer: None },
        };
        let log = CudaCppCheckpointLog {
            epoch: 1, superbatch: 3, curr_batch: 1, prior_positions: 0, train_steps: 1,
            test_metrics: None, lr_start: 0.001, lr_end: 0.001,
            dataloader_pos: bulletou_lib::value::TeacherDataloaderPos { byte_offset: 0, plies: 0 },
        };
        let error = write_numbered_checkpoint(&args, &reference, &state, log, None, |_| panic!("must not export"))
            .unwrap_err();
        assert!(error.contains("position"));
        assert!(!root.exists());
    }
    #[test]
    #[ignore = "requires BULLETOU_SFNN2_CHECKPOINT, BULLETOU_SFNN2_TEACHER, BULLETOU_SFNN2_PROGRESS; writes ~1.3 GiB"]
    fn actual_numbered_checkpoint_exports_and_resumes() {
        let source = PathBuf::from(std::env::var("BULLETOU_SFNN2_CHECKPOINT").unwrap());
        let teacher = std::env::var("BULLETOU_SFNN2_TEACHER").unwrap();
        let progress = PathBuf::from(std::env::var("BULLETOU_SFNN2_PROGRESS").unwrap());
        let state = sfnn2_checkpoint::Checkpoint::load(&source).unwrap();
        let saved: SavedCursor = serde_json::from_slice(&state.teacher_cursor).unwrap();
        let cursor = sfnn2_cursor::decode(&saved.cursor).unwrap();
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("bulletou-sfnn2-numbered-{}-{nonce}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        let root_text = root.to_str().unwrap();
        let progress_text = progress.to_str().unwrap();
        let batch_text = state.shape.batch.to_string();
        let sb_positions = (state.optimizer_step * state.shape.batch as u64).to_string();
        let args = Args::try_parse_from([
            "bulletou", "--teacher", &teacher, "--arch", sfnn2_file::ARCH,
            "--sfnn-progress-bin", progress_text, "--batch-size", &batch_text,
            "--positions-per-superbatch", &sb_positions,
            "--output", root_text, "--superbatches", "5", "--max-epochs", "1",
        ]).unwrap();
        let reference_args = ReferenceArgs {
            arch: sfnn2_file::ARCH.into(), teacher: teacher.clone(), progress_bin: progress,
            steps: 1, batch_size: state.shape.batch, lr: 0.001, device: 0, seed: 1,
            checkpoint_out: None, nn_bin_out: None, resume_from: None,
            test_teacher: None, test_positions: 1024, validation_every: 0,
            checkpoint_every: 0, checkpoint_dir: None, trace_updates: false, score_drop_abs: 0, validation_score_drop_abs: 0,
        };
        let log = CudaCppCheckpointLog {
            epoch: state.epoch as usize, superbatch: state.superbatch as usize,
            curr_batch: state.optimizer_step as usize, prior_positions: 0,
            train_steps: state.optimizer_step as usize, test_metrics: None,
            lr_start: 0.001, lr_end: 0.001, dataloader_pos: cursor,
        };
        let wrong_log = CudaCppCheckpointLog { superbatch: log.superbatch + 1, ..log };
        let quantized = Some(TestMetrics { accuracy: 0.576172, loss: 0.71572676 });
        assert!(write_numbered_checkpoint(&args, &reference_args, &state, wrong_log, quantized, |_| Ok(())).is_err());
        let dir = write_numbered_checkpoint(&args, &reference_args, &state, log, quantized, |path| {
            let mut weights = state.snapshot.weights.clone();
            clip_export_ft(&mut weights[0], sfnn2_file::FT_ROWS, 1629, sfnn2_file::FT_WIDTH, sfnn2_file::FT_ROWS)?;
            export_nn_bin(path, &weights, ReferenceArch::Halfka)
        }).unwrap();
        assert!(is_complete_checkpoint_dir(&dir));
        assert_eq!(std::fs::metadata(dir.join("nn.bin")).unwrap().len(), sfnn2_file::FILE_BYTES as u64);
        assert!(std::fs::read_to_string(root.join(SUMMARY_LEARN_LOG_NAME)).unwrap().contains("0.576172,0.715727"));
        assert!(std::fs::read_to_string(dir.join("learn.log")).unwrap().contains("0.576172,0.715727"));
        assert!(write_numbered_checkpoint(&args, &reference_args, &state, log, quantized, |_| Ok(())).is_err());
        let failing_root = root.join("failure-case");
        let mut failing_args = args.clone();
        failing_args.output = Some(failing_root.clone());
        let error = write_numbered_checkpoint(&failing_args, &reference_args, &state, log, None,
            |_| Err("simulated export I/O failure".into())).unwrap_err();
        let failed_export_dir = failing_root.join(format!("{:04}-{:04}sb", log.epoch, log.superbatch));
        assert!(error.contains("checkpoint state saved"));
        assert!(is_complete_checkpoint_dir(&failed_export_dir));
        assert!(!failed_export_dir.join("nn.bin").exists());
        assert!(std::fs::read_to_string(failing_root.join(SUMMARY_LEARN_LOG_NAME)).unwrap().contains("0001-0001sb"));
        let sidecar_path = dir.join("progress.bin");
        let progress_bytes = std::fs::read(&sidecar_path).unwrap();
        let mut damaged = progress_bytes.clone();
        damaged[0] ^= 1;
        std::fs::write(&sidecar_path, damaged).unwrap();
        assert!(load_numbered_checkpoint(&dir, &reference_args).unwrap_err().contains("progress.bin"));
        std::fs::write(&sidecar_path, progress_bytes).unwrap();
        drop(state);
        let failed_export_state = load_numbered_checkpoint(&failed_export_dir, &reference_args).unwrap();
        assert_eq!(failed_export_state.superbatch, log.superbatch as u64);
        drop(failed_export_state);
        let nn_path = dir.join("nn.bin");
        let saved_nn = dir.join("nn.bin.saved-for-test");
        std::fs::rename(&nn_path, &saved_nn).unwrap();
        std::fs::write(&nn_path, b"truncated").unwrap();
        assert!(load_numbered_checkpoint(&dir, &reference_args).unwrap_err().contains("invalid size"));
        std::fs::remove_file(&nn_path).unwrap();
        // An export error may leave a valid state without nn.bin; it must remain resumable.
        let restored = load_numbered_checkpoint(&dir, &reference_args).unwrap();
        assert_eq!((restored.epoch, restored.superbatch, restored.optimizer_step),
            (log.epoch as u64, log.superbatch as u64, log.train_steps as u64));
        drop(restored);
        std::fs::rename(&saved_nn, &nn_path).unwrap();
        let cursor_path = dir.join("dataloader_pos.txt");
        let cursor_text = std::fs::read_to_string(&cursor_path).unwrap();
        std::fs::write(&cursor_path, format!("{},{}\n", cursor.byte_offset + 1, cursor.plies)).unwrap();
        assert!(load_numbered_checkpoint(&dir, &reference_args).unwrap_err().contains("position"));
        std::fs::write(&cursor_path, cursor_text).unwrap();
        let mut original = reference_args.clone();
        original.resume_from = Some(source);
        let expected = run(&original).unwrap();
        let mut copied = reference_args;
        copied.resume_from = Some(dir.join("state.bin"));
        let resumed = run(&copied).unwrap();
        assert!((expected.first_loss - resumed.first_loss).abs() < 1e-7);
        assert!(root.is_absolute() && root.starts_with(std::env::temp_dir()));
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn scheduled_runner_rejects_incompatible_checkpoint_before_allocating() {
        let ctx = Context::new(0).unwrap();
        let state = sfnn2_checkpoint::Checkpoint {
            shape: sfnn2_checkpoint::Shape { batch: 16, active: 40, rows: 1, width: 2, stacks: 1 },
            epoch: 0, superbatch: 1, optimizer_step: 1, teacher_cursor: vec![],
            snapshot: sfnn2_runner::Snapshot { weights: vec![], optimizer: vec![], ft_factorizer: None },
        };
        let error = match make_sfnn2_runner(&ctx, ReferenceArch::Halfka, 16, 40, 1, Some(&state), false) {
            Ok(_) => panic!("incompatible checkpoint accepted"),
            Err(error) => error,
        };
        assert!(error.contains("checkpoint architecture"));
    }
    #[test]
    #[ignore = "requires BULLETOU_SFNN2_TEACHER and BULLETOU_SFNN2_PROGRESS; runs 64 65536-position batches"]
    fn actual_full_size_reference_batch() {
        let args = ReferenceArgs {
            arch: sfnn2_file::ARCH.into(),
            teacher: std::env::var("BULLETOU_SFNN2_TEACHER").unwrap(),
            progress_bin: std::env::var("BULLETOU_SFNN2_PROGRESS").unwrap().into(),
            steps: 64,
            batch_size: 65_536,
            lr: 0.001,
            device: 0,
            seed: 1,
            checkpoint_out: None,
            nn_bin_out: None,
            resume_from: None,
            test_teacher: None,
            test_positions: 1024,
            validation_every: 0,
            checkpoint_every: 0,
            checkpoint_dir: None,
            trace_updates: true, score_drop_abs: 0, validation_score_drop_abs: 0,
        };
        let report = run(&args).unwrap();
        assert_eq!(report.steps, 64);
        assert!(report.first_loss.is_finite());
        for group in ["FT-piece", "FT-shared", "L1-bucket", "L1-shared", "L2-bucket", "output-bucket"] {
            let update = report.trace.iter().find(|t| t.name == group).unwrap();
            assert!(update.changed > 0, "{update:?}");
        }
    }
    #[test]
    fn export_clip_preserves_live_weights_and_only_factors_piece_rows() {
        let live = vec![0.7, -0.7, 0.45, -0.45, 0.8, -0.8, 0.1, -0.1];
        let mut export = live.clone();
        clip_export_ft(&mut export, 3, 1, 2, 2).unwrap();
        let limit = 127.0 / 256.0;
        for row in 0..3 {
            for col in 0..2 {
                let shared = if row < 2 { live[6 + col] } else { 0.0 };
                assert!(((export[row * 2 + col] + shared) - (live[row * 2 + col] + shared).clamp(-limit, limit)).abs() < 1e-6);
            }
        }
        assert_eq!(&export[6..], &live[6..]);
        assert_eq!(live, vec![0.7, -0.7, 0.45, -0.45, 0.8, -0.8, 0.1, -0.1]);
        assert!(clip_export_ft(&mut export, 3, 1, 2, 4).is_err());
        export[0] = f32::NAN;
        assert!(clip_export_ft(&mut export, 3, 1, 2, 2).is_err());
    }
    #[test]
    fn export_clip_matches_gpu_for_halfka_and_cyf() {
        let ctx = Context::new(0).unwrap();
        for (physical, factored) in [(4, 4), (sfnn2_file::CYF_FT_ROWS, sfnn2_file::FT_ROWS)] {
            let width = 2;
            let virtual_rows = 3;
            let mut host = (0..(physical + virtual_rows) * width)
                .map(|i| ((i % 401) as f32 - 200.0) / 200.0)
                .collect::<Vec<_>>();
            let gpu = bulletou_cuda_cpp::F32Buffer::from_host(&ctx, &host).unwrap();
            sfnn2_ft::clip_effective(&ctx, &gpu, physical, virtual_rows, width, 1.0).unwrap();
            clip_export_ft(&mut host, physical, virtual_rows, width, factored).unwrap();
            assert_eq!(host, gpu.download(&ctx).unwrap());
        }
    }
    #[test]
    #[ignore = "requires BULLETOU_SFNN2_NN, BULLETOU_SFNN2_PROGRESS and BULLETOU_SFNN2_TEST_TEACHER"]
    fn engine_parity_teacher_positions() {
        use bulletou_lib::sfnn2_reference::{integer_forward, integer_ft};
        let cyf = std::env::var_os("BULLETOU_SFNN2_CYF").is_some();
        let arch = std::env::var("BULLETOU_SFNN2_ARCH").ok().map(|s| ReferenceArch::parse(&s).unwrap())
            .unwrap_or(if cyf { ReferenceArch::Cyf } else { ReferenceArch::Halfka });
        let reader = std::io::BufReader::new(std::fs::File::open(std::env::var("BULLETOU_SFNN2_NN").unwrap()).unwrap());
        let mut net = sfnn2_file::Network::read_layout(reader,&arch.name(),arch.rows(),arch.stacks(),arch.width()).unwrap();
        if let Some(path) = std::env::var_os("BULLETOU_SFNN2_SYNTHETIC_OUT") {
            assert!(arch.is_cyf(), "synthetic parity fixture currently requires CYF");
            let mut state = 0x517cc1b727220a95u64;
            let mut next = || { state ^= state << 13; state ^= state >> 7; state ^= state << 17; state };
            for value in &mut net.ft_weights { *value = (next() % 17) as i8 - 8; }
            net.ft_bias.fill(128);
            for bucket in &mut net.buckets {
                for v in &mut bucket.w1 { *v = (next() % 63) as i8 - 31; }
                for v in &mut bucket.w2 { *v = (next() % 63) as i8 - 31; }
                for v in &mut bucket.w3 { *v = (next() % 63) as i8 - 31; }
                for v in &mut bucket.b1 { *v = (next() % 4097) as i32 - 2048; }
                for v in &mut bucket.b2 { *v = (next() % 2049) as i32 - 1024; }
                bucket.b3 = (next() % 2049) as i32 - 1024;
            }
            let file = std::fs::OpenOptions::new().write(true).create_new(true).open(path).unwrap();
            net.write_layout(std::io::BufWriter::new(file),&arch.name(),arch.rows(),arch.stacks(),arch.width()).unwrap();
        }
        let progress = read_sfnn_progress_params_from_progress_bin(
            Path::new(&std::env::var("BULLETOU_SFNN2_PROGRESS").unwrap()),
        ).unwrap();
        let candidates = read_teacher_positions_prefix(&std::env::var("BULLETOU_SFNN2_TEST_TEACHER").unwrap(), 4096).unwrap();
        let positions = candidates.into_iter().step_by(31).take(128).collect::<Vec<_>>();
        let b = build_sfnn_validation_fast_batch(arch.feature(), arch.layerstack().unwrap(), &positions, Some(&progress)).unwrap();
        for (i, pos) in positions.iter().enumerate() {
            let start = i * b.layout.max_active;
            let end = start + b.layout.max_active;
            let active = |v: &[i32]| v[start..end].iter().copied().filter(|x| *x >= 0).map(|x| x as usize).collect::<Vec<_>>();
            let stm = integer_ft(arch.width(), &net.ft_weights, &net.ft_bias, &active(&b.stm)).unwrap();
            let nstm = integer_ft(arch.width(), &net.ft_weights, &net.ft_bias, &active(&b.nstm)).unwrap();
            let bucket = &net.buckets[b.buckets[i] as usize];
            let raw = integer_forward(&[stm, nstm].concat(), 16, 32, &bucket.w1, &bucket.b1,
                &bucket.w2, &bucket.b2, &bucket.w3, bucket.b3).unwrap();
            let score = (i64::from(raw) * 600 / 16384).clamp(-31753, 31753);
            let packed = pos.sfen().as_bytes().iter().map(|byte| format!("{byte:02x}")).collect::<String>();
            println!("SFNN2_PARITY {i} {packed} {score} bucket={} raw={raw}", b.buckets[i]);
        }
    }
    #[test]
    fn k8_pair_export_writes_all_512_buckets() {
        let arch = ReferenceArch::HalfkaK8;
        let width = arch.width(); let stacks = arch.stacks(); let rows = arch.rows();
        let mut groups = vec![
            vec![0.0; (rows + 1629) * width], vec![0.0; width],
            vec![0.0; stacks * 16 * width], vec![0.0; stacks * 16],
            vec![0.0; stacks * 1024], vec![0.0; stacks * 32],
            vec![0.0; stacks * 96], vec![0.0; stacks],
            vec![0.0; 16 * width], vec![0.0; 16],
            vec![0.0; 536 * 16 * width], vec![0.0; 536 * 16],
        ];
        for axis in [0, 8, 16, 528, 7, 15, 527, 535] {
            groups[11][axis * 16] = 1.0 / 16384.0;
        }
        let root = std::env::temp_dir().join(format!("bulletou-k8-export-{}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        let path = root.join("nn.bin");
        export_nn_bin(&path, &groups, arch).unwrap();
        let network = sfnn2_file::Network::read_layout(std::fs::File::open(&path).unwrap(),
            &arch.name(), rows, stacks, width).unwrap();
        assert_eq!(network.buckets.len(), 512);
        assert_eq!(network.buckets[0].b1[0], 4);
        assert_eq!(network.buckets[511].b1[0], 4);
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir(root).unwrap();
    }

    #[test]
    fn hand4_k8_pair_export_writes_all_2048_buckets() {
        let arch = ReferenceArch::HalfkaK8Hand4;
        let width=arch.width(); let stacks=arch.stacks(); let rows=arch.rows();
        let mut groups=vec![vec![0.0;(rows+1629)*width],vec![0.0;width],
            vec![0.0;stacks*16*width],vec![0.0;stacks*16],vec![0.0;stacks*1024],vec![0.0;stacks*32],
            vec![0.0;stacks*96],vec![0.0;stacks],vec![0.0;16*width],vec![0.0;16],
            vec![0.0;828*16*width],vec![0.0;828*16]];
        for axis in [0,8,16,18,20,276,788,820,7,15,17,19,275,787,819,827] {
            groups[11][axis*16]=1.0/16384.0;
        }
        let root=std::env::temp_dir().join(format!("bulletou-hand4-k8-export-{}",std::process::id()));
        std::fs::create_dir(&root).unwrap();
        let path=root.join("nn.bin");
        export_nn_bin(&path,&groups,arch).unwrap();
        let net=sfnn2_file::Network::read_layout(std::fs::File::open(&path).unwrap(),
            &arch.name(),rows,stacks,width).unwrap();
        assert_eq!(net.buckets.len(),2048);
        assert_eq!(net.buckets[0].b1[0],8);
        assert_eq!(net.buckets[2047].b1[0],8);
        std::fs::remove_file(path).unwrap(); std::fs::remove_dir(root).unwrap();
    }

    #[test]
    fn hand_king_full_threat_layouts_and_export() {
        for (king,n) in FullThreatArch::KING_STACKS.into_iter().zip([3usize,4,5,8,9,9,13,21,21,29]) {
            for (hand,h) in [("hand4",2),("hand16",4),("hand64",8),("hand64z",8),("hand256",16),("hand1024",32)] {
                for width in [1024,1536,2048,2304] {
                    let name = format!("SFNNv20_halfkahm2_ThreatFullSD_{width}_16_64_{king}_{hand}");
                    let stacks = n*n*h*h;
                    if stacks > 4096 { assert!(ReferenceArch::parse(&name).is_err()); continue; }
                    assert_eq!(name.parse::<TrainArch>().unwrap().cli_name(),name);
                    let arch = ReferenceArch::parse(&name).unwrap();
                    assert_eq!((arch.width(),arch.h2(),arch.stacks()),(width,64,stacks));
                    assert_eq!(arch.hand_king(),Some((n,h)));
                    let axis: Vec<f32> = (0..arch.pair_axes().unwrap()).map(|i| i as f32).collect();
                    let values = fold_sfnn2_pair_l1(arch,&vec![1.;stacks],&[2.],&axis,1).unwrap();
                    for (b, v) in values.into_iter().enumerate() {
                        let (k,a)=(b%(n*n),b/(n*n));
                        assert_eq!(v,(3+k/n+k%n+a/h+a%h+k+7*n+3*h) as f32);
                    }
                }
            }
        }
    }

    #[test]
    fn full_threat_king_pairs_roundtrip_and_fold_both_axes() {
        for (king, n) in FullThreatArch::KING_STACKS.into_iter().zip([3usize,4,5,8,9,9,13,21,21,29]) {
            for profile in ["ThreatFull", "ThreatFullSD"] {
                for width in [1024,1536,2048,2304] {
                    let name = format!("SFNNv20_halfkahm2_{profile}_{width}_16_64_{king}");
                    let parsed = name.parse::<TrainArch>().unwrap();
                    assert_eq!(parsed.cli_name(), name);
                    let arch = ReferenceArch::parse(&name).unwrap();
                    assert_eq!((arch.width(), arch.h2(), arch.stacks()), (width,64,n*n));
                    assert_eq!(arch.name(), name.to_ascii_uppercase());
                    let axis: Vec<_> = (0..2*n).map(|a| if a < n { (100*a) as f32 } else { (a-n) as f32 }).collect();
                    let values = fold_sfnn2_pair_l1(arch, &vec![2.; n*n], &[1.], &axis, 1).unwrap();
                    for (b, &v) in values.iter().enumerate() {
                        assert_eq!(v, (3 + 100*(b/n) + b%n) as f32);
                    }
                }
            }
        }
        assert!(ReferenceArch::parse("SFNNv20_halfkahm2_ThreatFullSD_1536_16_64_k29k21").is_err());
    }

    #[test]
    fn k8_sfnnv20_architectures_use_512_stacks() {
        for width in [1024, 1536, 2048, 2304] {
            let name = format!("SFNNv20_halfkahm2_{width}_16_32_k8k8_progress8");
            assert!(matches!(name.parse::<TrainArch>().unwrap(), TrainArch::Sfnn2(_)));
            let arch = ReferenceArch::parse(&name).unwrap();
            assert_eq!(arch.width(), width);
            assert_eq!(arch.stacks(), 512);
            let layer = arch.layerstack().unwrap();
            assert_eq!(layer.num_stacks(), 512);
            assert_eq!(layer.factorizer_king_axis_dim(), 8);
        }
    }

    #[test]
    fn hand4_k8_sfnnv20_architecture_uses_2048_stacks() {
        let name="SFNNv20_halfkahm2_1024_16_32_k8k8_progress8_hand4";
        assert!(matches!(name.parse::<TrainArch>().unwrap(),TrainArch::Sfnn2(_)));
        let arch=ReferenceArch::parse(name).unwrap();
        assert_eq!((arch.width(),arch.stacks()),(1024,2048));
        let layer=arch.layerstack().unwrap();
        assert_eq!((layer.num_stacks(),layer.factorizer_king_axis_dim(),layer.factorizer_hand_axis_dim()),(2048,8,2));
    }

    #[test]
    fn k5_sfnn2_architectures_use_200_stacks() {
        for width in [1024, 1536, 2048, 2304] {
            let name = format!("SFNNv20_halfkahm2_{width}_16_32_k5k5_progress8");
            assert!(matches!(name.parse::<TrainArch>().unwrap(), TrainArch::Sfnn2(_)));
            let arch = ReferenceArch::parse(&name).unwrap();
            assert_eq!(arch.width(), width);
            assert_eq!(arch.stacks(), 200);
            assert_eq!(arch.layerstack().unwrap().factorizer_king_axis_dim(), 5);
        }
    }

    #[test]
    fn cyf_arch_has_explicit_cyf_ek_and_correct_shape() {
        let arch = ReferenceArch::parse("SFNNv20_halfkahm2_CYF_ThreatFull_NEE_CYF_EK_1024_16_32_Progress8").unwrap();
        assert_eq!(arch, ReferenceArch::Cyf);
        assert_eq!(arch.rows(), 291_321);
        assert_eq!(arch.stacks(), 8);
        assert_eq!(arch.layerstack().unwrap().num_stacks(), 8);
        assert!(ReferenceArch::parse(OLD_CYF_ARCH).unwrap_err().contains("CYF_EK"));
        assert_eq!(ReferenceArch::parse(sfnn2_file::ARCH).unwrap().layerstack().unwrap().num_stacks(), 72);
        for arch in [ReferenceArch::Halfka, ReferenceArch::Halfka1536, ReferenceArch::Halfka2048, ReferenceArch::Halfka2304,
            ReferenceArch::Cyf, ReferenceArch::Cyf1536, ReferenceArch::Cyf2048, ReferenceArch::Cyf2304] {
            assert_eq!(ReferenceArch::parse(&arch.name()).unwrap(), arch);
            assert_eq!(arch.rows(), if arch.is_cyf() { 291_321 } else { 73_305 });
            assert_eq!(arch.layerstack().unwrap().num_stacks(), arch.stacks());
        }
    }
    #[test]
    fn validation_counts_draws_and_uses_engine_truncation() {
        let v = reference_metrics(&[1.0, -1.0, 0.0], &[-0.001, -1.0, 0.0], &[400, -400, 0], &[1, -1, 0], ReferenceLoss::Legacy, false).unwrap();
        assert_eq!(v.positions, 3);
        assert_eq!(v.decisive, 2);
        assert_eq!(v.accuracy, Some(1.0));
        assert_eq!(v.quantized_accuracy, Some(1.0)); // -0.001 * 600 truncates to zero
        assert!(v.loss.is_finite() && v.quantized_loss.is_finite());
        let only_draws = reference_metrics(&[0.0], &[0.0], &[0], &[0], ReferenceLoss::Legacy, false).unwrap();
        assert_eq!(only_draws.accuracy, None);
        assert!((only_draws.loss - f64::from(std::f32::consts::LN_2)).abs() < 1e-7);
        assert!(reference_metrics(&[f32::NAN], &[0.0], &[0], &[0], ReferenceLoss::Legacy, false).is_err());
    }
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
            test_teacher: None,
            test_positions: 1024,
            validation_every: 0,
            checkpoint_every: 0,
            checkpoint_dir: None,
            trace_updates: false, score_drop_abs: 0, validation_score_drop_abs: 0,
        };
        let before = input_identity(&args).unwrap();
        let mut many = before.clone();
        many.teacher = vec![before.teacher[0].clone(); 1024];
        assert!(serde_json::to_vec(&many).unwrap().len() > 65_536);
        check_checkpoint_cursor_size(&many).unwrap();
        many.teacher[0].path = "x".repeat(sfnn2_checkpoint::MAX_CURSOR);
        assert!(check_checkpoint_cursor_size(&many).unwrap_err().contains("1024 files"));
        let legacy = serde_json::to_string(&before).unwrap();
        assert!(!legacy.contains("parallel_group_sizes"));
        assert_eq!(serde_json::from_str::<ReferenceIdentity>(&legacy).unwrap(), before);
        args.score_drop_abs = 32000;
        assert_ne!(before, input_identity(&args).unwrap());
        args.score_drop_abs = 0;
        args.batch_size = 32;
        assert_ne!(before, input_identity(&args).unwrap());
        args.batch_size = 16;
        std::fs::write(&progress, b"progresS").unwrap();
        assert_ne!(before, input_identity(&args).unwrap());
        std::fs::write(&progress, b"progress").unwrap();
        std::fs::write(&teacher, b"changed teacher size").unwrap();
        assert_ne!(before, input_identity(&args).unwrap());
        let other = teacher.with_extension("psv");
        std::fs::write(&teacher, [0u8; 40]).unwrap();
        std::fs::write(&other, [0u8; 80]).unwrap();
        args.teacher = format!("{},{}", teacher.display(), other.display());
        let serial = input_identity(&args).unwrap();
        args.teacher = serde_json::json!([teacher, other]).to_string();
        let parallel = input_identity(&args).unwrap();
        assert_eq!(parallel.teacher, serial.teacher);
        assert_ne!(parallel, serial);
        assert_eq!(parallel.parallel_group_sizes, [1, 1]);
        std::fs::remove_file(other).unwrap();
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
            test_teacher: None,
            test_positions: 1024,
            validation_every: 0,
            checkpoint_every: 0,
            checkpoint_dir: None,
            trace_updates: false, score_drop_abs: 0, validation_score_drop_abs: 0,
        };
        assert!(run(&args).unwrap_err().contains("already exists"));
        assert_eq!(std::fs::read(&path).unwrap(), b"keep");
        std::fs::remove_file(&path).unwrap();
        let mut partial = path.as_os_str().to_os_string();
        partial.push(".partial");
        std::fs::write(&partial, b"keep partial").unwrap();
        assert!(run(&args).unwrap_err().contains("already exists"));
        assert_eq!(std::fs::read(&partial).unwrap(), b"keep partial");
        std::fs::remove_file(partial).unwrap();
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
        assert!(run(&args).unwrap_err().contains("unsupported SFNNv20"));
    }
    #[test]
    fn rejects_incomplete_periodic_settings_before_opening_teacher() {
        let mut args = ReferenceArgs::parse_from([
            "reference",
            "--arch",
            sfnn2_file::ARCH,
            "--teacher",
            "missing",
            "--progress-bin",
            "missing",
            "--steps",
            "1",
            "--validation-every",
            "1",
        ]);
        assert!(run(&args).unwrap_err().contains("requires test-teacher"));
        args.validation_every = 0;
        args.checkpoint_every = 1;
        assert!(run(&args).unwrap_err().contains("specified together"));
    }
    #[test]
    fn rejects_existing_periodic_checkpoint_before_training() {
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("bulletou-sfnn2-collision-{}-{nonce}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let teacher = dir.join("teacher.bin");
        let progress = dir.join("progress.dat");
        let checkpoint = dir.join("step000000000002.state");
        std::fs::write(&teacher, b"teacher").unwrap();
        std::fs::write(&progress, b"progress").unwrap();
        std::fs::write(&checkpoint, b"keep").unwrap();
        let mut args = ReferenceArgs {
            arch: sfnn2_file::ARCH.into(),
            teacher: teacher.to_string_lossy().into_owned(),
            progress_bin: progress.clone(),
            steps: 2,
            batch_size: 16,
            lr: 0.001,
            device: 0,
            seed: 1,
            checkpoint_out: None,
            nn_bin_out: None,
            resume_from: None,
            test_teacher: None,
            test_positions: 17,
            validation_every: 0,
            checkpoint_every: 2,
            checkpoint_dir: Some(dir.clone()),
            trace_updates: false, score_drop_abs: 0, validation_score_drop_abs: 0,
        };
        assert!(run(&args).unwrap_err().contains("periodic checkpoint already exists"));
        assert_eq!(std::fs::read(&checkpoint).unwrap(), b"keep");
        std::fs::remove_file(&checkpoint).unwrap();
        args.steps = 3;
        args.checkpoint_out = Some(checkpoint);
        assert!(run(&args).unwrap_err().contains("conflicts with final output"));
        std::fs::remove_file(progress).unwrap();
        std::fs::remove_file(teacher).unwrap();
        std::fs::remove_dir(dir).unwrap();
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
            test_teacher: None,
            test_positions: 1024,
            validation_every: 0,
            checkpoint_every: 0,
            checkpoint_dir: None,
            trace_updates: false, score_drop_abs: 0, validation_score_drop_abs: 0,
        };
        let report = run(&args).unwrap();
        assert_eq!(report.steps, 2);
        assert!(report.first_loss.is_finite() && report.last_loss.is_finite());
    }

    #[test]
    #[ignore = "requires BULLETOU_SFNN2_TEACHER and BULLETOU_SFNN2_PROGRESS"]
    fn actual_cyf_runner_uses_the_same_initialization_path() {
        let args = ReferenceArgs {
            arch: CYF_ARCH.into(),
            teacher: std::env::var("BULLETOU_SFNN2_TEACHER").unwrap(),
            progress_bin: std::env::var("BULLETOU_SFNN2_PROGRESS").unwrap().into(),
            steps: 2, batch_size: 16, lr: 0.001, device: 0, seed: 1,
            checkpoint_out: None, nn_bin_out: None, resume_from: None,
            test_teacher: None, test_positions: 1024, validation_every: 0,
            checkpoint_every: 0, checkpoint_dir: None, trace_updates: true, score_drop_abs: 0, validation_score_drop_abs: 0,
        };
        let report = run(&args).unwrap();
        assert_eq!(report.steps, 2);
        assert!(report.last_loss.is_finite());
        for name in ["FT-piece", "FT-threat", "FT-CYF_EK"] {
            assert!(report.trace.iter().any(|group| group.name == name && group.changed > 0), "{name}");
        }
    }

    #[test]
    #[ignore = "requires BULLETOU_SFNN2_TEACHER, BULLETOU_SFNN2_PROGRESS, BULLETOU_SFNN2_TEST_TEACHER"]
    fn actual_heldout_validation_includes_partial_batch() {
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
            test_teacher: Some(std::env::var("BULLETOU_SFNN2_TEST_TEACHER").unwrap()),
            test_positions: 17,
            validation_every: 1,
            checkpoint_every: 0,
            checkpoint_dir: None,
            trace_updates: false, score_drop_abs: 0, validation_score_drop_abs: 0,
        };
        let report = run(&args).unwrap();
        let valid = report.validation.unwrap();
        assert_eq!(valid.positions, 17);
        assert_eq!(report.validation_steps, vec![1, 2]);
        assert!(valid.decisive > 0 && valid.loss.is_finite() && valid.quantized_loss.is_finite());
        eprintln!("SFNNv20 held-out reference validation: {valid:?}");
    }

    #[test]
    #[ignore = "requires teacher, progress and test teacher; writes ~4.8 GiB temporary checkpoint"]
    fn actual_cyf_training_export_and_resume() {
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let stem = format!("bulletou-sfnn2-cyf-{}-{nonce}", std::process::id());
        let checkpoint = std::env::temp_dir().join(format!("{stem}.state"));
        let nn_bin = std::env::temp_dir().join(format!("{stem}.nn.bin"));
        let args = ReferenceArgs {
            arch: CYF_ARCH.into(),
            teacher: std::env::var("BULLETOU_SFNN2_TEACHER").unwrap(),
            progress_bin: std::env::var("BULLETOU_SFNN2_PROGRESS").unwrap().into(),
            steps: 2,
            batch_size: 16,
            lr: 0.001,
            device: 0,
            seed: 1,
            checkpoint_out: Some(checkpoint.clone()),
            nn_bin_out: Some(nn_bin.clone()),
            resume_from: None,
            test_teacher: Some(std::env::var("BULLETOU_SFNN2_TEST_TEACHER").unwrap()),
            test_positions: 17,
            validation_every: 1,
            checkpoint_every: 0,
            checkpoint_dir: None,
            trace_updates: true, score_drop_abs: 0, validation_score_drop_abs: 0,
        };
        let report = run(&args).unwrap();
        assert_eq!(report.validation_steps, vec![1, 2]);
        for name in ["FT-piece", "FT-threat", "FT-CYF_EK"] {
            let t = report.trace.iter().find(|t| t.name == name).unwrap();
            assert!(t.total > 0 && t.changed > 0, "{t:?}");
        }
        let state = sfnn2_checkpoint::Checkpoint::load(&checkpoint).unwrap();
        assert_eq!(state.shape.rows, sfnn2_file::CYF_FT_ROWS + 1629);
        assert_eq!(state.shape.stacks, 8);
        assert_eq!(state.optimizer_step, 2);
        assert_eq!(std::fs::metadata(&nn_bin).unwrap().len(), sfnn2_file::CYF_FILE_BYTES as u64);
        let network =
            sfnn2_file::CyfNetwork::read(std::io::BufReader::new(std::fs::File::open(&nn_bin).unwrap())).unwrap();
        let w = &state.snapshot.weights;
        let piece = w[0][0] + w[0][sfnn2_file::CYF_FT_ROWS * sfnn2_file::FT_WIDTH];
        assert_eq!(network.inner.ft_weights[0], sfnn2_file::quantize(piece, 256.0, 127).unwrap() as i8);
        for row in [73_305usize, 290_025] {
            assert_eq!(
                network.inner.ft_weights[row * 1024],
                sfnn2_file::quantize(w[0][row * 1024], 256.0, 127).unwrap() as i8
            );
        }
        // Cross-check the exported integer network against the GPU reference on held-out positions.
        let ctx = Context::new(0).unwrap();
        let init = sfnn2_runner::InitialWeights {
            ft: &w[0],
            ft_bias: &w[1],
            l1: &w[2],
            l1_bias: &w[3],
            l2: &w[4],
            l2_bias: &w[5],
            output: &w[6],
            output_bias: &w[7],
        };
        let runner = sfnn2_runner::Runner::new_with_factorizer(
            &ctx,
            state.shape.batch,
            state.shape.active,
            state.shape.rows,
            state.shape.width,
            state.shape.stacks,
            init,
            state.snapshot.ft_factorizer,
        )
        .unwrap()
        .with_shared_l1(&ctx, &w[8], &w[9])
        .unwrap();
        runner.restore(&ctx, &state.snapshot).unwrap();
        runner.clip_ft(&ctx).unwrap();
        let validation = read_teacher_positions_prefix(args.test_teacher.as_ref().unwrap(), 16).unwrap();
        let progress = read_sfnn_progress_params_from_progress_bin(&args.progress_bin).unwrap();
        let b = build_sfnn_validation_fast_batch(
            ReferenceArch::Cyf.feature(),
            ReferenceArch::Cyf.layerstack().unwrap(),
            &validation,
            Some(&progress),
        )
        .unwrap();
        let gpu = runner
            .forward(
                &ctx,
                sfnn2_runner::Batch {
                    stm: &b.stm,
                    nstm: &b.nstm,
                    buckets: &b.buckets,
                    targets: &b.targets,
                    entry_weights: &b.weights,
                },
                true,
            )
            .unwrap();
        for (i, &value) in gpu.iter().enumerate() {
            let start = i * b.layout.max_active;
            let end = start + b.layout.max_active;
            let active =
                |v: &[i32]| v[start..end].iter().copied().filter(|&x| x >= 0).map(|x| x as usize).collect::<Vec<_>>();
            let a = bulletou_lib::sfnn2_reference::integer_ft(
                1024,
                &network.inner.ft_weights,
                &network.inner.ft_bias,
                &active(&b.stm),
            )
            .unwrap();
            let c = bulletou_lib::sfnn2_reference::integer_ft(
                1024,
                &network.inner.ft_weights,
                &network.inner.ft_bias,
                &active(&b.nstm),
            )
            .unwrap();
            let input = [a, c].concat();
            let bucket = &network.inner.buckets[b.buckets[i] as usize];
            let raw = bulletou_lib::sfnn2_reference::integer_forward(
                &input, 16, 32, &bucket.w1, &bucket.b1, &bucket.w2, &bucket.b2, &bucket.w3, bucket.b3,
            )
            .unwrap();
            assert_eq!(value, raw as f32 / 16384.0, "held-out sample {i}");
        }
        drop(runner);
        drop(ctx);
        drop(network);
        drop(state);
        let mut resume = args.clone();
        resume.steps = 1;
        resume.checkpoint_out = None;
        resume.nn_bin_out = None;
        resume.resume_from = Some(checkpoint.clone());
        resume.trace_updates = false;
        let resumed = run(&resume).unwrap();
        let mut continuous = resume.clone();
        continuous.steps = 3;
        continuous.resume_from = None;
        let uninterrupted = run(&continuous).unwrap();
        assert!((resumed.first_loss - uninterrupted.last_loss).abs() < 1e-7);
        std::fs::remove_file(checkpoint).unwrap();
        std::fs::remove_file(nn_bin).unwrap();
    }

    #[test]
    #[ignore = "requires teacher, progress and test teacher; writes ~1.25 GiB temporary checkpoint"]
    fn periodic_checkpoint_and_validation_resume() {
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("bulletou-sfnn2-periodic-{}-{nonce}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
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
            test_teacher: Some(std::env::var("BULLETOU_SFNN2_TEST_TEACHER").unwrap()),
            test_positions: 17,
            validation_every: 1,
            checkpoint_every: 2,
            checkpoint_dir: Some(dir.clone()),
            trace_updates: false, score_drop_abs: 0, validation_score_drop_abs: 0,
        };
        let report = run(&args).unwrap();
        assert_eq!(report.validation_steps, vec![1, 2]);
        let path = dir.join("step000000000002.state");
        assert!(path.is_file());
        let mut resume = args.clone();
        resume.resume_from = Some(path.clone());
        resume.steps = 1;
        resume.checkpoint_every = 0;
        resume.checkpoint_dir = None;
        let resumed = run(&resume).unwrap();
        assert_eq!(resumed.validation_steps, vec![3]);
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir(dir).unwrap();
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
            test_teacher: std::env::var("BULLETOU_SFNN2_TEST_TEACHER").ok(),
            test_positions: 17,
            validation_every: 0,
            checkpoint_every: 0,
            checkpoint_dir: None,
            trace_updates: false, score_drop_abs: 0, validation_score_drop_abs: 0,
        };
        let report = run(&args).unwrap();
        assert_eq!(report.steps, 1);
        if args.test_teacher.is_some() {
            assert_eq!(report.validation.as_ref().unwrap().positions, 17);
        }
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

    #[test]
    #[ignore = "requires teacher, progress and held-out teacher; runs 128 minibatches"]
    fn actual_cyf_radam_updates_all_sampled_layer_groups() {
        let args = ReferenceArgs {
            arch: CYF_ARCH.into(),
            teacher: std::env::var("BULLETOU_SFNN2_TEACHER").unwrap(),
            progress_bin: std::env::var("BULLETOU_SFNN2_PROGRESS").unwrap().into(),
            steps: 128,
            batch_size: 1024,
            lr: 0.001,
            device: 0,
            seed: 1,
            checkpoint_out: None,
            nn_bin_out: None,
            resume_from: None,
            test_teacher: Some(std::env::var("BULLETOU_SFNN2_TEST_TEACHER").unwrap()),
            test_positions: 1024,
            validation_every: 32,
            checkpoint_every: 0,
            checkpoint_dir: None,
            trace_updates: true, score_drop_abs: 0, validation_score_drop_abs: 0,
        };
        let report = run(&args).unwrap();
        assert_eq!(report.validation_steps, vec![32, 64, 96, 128]);
        for trace in &report.trace {
            assert!(trace.total > 0 && trace.changed > 0, "{trace:?}");
        }
        assert!(report.validation_history.iter().all(|v| v.loss.is_finite() && v.quantized_loss.is_finite()));
    }
}
