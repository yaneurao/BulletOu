use std::path::PathBuf;
use clap::{ArgAction, Parser, ValueEnum};
use bulletou_config::{BackendKind, SfnnInitBiasMode, ValidationPositionCount, TestSampleMode, LrScheduleKind, OptimizerKind};
use bulletou_layerstack::{TrainArch, SfnnFactorizerAlphaSpec, SfnnFactorizerSpec};
use bulletou_position_lr::PlateauMonitor;

pub const DEFAULT_POSITIONS_PER_SUPERBATCH: usize = 100_000_000;
pub const DEFAULT_SFNN_INIT_L2_L3_SCALE: f32 = 1.0;
pub const DEFAULT_WRM_NNUE2SCORE: f32 = 600.0;
pub const DEFAULT_WRM_IN_OFFSET: f32 = 270.0;
pub const DEFAULT_WRM_IN_SCALING: f32 = 340.0;
pub const DEFAULT_WRM_TARGET_OFFSET: f32 = 270.0;
pub const DEFAULT_WRM_TARGET_SCALING: f32 = 380.0;
pub const DEFAULT_SCORE_WINRATE_ANALYSIS_POSITIONS: usize = 1_000_000;
pub const DEFAULT_SCORE_WINRATE_FIT_POSITIONS: usize = 100_000;
pub const DEFAULT_SCORE_WINRATE_BIN_SIZE: u16 = 50;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
#[clap(rename_all = "kebab-case")]
pub enum SfnnUpdateScopeArg {
    All,
    #[value(name = "l2-l3")]
    L2L3,
    L3Only,
    BiasOnly,
    L3BiasOnly,
}

impl SfnnUpdateScopeArg {
    pub fn cli_name(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::L2L3 => "l2-l3",
            Self::L3Only => "l3-only",
            Self::BiasOnly => "bias-only",
            Self::L3BiasOnly => "l3-bias-only",
        }
    }
}



pub fn parse_save_rate(value: &str) -> Result<usize, String> {
    if value == "none" {
        return Ok(0);
    }
    value.parse::<usize>().map_err(|_| "expected a non-negative integer or 'none' (same as 0)".to_string())
}

pub fn parse_ft_factorizer_alpha(raw: &str) -> Result<f32, String> {
    SfnnFactorizerAlphaSpec::parse_value(raw, "ft-factorizer-alpha")
}

pub fn validate_wrm_target_epsilon(epsilon: f32, wrm: bool) -> Result<(), String> {
    if !epsilon.is_finite() || !(0.0..0.5).contains(&epsilon) {
        return Err("--wrm-target-epsilon must be finite and 0 <= epsilon < 0.5".to_string());
    }
    if epsilon != 0.0 && !wrm {
        return Err("--wrm-target-epsilon requires WRM loss; remove --loss-sigmoid-mse".to_string());
    }
    Ok(())
}

pub fn parse_wrm_target_epsilon(raw: &str) -> Result<f32, String> {
    let epsilon: f32 = raw.parse().map_err(|_| "--wrm-target-epsilon requires a number".to_string())?;
    validate_wrm_target_epsilon(epsilon, true)?;
    Ok(epsilon)
}

#[derive(Parser, Debug, Clone)]
#[command(name = "bulletou")]
#[command(about = "BulletOu unified trainer")]
#[command(args_override_self = true)]
#[command(
    after_help = "Subcommands:\n  nerf                       Post-process a supported nn.bin by adding reproducible ±1 noise to selected i8 weights\n  quantized-test             Measure accuracy/loss using an exported quantized SFNN nn.bin\n  quantized-weight-stats     Print layer-wise integer saturation statistics for an exported SFNN nn.bin\n  compare-sfnn-quantization  Compare fp32 state.bin and quantized nn.bin outputs on one validation set\n  calibrate-nn-bin           Fold a validation-tuned score offset into an exported SFNN nn.bin L3 bias\n  export-nn16                Export FP32 SFNN state.bin with int16 L1/L2/L3 weights (default QB=4096)\n  average-sfnn-state         Average multiple cuda-cpp SFNN state.bin files and export one nn.bin\n  progress-train             Train a shared 0..255 SFNN progress classifier from complete .pack games\n  export-progress-bin        Extract SFNN progress parameters from state.bin\n  bucket-count               Write SFNN LayerStack bucket occurrence counts to count.bin\n  bucket-stats               Measure SFNN LayerStack bucket dispersion without training\n  worker                     Run a long-lived JSON Lines worker process\n\nStandalone diagnostics:\n  --count-teacher           Count fixed-record teacher positions and exit\n  --analyze-score-winrate   Fit a sigmoid score->win-rate curve on teacher W/D/L data and exit\n\nRun `bulletou <subcommand> --help` for subcommand-specific options."
)]
pub struct Args {
    /// Print per-validation qstats/qstats-unit diagnostics. Measurement and CSV
    /// recording are unchanged when this display-only option is disabled.
    #[arg(long)]
    pub verbose: bool,
    #[arg(long, hide = true)]
    pub epoch_settings_json: Option<String>,
    /// Read BulletOu training options from a JSON file. Keys use snake_case
    /// names matching the CLI options without leading `--`, e.g.
    /// `lr_min` -> `--lr-min`. Command-line arguments written explicitly
    /// after this option override values from the file.
    #[arg(long = "settings-file")]
    pub settings_file: Option<PathBuf>,

    /// Training backend. BulletOu training is Windows-native C++/CUDA;
    /// this option remains for explicit scripts and currently accepts only `cuda-cpp`.
    #[arg(long, value_enum, default_value = "cuda-cpp")]
    pub backend: BackendKind,

    /// CUDA device index for the Windows-native C++/CUDA backend.
    #[arg(long, default_value = "0")]
    pub cuda_cpp_device: i32,

    /// Run the C++/CUDA backend bring-up smoke and exit.
    #[arg(long)]
    pub cuda_cpp_smoke: bool,

    /// Optional initial training state (`state.bin`) used to start a new
    /// experiment from an existing checkpoint. If Ranger optimizer records are
    /// present, they are restored together with the weights.
    #[arg(long)]
    pub initial_state: Option<PathBuf>,

    /// Transfer the gradient EMA from a BulletOu RAdam checkpoint to tatara SGD.
    #[arg(long, requires = "initial_state")]
    pub transfer_radam_momentum: bool,

    /// Explicit teacher dataloader position file used when branching a new
    /// experiment from `--initial-state`. Format is the same as checkpoint
    /// `dataloader_pos.txt`: `<byte_offset>,<plies>`.
    #[arg(long, requires = "initial_state")]
    pub initial_dataloader_pos: Option<PathBuf>,

    /// Temporary Windows-native C++/CUDA direct-trainer batch count.
    /// This currently runs NNUE_HALFKP fixed-layout train steps without
    /// production checkpoint/resume orchestration.
    #[arg(long)]
    pub cuda_cpp_train_steps: Option<usize>,

    /// Profile the first N C++/CUDA direct-trainer steps with CUDA events.
    /// Prints upload/forward/loss/backward/update GPU time per profiled step.
    #[arg(long, default_value = "0")]
    pub cuda_cpp_profile_steps: usize,

    /// Write per-superbatch cuda-cpp diagnostics. `1` profiles one CUDA step
    /// every superbatch, `N` profiles one CUDA step every N superbatches, and
    /// `0` disables the diagnostics log. The profiled step synchronises CUDA
    /// streams, so enable this only while diagnosing throughput.
    #[arg(long, default_value = "0")]
    pub cuda_cpp_diagnostics_rate: usize,

    /// Skip the final `cuda-cpp-direct` full-state output; direct-step mode
    /// also skips its final checkpoint. Production mode requires save-rate 0
    /// and save-epoch-end false. Useful for disposable validation probes.
    #[arg(long)]
    pub cuda_cpp_skip_final_output: bool,

    /// Keep SFNN Ranger optimizer state when disabling/folding factorizer
    /// tensors during initial state migration. By default BulletOu resets
    /// optimizer state when the SFNN parameterization changes. This flag is an
    /// experiment knob for A/B tests; it folds momentum/velocity/slow tensors
    /// into the remaining base tensors using the same mapping as weights.
    #[arg(long)]
    pub sfnn_keep_optimizer_state_on_factorizer_change: bool,

    #[arg(skip = 1.0)]
    pub sfnn_l1_lr_mult: f32,

    /// Multiply L1 learning rate by 0.1 for the first N superbatches of epoch 1.
    #[arg(long, default_value_t = 0)]
    pub sfnn_l1_initial_lr_suppress_sb: usize,

    #[arg(skip = 1.0)]
    pub sfnn_ft_lr_mult: f32,

    #[arg(skip = 1.0)]
    pub sfnn_l2_lr_mult: f32,

    /// LR multiplier for FT king-bucketed physical rows; shared factorizer and bias use the base LR.
    #[arg(long, default_value_t = 0.25)]
    pub ft_bucket_lr_mult: f32,

    /// Expected fraction of positions retained for FT weight gradients (tatara-style).
    #[arg(long, default_value_t = 1.0)]
    pub ft_grad_keep: f32,
    /// Sample FT weights and bias using the L1 input gradient norm when ft_grad_keep < 1.
    #[arg(long)]
    pub ft_grad_keep_from_l1: bool,
    /// Combine sampled FT weight gradients across Ranger steps (1, 2, 3 or 6).
    #[arg(long, default_value_t = 1)]
    pub ft_update_interval: u64,

    /// LR multiplier for FT ThreatFull rows; other FT feature groups are unaffected.
    #[arg(long, default_value_t = 0.5)]
    pub threat_lr_mult: f32,

    /// Number of FT units receiving ThreatFull input; omitted uses the full FT width.
    #[arg(long)]
    pub sfnn_threat_width: Option<usize>,

    /// Share a ThreatFull factorizer by attacker/target side and piece class.
    #[arg(long)]
    pub sfnn_threat_factorizer: bool,

    /// Share Threat weights by piece pair and source, destination and displacement.
    #[arg(long)]
    pub threat_square_factorize: bool,

    /// Learning rate for the piece-pair rows, relative to base LR.
    #[arg(long, default_value = "1.0")]
    pub threat_pair_virtual_lr_mult: f32,

    /// Learning rate for the square rows, relative to physical Threat LR.
    #[arg(long, default_value = "0.15")]
    pub threat_square_virtual_lr_mult: f32,

    /// Additional L2 bias LR multiplier, relative to the base learning rate.
    #[arg(long, default_value = "1.0")]
    pub sfnn_l2_bias_lr_mult: f32,

    /// SFNN L3 master weights/biases LR multiplier.
    #[arg(long, default_value = "1.0")]
    pub sfnn_l3_lr_mult: f32,

    /// Freeze SFNN L1 updates for the whole run. Frozen groups keep weights
    /// and Ranger state unchanged; their gradients are cleared after backward.
    /// This is mainly for final fine-tuning A/B tests after changing
    /// factorizer settings.
    #[arg(long)]
    pub sfnn_freeze_l1: bool,

    /// Load SFNN progress bucket parameters from a standalone progress.bin.
    /// If omitted, BulletOu uses the progress parameters already present in
    /// the initial/resumed state, or scratch-initialises them for a fresh
    /// progressN run. This option intentionally does not check
    /// --sfnn-bucket-counts; you may pair provisional count.bin/progress.bin
    /// files during experiments. Evaluation-network training never updates
    /// these parameters; train the classifier separately with progress-train.
    #[arg(long = "sfnn-progress-bin")]
    pub sfnn_progress_bin: Option<PathBuf>,

    /// Restrict which SFNN parameter groups receive optimizer updates.
    /// Default `all` keeps normal training. Use `l3-only`, `bias-only`, or
    /// `l3-bias-only` for conservative fine-tuning when quantized accuracy
    /// rises briefly and then collapses.
    #[arg(long, value_enum, default_value = "all")]
    pub sfnn_update_scope: SfnnUpdateScopeArg,

    /// Print CPU teacher batch preparation time for the Windows-native
    /// C++/CUDA backend. This disables the prepared-batch producer queue
    /// for clearer per-batch timings, so use it only for diagnosis.
    #[arg(long)]
    pub cuda_cpp_profile_teacher_prepare: bool,

    /// Benchmark CPU teacher decoding/materialisation for the selected SFNN
    /// architecture and exit without training or touching checkpoints.
    /// The benchmark runs the normal cuda-cpp teacher pipeline for N complete
    /// mini-batches and reports aggregate load/prepare/queue timings.
    #[arg(long)]
    pub bench_teacher_prepare_batches: Option<usize>,

    /// Read and write C++/CUDA direct-trainer minibatch loss every N steps
    /// for diagnostics. This synchronises the compute stream, so the default
    /// `0` disables training-loss readback entirely.
    #[arg(long, default_value = "0")]
    pub cuda_cpp_loss_readback_interval: usize,

    /// Teacher data: either a single file (`.hcpe` / `.hcpe3` / `.pack` /
    /// `.psv` / `.bin`), a directory containing such files (all matching files are
    /// concatenated), or a comma-separated list of either. Format is
    /// inferred from the extension; all included files must share the same
    /// data format. `.bin` is treated as PSV-compatible 40-byte records.
    #[arg(long)]
    pub teacher: String,

    /// Count teacher positions and exit without training. For fixed-record
    /// formats (HCPE / PSV) this just reads `file_size / record_size` per
    /// file (instant). HCPE3 / pack are variable-length and would need to
    /// walk every game; not yet supported by this flag.
    ///
    /// Use the printed total to pick `--superbatches N` for `geometric` / `cos`
    /// runs such that one epoch 竕・(or 竕､) the teacher size. With cosine
    /// annealing, period auto-aligns to `--superbatches`.
    #[arg(long)]
    pub count_teacher: bool,

    /// Analyze how a simple score sigmoid fits the teacher's
    /// `(score, game_result)` statistics. The first `--fit-positions` records
    /// fit the scale; the following `--analyze-positions` records are held out
    /// for reporting.
    #[arg(long)]
    pub analyze_score_winrate: bool,

    /// Number of teacher-prefix positions used to fit the score->win-rate
    /// sigmoid curve for `--analyze-score-winrate`.
    #[arg(long, default_value_t = DEFAULT_SCORE_WINRATE_FIT_POSITIONS)]
    pub fit_positions: usize,

    /// Number of held-out positions, immediately after `--fit-positions`, used
    /// by `--analyze-score-winrate`.
    #[arg(long, default_value_t = DEFAULT_SCORE_WINRATE_ANALYSIS_POSITIONS)]
    pub analyze_positions: usize,

    /// Score bucket width for the `--analyze-score-winrate` table.
    #[arg(long, alias = "score-bin-size", default_value_t = DEFAULT_SCORE_WINRATE_BIN_SIZE)]
    pub bin_size: u16,

    /// Optional CSV output for the `--analyze-score-winrate` per-score-bin
    /// calibration table.
    #[arg(long, alias = "analyze-output")]
    pub score_winrate_csv: Option<PathBuf>,

    /// Checkpoint output directory. This is an exact path and bypasses the
    /// auto-derived name, so `--tag` does not affect it.
    #[arg(long, conflicts_with = "output_folder")]
    pub output: Option<PathBuf>,

    /// Parent directory for auto-derived checkpoint names. Unlike `--output`,
    /// this keeps the default `<target>-<arch>[-<tag>]` directory name under
    /// the specified folder.
    #[arg(long, value_name = "DIR", conflicts_with = "output")]
    pub output_folder: Option<PathBuf>,

    /// Suffix appended to the auto-derived output directory name. Useful
    /// for running multiple experiments with the same network /
    /// architecture but different hyperparameters: each run lands in
    /// its own directory like
    /// `checkpoints/<target>-<arch>[-<tag>]` for NNUE/SFNN or
    /// `checkpoints/<target>[-<tag>]` for KPPT-family targets.
    /// Ignored when `--output` is set explicitly (the user-provided
    /// path wins).
    #[arg(long)]
    pub tag: Option<String>,

    /// Net identifier (prefix of the saved checkpoint subdirectory).
    /// Defaults to a per-target name.
    #[arg(long)]
    pub net_id: Option<String>,

    /// Mini-batch size (positions per gradient step). If omitted, BulletOu
    /// uses 65536 to match tatara's high-throughput recipe.
    #[arg(long)]
    pub batch_size: Option<usize>,

    /// Use this many mini-batches for one optimizer update.
    /// This is useful when VRAM forces a smaller `--batch-size` but you want
    /// the optimizer to see a larger virtual batch. Default 1 means update
    /// every mini-batch.
    #[arg(long, default_value_t = 1)]
    pub batches_per_update: usize,

    /// Experimental SFNN optimizer mode: update bucket-specific L1/L2/L3
    /// stack tensors only for LayerStack buckets touched since the previous
    /// optimizer update. Shared/axis/pair factorizer tensors and L0 remain
    /// normal full updates. This is a sparse/lazy Ranger variant, so results
    /// are not guaranteed to match the default optimizer exactly.
    #[arg(long)]
    pub sfnn_dirty_bucket_update: bool,

    /// Target positions consumed per superbatch. The actual value is rounded
    /// down to a multiple of `--batch-size` because the trainer advances in
    /// whole mini-batches. Default = 100M positions.
    #[arg(long, default_value_t = DEFAULT_POSITIONS_PER_SUPERBATCH)]
    pub positions_per_superbatch: usize,

    /// Cap on the number of superbatches per epoch. If omitted, there is no
    /// cap (= run until the dataloader reaches EOF). Specify this to stop
    /// each epoch early (e.g. to fit a quick smoke test). For `plateau`,
    /// this is only a safety cap; the epoch normally ends when `--lr-min`
    /// is reached.
    #[arg(long)]
    pub superbatches: Option<usize>,

    /// Force loading the latest checkpoint under the output directory,
    /// even if its stored resume config is missing or differs from the
    /// current command line. Use this only when you intentionally want to
    /// continue an old run with changed training controls.
    /// Set false to forbid resuming; omission retains automatic checkpoint detection.
    #[arg(long, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    pub resume: Option<bool>,

    /// Number of epochs to train. With explicit `--superbatches N`, one
    /// epoch is an LR/validation cycle of N superbatches; the teacher stream
    /// continues across epoch boundaries and wraps only at EOF. Without
    /// `--superbatches`, non-plateau schedules treat teacher EOF as the
    /// epoch end. With `plateau`, teacher EOF wraps back to the beginning
    /// inside the same epoch; the epoch ends when LR reaches `--lr-min` and
    /// the final min-LR retry has completed. If omitted, all LR schedules
    /// keep running without a fixed epoch cap.
    /// With a readable `--test-teacher`, training also stops before reaching
    /// this cap when an epoch-final validation run improves neither loss nor
    /// accuracy versus the previous epoch.
    #[arg(long, alias = "max-epoch")]
    pub max_epochs: Option<usize>,

    /// Initial optimizer learning rate. Default follows the tatara
    /// SFNN-1536 reference recipe.
    #[arg(long, default_value = "0.000875")]
    pub lr: f32,

    /// Optimizer: Ranger, compensated SGD, or tatara-compatible SGD.
    #[arg(long, value_enum, default_value = "ranger")]
    pub optimizer: OptimizerKind,

    /// Momentum coefficient for SGD, in [0, 1).
    #[arg(long, default_value_t = 0.9)]
    pub optimizer_momentum: f32,

    /// LR schedule kind. `step` applies fixed gamma drops within one epoch
    /// and warm-restarts to `--lr` at epoch boundaries. `geometric` and `cos` sweep
    /// `--lr` (lr_max) ->`--lr-min` over **one epoch**, warm-restarting to
    /// `--lr` at each epoch boundary. `plateau` keeps LR fixed during one
    /// superbatch, then reduces it when the validation monitor does not
    /// improve:
    ///
    /// - `step` (default) = `lr = max(lr_min, lr * gamma^n)` where n is
    ///   the number of completed `--lr-step-positions` intervals.
    ///   If `--lr-step-positions` is omitted, this is one gamma drop per
    ///   superbatch.
    /// - `geometric` = exponential interpolation in log space:
    ///   `lr(t) = lr_max * (lr_min/lr_max)^t` where t竏・0,1] is
    ///   "fraction of one epoch completed". Constant multiplicative
    ///   decay per batch.
    /// - `cos` = cosine annealing (SGDR-style):
    ///   `lr(t) = lr_min + 0.5 * (lr_max - lr_min) * (1 + cos(pi*t))`.
    ///   Slower descent at the start and end, fastest in the middle.
    /// - `plateau` = ReduceLROnPlateau: after each saved superbatch,
    ///   if the `--lr-plateau-monitor` metric did not improve, multiply LR by
    ///   `--lr-plateau-factor` and retry the same teacher interval.
    ///   When the next LR would fall below `--lr-min`, train that
    ///   interval one final time at exactly `--lr-min` and end the epoch.
    ///
    /// For `step` / `geometric` / `cos`, the epoch period is set by
    /// `--superbatches N` (`N * sb_size`). Without `--superbatches`,
    /// `step` uses open-ended gamma=0.992, while `geometric` / `cos` fall
    /// back to the teacher's total position count for HCPE / PSV and require
    /// an explicit period for HCPE3 / pack. `plateau` is validation-driven.
    #[arg(long, value_enum, default_value = "step")]
    pub lr_schedule: LrScheduleKind,

    /// SFNNv20 one-cycle or WSD horizon in optimizer updates. Defaults to the entire run.
    #[arg(long)]
    pub lr_total_steps: Option<u64>,
    /// Fraction of one cycle spent increasing the learning rate.
    #[arg(long)]
    pub lr_warmup_pct: Option<f32>,
    /// WSD only. Fraction of updates used for final cosine decay (default 0.25).
    #[arg(long)]
    pub lr_decay_pct: Option<f64>,
    /// Peak LR divided by initial LR.
    #[arg(long)]
    pub lr_div_factor: Option<f32>,
    /// Initial LR divided by final LR.
    #[arg(long)]
    pub lr_final_div_factor: Option<f32>,

    /// Floor LR. For `step` / `plateau`, this is the lower bound.
    /// For `geometric` / `cos`, this is reached at the end of each epoch
    /// before warm restart.
    /// Must be strictly positive for `step`, `geometric`, and `plateau`;
    /// cosine can use 0 but 1e-5 or 1e-6 is more typical.
    #[arg(long, default_value = "0.00001")]
    pub lr_min: f32,

    /// Multiplicative LR factor used by `--lr-schedule step`.
    /// If omitted and `--superbatches` is set, BulletOu computes gamma so
    /// LR reaches `--lr-min` within one epoch. If the epoch length is open-ended,
    /// tatara / bullet-shogi's default gamma=0.992 is used.
    #[arg(long)]
    pub lr_step_gamma: Option<f32>,

    /// Independent epoch 0 of N superbatches, linearly increasing LR (0 disables).
    /// Added before --max-epochs regular epochs; resumes do not restart it.
    /// Supported by cuda-cpp production step/geometric/cos schedules, including workers.
    #[arg(long, default_value_t = 0)]
    pub warmup_sb: usize,

    /// Increase LR from warmup_start_lr to lr during this epoch.
    #[arg(long)]
    pub warmup: bool,

    /// Initial LR for an epoch marked warmup.
    #[arg(long, default_value_t = 0.0)]
    pub warmup_start_lr: f32,

    /// Enable SFNNv20 fake quantization during training.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub sfnn_qat: bool,

    /// Position interval for one `step` decay. If omitted, one
    /// BulletOu superbatch is used (the effective `--positions-per-superbatch`,
    /// rounded down to a multiple of `--batch-size`).
    /// Omit this to decay once per BulletOu superbatch.
    /// Use `100000000` for position-fixed comparisons against
    /// nnue-pytorch's default 100M-position epoch.
    #[arg(long)]
    pub lr_step_positions: Option<u64>,

    /// ReduceLROnPlateau factor used by `--lr-schedule plateau`.
    /// Must satisfy `0 < factor < 1`.
    #[arg(long, default_value = "0.5")]
    pub lr_plateau_factor: f32,

    /// Minimum validation-loss improvement required by
    /// `--lr-schedule plateau`. With the default 0, any strictly lower
    /// validation loss counts as an improvement.
    #[arg(long, default_value = "0.0")]
    pub lr_plateau_min_delta: f32,

    /// Metric used by `--lr-schedule plateau` to accept a superbatch.
    /// `loss` keeps the historical behaviour. `accuracy` accepts updates
    /// whose held-out sign accuracy increases. `loss_or_accuracy` accepts
    /// either a lower loss or a higher accuracy, and is the practical default.
    #[arg(long, value_enum, default_value = "loss_or_accuracy")]
    pub lr_plateau_monitor: PlateauMonitor,

    /// Lambda: weight on the teacher's evaluation score (vs the actual
    /// game result) in the loss target. Matches YaneuraOu's built-in
    /// trainer convention:
    ///
    ///     target = lambda * eval_score + (1 - lambda) * game_result
    ///
    /// where `eval_score` is the teacher engine's score after sigmoid
    /// and `game_result` is W/D/L = 1.0 / 0.5 / 0.0 from side-to-move
    /// perspective. So `lambda = 1.0` trains on pure eval, `lambda = 0.0`
    /// trains on pure W/D/L, and intermediate values mix the two.
    /// Default 1.0 (pure eval) matches YaneuraOu's traditional default.
    ///
    /// (WDL = Win/Draw/Loss is the three-valued game-result label each
    /// teacher position carries alongside the eval score.)
    #[arg(long, default_value = "1.0")]
    pub lambda: f32,

    /// Teacher eval-score to win-rate sigmoid scale for `--loss-sigmoid-mse`
    /// and score/win-rate diagnostics. If omitted, BulletOu uses 600.
    #[arg(long)]
    pub scale: Option<f32>,

    /// YaneuraOu FV_SCALE assumed when converting quantized NNUE/SFNN raw
    /// output to engine scores for quantized validation and calibration. This
    /// is not written into `nn.bin` and does not control the default WRM
    /// training loss; use `--wrm-nnue2score` for the WRM training output scale.
    #[arg(long)]
    pub fv_scale: Option<f32>,

    /// Use tatara-style WRM loss. This is the default; the flag is accepted
    /// when you want the command line to state the loss explicitly. Use
    /// `--loss-sigmoid-mse` to force the plain sigmoid probability loss.
    #[arg(long, conflicts_with = "loss_sigmoid_mse")]
    pub win_rate_model: bool,

    /// Force the plain sigmoid probability loss instead of WRM.
    #[arg(long = "loss-sigmoid-mse", conflicts_with = "win_rate_model")]
    pub loss_sigmoid_mse: bool,

    /// Use BCE with logits and WRM teacher targets; requires --wrm-in-offset 0.
    #[arg(long, conflicts_with_all = ["loss_sigmoid_mse", "win_rate_model"])]
    pub loss_bce_with_logits: bool,

    /// SFNNv20 loss: wrm (1200/600, zero offsets, power 2) or stockfish-2026.
    #[arg(long)]
    pub loss: Option<String>,

    /// BCE training-only error weight: 1 + k*abs(prediction-target), detached
    /// and normalized to mean 1 per mini-batch. Validation remains plain BCE.
    #[arg(long, default_value_t = 0.0)]
    pub bce_error_weight_k: f32,

    /// Exponent of the probability-space error term `|prediction - target|^p`.
    /// `2.0` is squared error; `1.5`, `2.5`, etc. are experiment knobs.
    #[arg(long, default_value = "2.0")]
    pub loss_pow_exp: f32,

    /// WRM prediction-side output scale: `score_net = network_output * N`.
    #[arg(long, default_value_t = DEFAULT_WRM_NNUE2SCORE, default_value_if("loss", "wrm", "1200"))]
    pub wrm_nnue2score: f32,

    /// WRM prediction-side offset.
    #[arg(long, default_value_t = DEFAULT_WRM_IN_OFFSET, default_value_if("loss", "wrm", "0"))]
    pub wrm_in_offset: f32,

    /// WRM prediction-side scaling.
    #[arg(long, default_value_t = DEFAULT_WRM_IN_SCALING, default_value_if("loss", "wrm", "600"))]
    pub wrm_in_scaling: f32,

    /// WRM target-side offset.
    #[arg(long, default_value_t = DEFAULT_WRM_TARGET_OFFSET, default_value_if("loss", "wrm", "0"))]
    pub wrm_target_offset: f32,

    /// WRM target-side scaling.
    #[arg(long, default_value_t = DEFAULT_WRM_TARGET_SCALING, default_value_if("loss", "wrm", "600"))]
    pub wrm_target_scaling: f32,

    /// WRM teacher probability compression: epsilon + (1-2*epsilon)*t,
    /// before result blending. Predictions and accuracy are unchanged.
    /// Must be finite and 0 <= epsilon < 0.5; 0 disables compression.
    #[arg(long, default_value_t = 0.0, value_parser = parse_wrm_target_epsilon)]
    pub wrm_target_epsilon: f32,

    #[arg(skip = 0.0)]
    pub optimizer_weight_decay: f32,

    /// Weight decay for physical FT input features.
    #[arg(long, default_value_t = 0.02)]
    pub ft_weight_decay: f32,
    /// Weight decay for FT factorizer shared features.
    #[arg(long, default_value_t = 0.02)]
    pub virtual_ft_weight_decay: f32,
    /// Weight decay for dense bucket-specific weights (biases are excluded).
    #[arg(long, default_value_t = 0.0)]
    pub dense_weight_decay: f32,
    /// Weight decay for dense factorizer weights (biases are excluded).
    #[arg(long, default_value_t = 0.00004)]
    pub factorized_weight_decay: f32,

    /// Override training weight clipping: 0 disables it; N > 0 clips all updated
    /// weights and biases to [-N, +N]. Omitted: tatara per-layer bounds for SFNN
    /// (L1/L2 weights+biases and L3 weights at +/-127/64; FT and L3 bias unbounded).
    /// L1 shared/axis bounds apply to each coefficient-scaled contribution.
    /// Other architectures default to no clipping. Quantization limits are unchanged.
    #[arg(long)]
    pub optimizer_weight_clip: Option<f32>,

    /// Optimizer epsilon override for the selected optimizer. If omitted,
    /// the optimizer's own default is used.
    #[arg(long)]
    pub optimizer_epsilon: Option<f32>,

    /// Optimizer beta1 override for the selected optimizer. If omitted,
    /// the optimizer's own default is used. This matters for `ranger`:
    /// bullet-shogi's Ranger default is beta1=0.99, not AdamW's 0.9.
    #[arg(long)]
    pub optimizer_beta1: Option<f32>,

    /// Optimizer beta2 override for the selected optimizer. If omitted,
    /// the optimizer's own default is used.
    #[arg(long)]
    pub optimizer_beta2: Option<f32>,

    /// f32 -> integer quantisation scale for the YaneuraOu KPPT output.
    /// If omitted, per-component defaults are used (4000 for KK/KKP, 400
    /// for KPP). Ignored by NNUE eval types.
    #[arg(long)]
    pub yaneuraou_quant_scale: Option<f32>,

    /// Save every N superbatches (1 = save every superbatch, 5 = every 5th).
    /// Use 0 or none to disable periodic saves; each epoch's final superbatch
    /// is still saved unless --save-epoch-end false is set. Omission defaults to 20.
    #[arg(long, value_parser = parse_save_rate, value_name = "N|none")]
    pub save_rate: Option<usize>,

    /// Run held-out validation every N superbatches. Use 0 for epoch-end only,
    /// or -1 to disable it. If omitted, validation uses `--save-rate`.
    #[arg(long, allow_hyphen_values = true)]
    pub validation_rate: Option<isize>,

    /// Run fast GPU-proxy quantized SFNN validation every N superbatches
    /// without forcing a checkpoint save. Use 0 for epoch-end only, or -1 to disable it.
    /// This rounds weights to nn.bin scale
    /// and evaluates them with the GPU f32 forward path; use the
    /// `quantized-test` subcommand when exact integer-engine validation is
    /// required. If omitted, proxy quantized validation runs only when a
    /// checkpoint is saved.
    #[arg(long, allow_hyphen_values = true)]
    pub quantized_validation_rate: Option<isize>,

    /// Use the exact CPU integer SFNN forward path for live quantized
    /// validation. The default is the much faster GPU proxy, which is usually
    /// enough for watching the training trend.
    #[arg(long)]
    pub quantized_validation_exact: bool,

    /// Target engine's VALUE_MAX_EVAL for exact integer validation.
    #[arg(long, default_value_t = 31_753, value_parser = clap::value_parser!(i32).range(1..))]
    pub quantized_engine_max_eval: i32,

    /// Also save the final superbatch of each epoch even when it is not on a save-rate boundary.
    #[arg(long, default_value_t = true, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    pub save_epoch_end: bool,

    /// Teacher batch preparation worker threads (CPU side). Omit or set `0`
    /// for auto = OS logical thread count (`available_parallelism()`). If
    /// decode workers starve other CPU work, set this explicitly.
    #[arg(long)]
    pub threads: Option<usize>,

    /// GPU-side batch queue depth.
    #[arg(long, default_value = "32")]
    pub batch_queue_size: usize,

    /// Loader read buffer size in megabytes. PSV uses 40 bytes per record, so
    /// `--buffer-mb 4096` can hold about 107M positions (roughly one default
    /// superbatch) in the read buffer. This is the loader read buffer, not the
    /// optional training shuffle window; use `--teacher-shuffle-buffer-sbs` or
    /// `--teacher-shuffle-buffer-batches` for in-trainer shuffling.
    ///
    /// RAM usage: the buffer itself is `buffer_mb` MB. Including model,
    /// optimiser, and batch-queue data, expect peak memory to be somewhat
    /// higher than this buffer alone.
    #[arg(long, default_value = "4096")]
    pub buffer_mb: usize,

    /// In-trainer teacher shuffle window in mini-batches. If omitted, the
    /// window defaults to one superbatch (`batches_per_superbatch`). `0`
    /// disables it. When enabled, BulletOu uses two CPU windows, each
    /// accumulating `batch_size * N` decoded positions. It Fisher-Yates
    /// shuffles each window, emits mini-batches from one window, and
    /// fills/shuffles the other window in the background. Mutually exclusive
    /// with `--teacher-shuffle-buffer-sbs`.
    #[arg(long)]
    pub teacher_shuffle_buffer_batches: Option<usize>,

    /// In-trainer teacher shuffle window in superbatches. For example,
    /// `--teacher-shuffle-buffer-sbs 4` means four superbatches per CPU window,
    /// double-buffered. `0` disables it. Mutually exclusive with
    /// `--teacher-shuffle-buffer-batches`.
    #[arg(long)]
    pub teacher_shuffle_buffer_sbs: Option<usize>,

    /// Base seed for in-trainer teacher shuffle.
    #[arg(long, default_value = "0")]
    pub teacher_shuffle_seed: u64,

    /// Worker-mode only: keep this many superbatches of PSV-compatible
    /// teacher records (`.psv` / `.bin`) in the long-lived worker process RAM.
    /// The cache is rebuilt when the worker's accepted dataloader position
    /// advances. `0` or omission disables it. This is intentionally not a
    /// disk/temp cache; it disappears when the worker process exits.
    #[arg(long)]
    pub teacher_memory_cache_sbs: Option<usize>,

    /// HCPE decode parallelism. `0` (default) means auto = OS logical thread
    /// count (`available_parallelism()`). Use `--loader-threads 8` etc. to
    /// tune CPU pressure manually. The actual value is printed at startup as
    /// `read buffer ready: ... (N decode threads)`. Currently this only affects
    /// the HCPE loader; HCPE3 / .pack / .psv do not use this knob.
    #[arg(long, default_value = "0")]
    pub loader_threads: usize,

    /// Training score filter. Exclude |score| >= this value. Zero disables filtering.
    #[arg(long, default_value = "0")]
    pub score_drop_abs: u16,

    /// Independent score filter for validation and quantized validation. Zero includes all scores.
    #[arg(long, default_value_t = 0)]
    pub validation_score_drop_abs: u16,

    /// Exclude positions where the side to move is in check from SFNN training.
    #[arg(long)]
    pub skip_in_check: bool,

    /// Quantize merged packed Threat FT rows to int8 and accumulate as integers during QAT.
    #[arg(long)]
    pub ft_i8_clamp: bool,

    /// First global superbatch with SFNNv20 FT QAT (1-based). Dense QAT follows sfnn_qat.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u64).range(1..))]
    pub ft_weight_qat_start_sb: u64,

    /// Suspend both dense and FT training QAT during the One Cycle LR rise.
    #[arg(long)]
    pub sfnn_qat_after_warmup: bool,

    /// Training target architecture. Use `KPPT` / `KPP_KKPT` for
    /// KPPT-family targets, or the YaneuraOu Makefile architecture name after
    /// removing `YANEURAOU_ENGINE_`, e.g. `NNUE_halfkp_256x2_32_32` or
    /// `SFNN_halfka2_1024_7_64_k3k3`. Required for training unless using
    /// `--count-teacher` or `--cuda-cpp-smoke`.
    #[arg(long)]
    pub arch: Option<TrainArch>,

    /// Enable FT piece-feature factorization for HalfKA2 / HalfKA_hm2 / HalfKP training.
    /// Default: enabled for those inputs. Independent of --sfnn-factorizer,
    /// which controls LayerStack L1 sharing. Checkpoints must use the same
    /// FT factorization setting when resuming or loading --initial-state.
    #[arg(long = "sfnn-ft-factorizer", visible_alias = "ft-factorizer", default_value_t = true, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    pub ft_factorizer: bool,

    /// SFNNv20: clip effective FT weights every N optimizer updates; 0 clips at epoch end.
    #[arg(long, default_value_t = 0)]
    pub sfnn2_ft_clip_interval: u64,

    /// Multiplier of FT shared piece weights (SFNN HalfKA2 / HalfKA_hm2), default 1.
    /// Forward, gradients and export use the same coefficient. Range 0..=100.
    #[arg(long, default_value = "1.0", value_parser = parse_ft_factorizer_alpha)]
    pub ft_factorizer_alpha: f32,

    /// Initial-weight multiplier for SFNN / LayerStack networks. FT uses
    /// `scale * sqrt(1 / fan_in)`; bucket-specific L1/L2/L3 use `scale * 0.01`.
    /// Glorot flags override the corresponding legacy bounds. L1 shared uses
    /// fixed [-0.01, 0.01] or zero (not scaled). Default 1.0.
    #[arg(long, default_value = "1.0")]
    pub nnue_pytorch_init_scale: f32,

    /// Named scratch initializer for SFNN / SFNNv20 (currently stockfish-2026).
    #[arg(long)]
    pub sfnn_init: Option<String>,

    /// SFNN scratch initialisation for hidden biases (L0/L1/L2). The final
    /// output bias (L3) is always zero. `zero` is the default; `random`
    /// restores the old nnue-pytorch-style hidden-bias initialisation.
    #[arg(long = "sfnn-init-bias", value_enum, default_value = "zero")]
    pub sfnn_init_bias: SfnnInitBiasMode,

    /// Glorot-uniform FT base weights (scratch only); default false.
    #[arg(long)]
    pub sfnn_init_ft_glorot: bool,

    /// Zero FT shared weights (scratch only). False uses the selected FT
    /// initializer with shared-row fan-in. No effect without FT factorization.
    #[arg(long, default_value_t = true, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    pub sfnn_init_ft_shared_zero: bool,

    /// Glorot-uniform L2 scratch weights; default false.
    #[arg(long)]
    pub sfnn_init_l2_glorot: bool,

    /// Glorot-uniform L3 scratch weights; default false.
    #[arg(long)]
    pub sfnn_init_l3_glorot: bool,

    /// Glorot-uniform L1 bucket weights using actual connectivity (scratch only).
    /// Default off; shared weights and biases are controlled separately.
    #[arg(long)]
    pub sfnn_init_l1_glorot: bool,

    /// Zero-initialize L1 shared weights at scratch initialization only.
    /// Default off (legacy uniform [-0.01,0.01]); shared bias is always zero.
    #[arg(long)]
    pub sfnn_init_l1_shared_zero: bool,

    /// Extra multiplier applied only to SFNN L2/L3 scratch weights. The
    /// effective half-width is `0.01 * --nnue-pytorch-init-scale * this`,
    /// or `sqrt(6/(fan_in+fan_out)) * init_scale * this` with Glorot enabled.
    /// Default 1.0 gives tatara's [-0.01, 0.01] range without other overrides.
    #[arg(long = "sfnn-init-l2-l3-scale", default_value_t = DEFAULT_SFNN_INIT_L2_L3_SCALE)]
    pub sfnn_init_l2_l3_scale: f32,

    /// Override the SFNN L2 scratch-weight scale. If omitted,
    /// `--sfnn-init-l2-l3-scale` is used.
    #[arg(long = "sfnn-init-l2-scale")]
    pub sfnn_init_l2_scale: Option<f32>,

    /// Override the SFNN L3 scratch-weight scale. If omitted,
    /// `--sfnn-init-l2-l3-scale` is used.
    #[arg(long = "sfnn-init-l3-scale")]
    pub sfnn_init_l3_scale: Option<f32>,

    /// Select `--sfnn-factorizer shared`. Dense L1 shared weights start from
    /// uniform [-0.01, 0.01] (or zero with --sfnn-init-l1-shared-zero),
    /// with zero bias, and are folded into each bucket
    /// when saving nn.bin. L2/L3 have no factorizer. Compact L1 sharing requires explicit selection.
    #[arg(
        long = "sfnn-factorized",
        alias = "sfnn-factorized-l1",
        conflicts_with = "sfnn_factorizer",
        num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set
    )]
    pub sfnn_factorized: Option<bool>,

    /// Select SFNN dense-L1 factorizer terms (never L2/L3). Accepted values:
    /// `none`, `shared`, `axis`, or comma-separated per-family forms such as
    /// `king=axis,hand=shared` / `king=axis,hand=axis`.
    /// `axis` is shorthand for enabling every bucket axis available in the
    /// architecture: for example, `hand1024_k3k3` becomes
    /// `king=axis,hand=axis`, while `k3k3` becomes `king=axis`.
    /// Axis terms are full residual factors; they are folded into stack
    /// weights for validation and `nn.bin` export.
    #[arg(long = "sfnn-l1-factorizer", visible_alias = "sfnn-factorizer", conflicts_with = "sfnn_factorized")]
    pub sfnn_factorizer: Option<SfnnFactorizerSpec>,

    /// Scale the contribution of active SFNN factorizer terms during forward,
    /// backward, validation, and `nn.bin` export. Accepted values:
    /// `0.95`, `all=0.95`, `shared=0.95`, `king=0.90`,
    /// `hand=0.90`, or comma-separated forms such as
    /// `shared=0.95,king=1.50,hand=0.90`. Values must be in [0, 10].
    #[arg(long = "sfnn-l1-factorizer-alpha", visible_alias = "sfnn-factorizer-alpha")]
    pub sfnn_factorizer_alpha: Option<SfnnFactorizerAlphaSpec>,

    /// Extra Ranger weight decay applied only to SFNN base stack tensors
    /// whose layer has an active shared/axis factorizer term. This treats
    /// the base stack tensor as the bucket-specific residual and gently
    /// shrinks it toward the factorized shared/axis structure. Default 0
    /// keeps normal training.
    #[arg(long = "sfnn-factorizer-residual-decay", default_value = "0.0")]
    pub sfnn_factorizer_residual_decay: f32,

    /// Bucket-count file produced by `bulletou bucket-count`. With an active
    /// SFNN factorizer this enables the residual count gate by default. Pass
    /// `--sfnn-residual-count-gate-confidence 0` to use the file only for
    /// statistics or for explicitly requested count-confidence options.
    #[arg(long = "sfnn-bucket-counts")]
    pub sfnn_bucket_counts: Option<PathBuf>,

    /// Maximum count-aware residual decay for SFNN base stack tensors.
    /// Requires `--sfnn-bucket-counts` and
    /// `--sfnn-residual-count-confidence`. If omitted while residual count
    /// confidence is specified, BulletOu uses the default maximum decay 1e-7.
    #[arg(long = "sfnn-residual-count-decay")]
    pub sfnn_residual_count_decay: Option<f32>,

    /// Enables count-aware residual decay for bucket-specific residual tensors.
    /// `1.0` means roughly one residual parameter count is needed before the
    /// residual is trusted. Default 0 disables it.
    #[arg(long = "sfnn-residual-count-confidence")]
    pub sfnn_residual_count_confidence: Option<f32>,

    /// Dampens the bucket-specific residual contribution during SFNN forward,
    /// validation, quantized validation, and `nn.bin` export:
    /// `effective = shared + axis/pair + gate(count) * residual`, where
    /// `gate = count / (count + residual_params_per_bucket * confidence)`.
    /// Requires `--sfnn-bucket-counts` and an active factorizer. When
    /// `--sfnn-bucket-counts` is specified, default 1.0 enables this gate.
    /// Pass 0 to disable it.
    #[arg(long = "sfnn-residual-count-gate-confidence")]
    pub sfnn_residual_count_gate_confidence: Option<f32>,

    /// Dampens SFNN axis factorizer terms by count-derived confidence.
    /// Requires `--sfnn-bucket-counts`. `1.0` means roughly one axis term
    /// parameter count is needed before the axis term is trusted. Default 0
    /// disables it.
    #[arg(long = "sfnn-axis-count-confidence")]
    pub sfnn_axis_count_confidence: Option<f32>,

    /// Overrides `--sfnn-axis-count-confidence` for king-axis factorizer rows.
    #[arg(long = "sfnn-king-axis-count-confidence")]
    pub sfnn_king_axis_count_confidence: Option<f32>,

    /// Overrides `--sfnn-axis-count-confidence` for hand-axis factorizer rows.
    #[arg(long = "sfnn-hand-axis-count-confidence")]
    pub sfnn_hand_axis_count_confidence: Option<f32>,

    /// Overrides `--sfnn-axis-count-confidence` for progress-axis factorizer rows.
    #[arg(long = "sfnn-progress-axis-count-confidence")]
    pub sfnn_progress_axis_count_confidence: Option<f32>,

    /// Dampens SFNN pair factorizer terms by count-derived confidence.
    /// Requires `--sfnn-bucket-counts`. `1.0` means roughly one pair term
    /// parameter count is needed before the pair term is trusted. Default 0
    /// disables it.
    #[arg(long = "sfnn-pair-count-confidence")]
    pub sfnn_pair_count_confidence: Option<f32>,

    /// Overrides `--sfnn-pair-count-confidence` for king-hand pair factorizer rows.
    #[arg(long = "sfnn-king-hand-pair-count-confidence")]
    pub sfnn_king_hand_pair_count_confidence: Option<f32>,

    /// Overrides `--sfnn-pair-count-confidence` for king-progress pair factorizer rows.
    #[arg(long = "sfnn-king-progress-pair-count-confidence")]
    pub sfnn_king_progress_pair_count_confidence: Option<f32>,

    /// Overrides `--sfnn-pair-count-confidence` for hand-progress pair factorizer rows.
    #[arg(long = "sfnn-hand-progress-pair-count-confidence")]
    pub sfnn_hand_progress_pair_count_confidence: Option<f32>,

    /// Experimental L1-only quantization-aware training (default off).
    /// Fold L1 factors, fake-quantize weights to i8/QB=64 and bias to
    /// i32/(127*64), then train FP32 masters with identity STE. Other layers,
    /// validation metrics, optimizer settings and nn.bin format are unchanged.
    #[arg(long = "sfnn-qat-l1")]
    pub sfnn_qat_l1: bool,

    /// Non-BN FT weight/bias QAT (int16, scale 127), identity STE. Default off.
    #[arg(long)]
    pub sfnn_qat_ft: bool,
    /// Experimental FP16 FT weights for the 2304-wide HalfKA_hm2 training path.
    /// FP32 master weights are retained; optimizer moments remain FP32 unless separately enabled.
    #[arg(long)]
    pub sfnn_ft_fp16: bool,
    /// Use scaled FP16 temporary FT gradients in the experimental HalfKA_hm2 path.
    #[arg(long)]
    pub sfnn_ft_fp16_grad: bool,
    /// Keep FT activations in FP16 in the experimental HalfKA_hm2 training path.
    #[arg(long)]
    pub sfnn_ft_fp16_act: bool,
    /// Use scaled FP16 momentum and variance for FT weights (experimental).
    #[arg(long)]
    pub sfnn_ft_fp16_moments: bool,
    /// Enable all four experimental FT FP16 speed options (no TF32).
    #[arg(long)]
    pub all_optim: bool,
    /// Non-BN L2 weight/bias QAT (int8 weights, scale 64), identity STE. Default off.
    #[arg(long)]
    pub sfnn_qat_l2: bool,
    /// Non-BN L3 weight/bias QAT (int8 weights, scale 64), identity STE. Default off.
    #[arg(long)]
    pub sfnn_qat_l3: bool,

    /// Export an additional nn-gptq.bin after each numbered SFNN checkpoint.
    #[arg(long)]
    pub sfnn_gptq: bool,
    /// Training teacher file for GPTQ calibration. Defaults to the first
    /// supported file in the training teacher directory.
    #[arg(long)]
    pub sfnn_gptq_calibration_teacher: Option<PathBuf>,
    /// Number of positions read from the start of the calibration file.
    #[arg(long, default_value_t = 262144)]
    pub sfnn_gptq_calibration_positions: usize,

    /// Optional penalty for SFNN i8 weight saturation after factorizer folding.
    /// Default 0 disables it. The penalty is added as an optimizer-gradient
    /// term before each update and does not change the reported value loss.
    #[arg(long = "sfnn-saturation-penalty", default_value = "0.0")]
    pub sfnn_saturation_penalty: f32,

    /// Decoupled bullet-shogi NormLoss toward tensor L2 norm 1 (0 disables).
    /// FT weights excluded; FT bias and dense tensors included. Not bucket-wise.
    #[arg(long, default_value = "0.0")]
    pub sfnn_norm_loss_strength: f32,

    /// Center L2/L3 optimizer coordinates on GPU; inference format is unchanged.
    /// Requires cuda-cpp, none/shared factorizer, no decay/penalties/count gates.
    /// Weight clipping is disabled with a warning; supports gradient accumulation.
    #[arg(long)]
    pub sfnn_l2_l3_center: bool,

    /// Center dense L1 optimizer inputs on GPU (default off); independent of L2/L3 centering.
    /// Supports none/shared and accumulated batches; disables weight clipping with a warning.
    #[arg(long)]
    pub sfnn_l1_center: bool,

    /// BatchNorm before FT clamp/product (both perspectives share statistics).
    #[arg(long)]
    pub sfnn_bn_ft: bool,
    /// Bucket-wise BatchNorm before L1 normal/squared activations (not skip).
    #[arg(long)]
    pub sfnn_bn_l1: bool,
    /// Bucket-wise BatchNorm before L2 clamp.
    #[arg(long)]
    pub sfnn_bn_l2: bool,
    /// BN-aware FT/L1/L2/L3 weight/bias QAT, including training from scratch.
    /// Running statistics update unless --sfnn-bn-qat-freeze-stats is selected.
    #[arg(long)]
    pub sfnn_bn_qat: bool,
    /// Use inference-fold QAT with frozen, already calibrated BN statistics.
    #[arg(long)]
    pub sfnn_bn_qat_freeze_stats: bool,
    /// Bound BN-folded L2 master and Lookahead weights on load and after every update.
    /// Requires L2 BN and frozen-stat BN QAT. Default: off.
    #[arg(long)]
    pub sfnn_bn_l2_effective_weight_clip: bool,
    /// Reset low-contribution L2 units at each enabled epoch boundary.
    #[arg(long)]
    pub sfnn_l2_revive: bool,
    /// Reset low-contribution L1 branch pairs at each enabled epoch boundary.
    #[arg(long)]
    pub sfnn_l1_revive: bool,
    /// After L1 revival, multiply L1 learning rate by 0.1 for this many superbatches.
    #[arg(long, default_value_t = 0)]
    pub sfnn_l1_revive_lr_suppress_sb: usize,
    /// Reset upper-saturated shared FT units at each enabled epoch boundary.
    #[arg(long)]
    pub sfnn_ft_revive: bool,
    /// Legacy FT contribution threshold, ignored with a warning.
    #[arg(long)]
    pub sfnn_ft_revive_contribution_threshold: Option<f64>,
    /// FT unit upper saturation fraction for revival (default 0.99).
    #[arg(long)]
    pub sfnn_ft_revive_saturation_threshold: Option<f64>,
    /// Maximum number of validation batches used for FT revival.
    #[arg(long, default_value_t = 16)]
    pub sfnn_ft_revive_batches: usize,
    /// Reset when relative contribution is strictly below this fraction (0, 1]; default 1%.
    /// Explicit input also measures reset candidates when revival is off.
    #[arg(long)]
    pub sfnn_l1_revive_contribution_threshold: Option<f64>,
    /// Reset when relative contribution is strictly below this fraction (0, 1]; default 1%.
    /// Explicit input also measures reset candidates when revival is off.
    #[arg(long)]
    pub sfnn_l2_revive_contribution_threshold: Option<f64>,
    #[arg(long, hide = true)]
    pub sfnn_l1_revive_zero: bool,
    #[arg(long, hide = true)]
    pub sfnn_l2_revive_zero: bool,
    #[arg(long, hide = true)]
    pub sfnn_l1_revive_threshold: Option<f64>,
    #[arg(long, hide = true)]
    pub sfnn_l1_revive_zero_threshold: Option<f64>,
    #[arg(long, hide = true)]
    pub sfnn_l2_revive_threshold: Option<f64>,
    #[arg(long, hide = true)]
    pub sfnn_l2_revive_zero_threshold: Option<f64>,
    #[arg(long, default_value_t = 0.25)]
    pub sfnn_bn_gamma: f32,
    #[arg(long, default_value_t = 0.5)]
    pub sfnn_bn_beta: f32,
    /// New-batch EMA weight (0,1]; smaller values smooth running statistics. May change on resume.
    #[arg(long, default_value_t = 0.1)]
    pub sfnn_bn_momentum: f32,
    /// BN gamma/beta LR = current LR times this multiplier. Zero freezes their optimizer too.
    #[arg(long, default_value_t = 1.0)]
    pub sfnn_bn_affine_lr_multiplier: f32,
    #[arg(long, default_value_t = 1e-5)]
    pub sfnn_bn_epsilon: f32,

    /// Ordinary NNUE BatchNorm before FT CReLU (shared across both perspectives).
    #[arg(long)]
    pub nnue_bn_ft: bool,
    /// Ordinary NNUE BatchNorm before the first dense hidden CReLU.
    #[arg(long)]
    pub nnue_bn_l1: bool,
    /// Ordinary NNUE BatchNorm before the second dense hidden CReLU.
    #[arg(long)]
    pub nnue_bn_l2: bool,
    #[arg(long, default_value_t = 0.25)]
    pub nnue_bn_gamma: f32,
    #[arg(long, default_value_t = 0.5)]
    pub nnue_bn_beta: f32,
    #[arg(long, default_value_t = 0.1)]
    pub nnue_bn_momentum: f32,
    #[arg(long, default_value_t = 1e-5)]
    pub nnue_bn_epsilon: f32,

    /// Clip folded L1 weights (residual + shared + active axes/pairs) to [-2,127/64] after updates.
    /// Default off. Projects fast and Lookahead slow weights; preserves biases/moments.
    #[arg(long)]
    pub sfnn_l1_effective_weight_clip: bool,
    /// Linear activation penalty for persistently saturated FT units (0 disables).
    #[arg(long, default_value_t = 0.0)]
    pub sfnn_ft_saturation_penalty: f32,
    /// Minimum saturated fraction of eligible training perspectives, in (0,1].
    #[arg(long, default_value_t = 0.2)]
    pub sfnn_ft_saturation_rate: f32,
    /// Consecutive training microbatches required before applying the FT penalty.
    #[arg(long, default_value_t = 1)]
    pub sfnn_ft_saturation_patience: usize,

    /// Quantized i8 threshold used by `--sfnn-saturation-penalty`, in QB
    /// units. 127 means only weights that would hit the i8 edge are
    /// penalized; lower values start damping earlier.
    #[arg(long = "sfnn-saturation-threshold", default_value = "127.0")]
    pub sfnn_saturation_threshold: f32,

    /// Held-out test set (.hcpe / .psv / .bin) for sign-agreement validation
    /// during training. When set, the trainer runs validation after
    /// each validation event (= every `--validation-rate` superbatches,
    /// defaulting to `--save-rate`) and also at save events: samples
    /// all positions from this file by default, runs them through
    /// the model, and emits per-superbatch
    /// `test_value_accuracy` and `test_value_loss` columns into
    /// `learn.log`. Use `--validation-score-drop-abs` to exclude
    /// positions at or above an absolute teacher score from both metrics.
    /// By default the training score filter does not affect validation.
    ///
    /// Only NNUE / SFNN eval types are supported (the network's raw
    /// output is a single scalar). KPPT family is skipped.
    #[arg(long)]
    pub test_teacher: Option<PathBuf>,

    /// Number of positions to sample from `--test-teacher` per validation
    /// event, or `all`. If omitted, all positions in the fixed-record
    /// validation teacher are used.
    #[arg(long, value_name = "N|all")]
    pub test_positions: Option<ValidationPositionCount>,

    /// How to choose validation positions from `--test-teacher`.
    /// `sequential` reads the first `--test-positions` fixed records and
    /// is useful for byte-for-byte parity against external trainers. This
    /// option has no effect when `--test-positions` is omitted or `all`
    /// because all validation positions are used.
    #[arg(long, value_enum, default_value = "random")]
    pub test_sample: TestSampleMode,

    /// GPU batch size for the validation forward pass. Larger is faster
    /// but uses more VRAM. Independent of `--batch-size` (which
    /// controls training).
    #[arg(long, default_value = "65536")]
    pub test_batch_size: usize,

    /// Seed for the random sampler in `--test-teacher`. `0`
    /// (default) means "use a time-based seed" (= different sample
    /// each validation event). Pass any non-zero value for a reproducible
    /// sample (same positions every time).
    #[arg(long, default_value = "0")]
    pub test_seed: u64,
}
