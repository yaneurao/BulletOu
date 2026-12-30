//! Teacher-to-`FastBatchHost` helpers shared by fixture exporters and future
//! fast backend trainers.

use std::{
    collections::BTreeMap,
    error::Error,
    fmt,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
};

use rayon::prelude::*;

use crate::{
    game::{
        inputs::{
            Factorised, HALFKP_MAX_ACTIVE_FEATURES, KP_MAX_ACTIVE, ShogiHalfKP, ShogiHalfKPPieceFactorizer,
            ShogiHalfKa2, SparseInputType, fill_halfka2_feature_indices_from_board, fill_halfkp_feature_indices,
            fill_ka2_feature_indices_from_board, fill_kp_feature_indices,
            fill_halfka_hm1_feature_indices_from_board, fill_halfka_hm2_feature_indices_from_board,
            fill_halfkahm2_cyf_options,
        },
        outputs::{
            SHOGI_SFNN_PROGRESS_MAX_ACTIVE, ShogiProgressKPAbs, ShogiSfnnLayerStackBucket,
            ShogiSfnnLayerStackBucketKind, ShogiSfnnProgressQ16Params,
            shogi_sfnn_progress_0_to_255_from_board_with_params, shogi_sfnn_progress_bucket_from_value,
        },
    },
    shogi::{PackedSfenValue, ShogiBoard},
    teacher_path::{DataFormat, expand_teacher, infer_data_format},
    value::{
        FastBatchHost, FastBatchLayout, FastBatchProgressHost, NoOutputBuckets,
        loader::{
            DataLoader, DefaultDataLoader, DirectSequentialDataLoader, Hcpe3DataLoader, HcpeDataLoader,
            MemoryDataLoader, parallel::PsvStream, ShogiPackLoader, WinRateModelTargetParams,
            load_and_map_shuffled_batches_with_prefetch, teacher_shuffle_window_records, win_rate_model_score_from_table,
            win_rate_model_score_table,
        },
    },
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TeacherDataloaderPos {
    pub byte_offset: u64,
    pub plies: usize,
}

#[derive(Debug, Clone)]
pub struct HalfkpTeacherBatchConfig<'a> {
    pub teacher: &'a str,
    pub batch_size: usize,
    pub batch_index: usize,
    /// Exact concatenated dataloader position to resume from. When set,
    /// supported loaders start from this position instead of deriving a skip
    /// from `batch_index`; `batch_index` is still used for source labels.
    pub dataloader_resume_pos: Option<TeacherDataloaderPos>,
    pub buffer_mb: usize,
    /// HCPE decode threads. `0` means loader default/auto.
    pub loader_threads: usize,
    /// CPU worker threads used while materialising the prepared batch.
    pub threads: usize,
    /// Prepared-batch queue depth used to overlap CPU materialisation with GPU consumption.
    pub queue_depth: usize,
    /// Lambda on teacher eval score when target values are prepared.
    pub lambda: f32,
    /// Eval-to-score sigmoid scale used while preparing teacher targets.
    pub scale: f32,
    /// Use win-rate-model target conversion while preparing teacher targets.
    pub win_rate_model: bool,
    /// WRM target-side score-to-probability parameters.
    pub wrm_target: WinRateModelTargetParams,
    /// Add tatara-style HalfKP piece-input virtual rows to the FT input.
    pub ft_factorize: bool,
    /// Drop positions whose absolute teacher score is at least this value.
    pub score_drop_abs: Option<u16>,
    /// Shuffle window size in mini-batches. `0` disables in-trainer shuffling.
    pub teacher_shuffle_buffer_batches: usize,
    /// Base seed for deterministic teacher shuffle windows.
    pub teacher_shuffle_seed: u64,
    /// Print CPU batch materialisation timing for profiling runs.
    pub profile_prepare: bool,
}

#[derive(Debug, Clone)]
pub struct HalfkpTeacherBatch {
    pub batch: FastBatchHost,
    pub source: String,
    pub dataloader_pos: Option<TeacherDataloaderPos>,
}

#[derive(Debug, Clone)]
pub struct KpTeacherBatchConfig<'a> {
    pub teacher: &'a str,
    pub batch_size: usize,
    pub batch_index: usize,
    pub dataloader_resume_pos: Option<TeacherDataloaderPos>,
    pub buffer_mb: usize,
    pub loader_threads: usize,
    pub threads: usize,
    pub queue_depth: usize,
    pub lambda: f32,
    pub scale: f32,
    pub win_rate_model: bool,
    pub wrm_target: WinRateModelTargetParams,
    pub score_drop_abs: Option<u16>,
    pub teacher_shuffle_buffer_batches: usize,
    pub teacher_shuffle_seed: u64,
    /// Print CPU batch materialisation timing for profiling runs.
    pub profile_prepare: bool,
}

#[derive(Debug, Clone)]
pub struct KpTeacherBatch {
    pub batch: FastBatchHost,
    pub source: String,
    pub dataloader_pos: Option<TeacherDataloaderPos>,
}

#[derive(Debug, Clone)]
pub struct KpptTeacherBatchConfig<'a> {
    pub teacher: &'a str,
    pub batch_size: usize,
    pub batch_index: usize,
    pub dataloader_resume_pos: Option<TeacherDataloaderPos>,
    pub buffer_mb: usize,
    pub loader_threads: usize,
    pub threads: usize,
    pub queue_depth: usize,
    pub lambda: f32,
    pub scale: f32,
    pub win_rate_model: bool,
    pub wrm_target: WinRateModelTargetParams,
    pub score_drop_abs: Option<u16>,
    pub teacher_shuffle_buffer_batches: usize,
    pub teacher_shuffle_seed: u64,
    /// Print CPU batch materialisation timing for profiling runs.
    pub profile_prepare: bool,
}

#[derive(Debug, Clone)]
pub struct KpptTeacherBatch {
    pub batch: FastBatchHost,
    pub source: String,
    pub dataloader_pos: Option<TeacherDataloaderPos>,
}

#[derive(Debug, Clone)]
pub struct SfnnTeacherBatchConfig<'a> {
    pub skip_in_check: bool,
    /// Streaming filter before batching. Unlike score_drop_abs (loss mask),
    /// rejected records advance the source cursor without occupying a batch slot.
    pub refill_score_drop_abs: Option<u16>,
    pub teacher: &'a str,
    pub batch_size: usize,
    pub batch_index: usize,
    pub dataloader_resume_pos: Option<TeacherDataloaderPos>,
    pub layerstack_bucket: ShogiSfnnLayerStackBucketKind,
    pub buffer_mb: usize,
    pub loader_threads: usize,
    pub threads: usize,
    pub queue_depth: usize,
    pub lambda: f32,
    pub scale: f32,
    pub win_rate_model: bool,
    pub wrm_target: WinRateModelTargetParams,
    /// If set for a progressN SFNN architecture, materialise the final hard
    /// progress bucket directly and skip the progress feature buffer. Otherwise
    /// the consumer computes fixed buckets from the emitted active indices.
    pub hard_progress_params: Option<ShogiSfnnProgressQ16Params>,
    pub score_drop_abs: Option<u16>,
    pub teacher_shuffle_buffer_batches: usize,
    pub teacher_shuffle_seed: u64,
    /// Print CPU batch materialisation timing for profiling runs.
    pub profile_prepare: bool,
    /// Compact CYF sparse rows, with a full-width fallback on overflow.
    pub compact_sparse: bool,
}

#[derive(Debug, Clone)]
pub struct SfnnTeacherBatch {
    pub batch: FastBatchHost,
    /// Signed 24-bit rows for both views. Only trailing -1 padding may be
    /// omitted, using the same transfer stride for every row in both views.
    /// The packed-only visitor may omit both i32 views (max_active = 0).
    pub packed24: Option<PackedSparse24>,
    pub source: String,
    pub dataloader_pos: Option<TeacherDataloaderPos>,
    pub timing: TeacherBatchTiming,
}

#[derive(Debug, Default)]
struct TransferBytes {
    plain: Vec<u8>,
    #[cfg(feature = "cuda-cpp-backend")]
    pinned: Option<(bulletou_cuda_cpp::PinnedBytes, usize)>,
    #[cfg(feature = "cuda-cpp-backend")]
    pin_failed: bool,
}

impl TransferBytes {
    fn resize(&mut self, len: usize) {
        #[cfg(feature = "cuda-cpp-backend")]
        if let Some((buf, used)) = &mut self.pinned {
            if len <= buf.as_slice().len() {
                *used = len;
                return;
            }
            self.pinned = None;
        }
        self.plain.resize(len, 0);
    }

    // Widen from the back so that an expanded row never clobbers an
    // unread prefix. Unlike resize for a fresh batch, preserve old bytes
    // even when the pinned allocation is too small for the new stride.
    #[cfg(target_arch = "x86_64")]
    fn widen_packed_rows(&mut self, old: usize, new: usize, tails: &[(usize, Vec<i32>)]) {
        let rows = self.len() / (3 * old);
        let len = rows * 3 * new;
        #[cfg(feature = "cuda-cpp-backend")]
        if let Some((buf, used)) = &self.pinned {
            if len > buf.as_slice().len() {
                self.plain.reserve(len);
                self.plain.extend_from_slice(&buf.as_slice()[..*used]);
                self.pinned = None;
            }
        }
        self.resize(len);
        let bytes = &mut self[..];
        for row in (0..rows).rev() {
            let src = row * 3 * old;
            let dst = row * 3 * new;
            bytes.copy_within(src..src + 3 * old, dst);
            bytes[dst + 3 * old..dst + 3 * new].fill(0xff);
        }
        for (row, tail) in tails {
            let start = (row * new + old) * 3;
            for (slot, index) in bytes[start..start + tail.len() * 3].chunks_exact_mut(3).zip(tail) {
                slot.copy_from_slice(&index.to_le_bytes()[..3]);
            }
        }
    }

    #[cfg(feature = "cuda-cpp-backend")]
    fn pin_for_reuse(&mut self, ctx: &bulletou_cuda_cpp::Context) {
        // A wider batch can outgrow a previously pinned allocation. Allow
        // the consumer to pin its replacement after upload. Only a failed
        // allocation disables future attempts for this recycled buffer.
        if self.pinned.is_some() || self.pin_failed { return; }
        let len = self.plain.len();
        // Bound page-locked memory and allow for small changes in row width.
        if !(1024*1024..=32*1024*1024).contains(&len) { return; }
        let cap = len.next_multiple_of(4*1024*1024);
        if let Ok(storage) = bulletou_cuda_cpp::PinnedBytes::new(ctx, cap) {
            self.pinned = Some((storage, len));
            self.plain = Vec::new();
        } else {
            self.pin_failed = true;
        }
    }
}

impl std::ops::Deref for TransferBytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        #[cfg(feature = "cuda-cpp-backend")]
        if let Some((buf, len)) = &self.pinned { return &buf.as_slice()[..*len]; }
        &self.plain
    }
}

impl std::ops::DerefMut for TransferBytes {
    fn deref_mut(&mut self) -> &mut [u8] {
        #[cfg(feature = "cuda-cpp-backend")]
        if let Some((buf, len)) = &mut self.pinned { return &mut buf.as_mut_slice()[..*len]; }
        &mut self.plain
    }
}

impl From<Vec<u8>> for TransferBytes {
    fn from(plain: Vec<u8>) -> Self { Self { plain, ..Self::default() } }
}

type TransferPair = (TransferBytes, TransferBytes);

/// Compressed sparse inputs, returned to the producer for buffer reuse on drop.
#[derive(Debug)]
pub struct PackedSparse24 {
    first: TransferBytes,
    second: TransferBytes,
    recycle: Option<mpsc::SyncSender<TransferPair>>,
    sparse_recycle: Option<mpsc::SyncSender<(Vec<i32>, Vec<i32>)>>,
}

// The exact maximum row length is known only after all workers finish.
// A prediction only controls how much padding is transferred. If it is
// too narrow, repack from the host rows or rebuild them if not retained.
#[derive(Default)]
struct SparseTransfer {
    used: usize,
    packed_only: bool,
    early: Option<PackedSparse24>,
}

impl SparseTransfer {
    fn finish(&mut self, used: usize, batch_size: usize) {
        self.used = used;
        if self.early.as_ref().is_some_and(|p| p.first.len() < used * batch_size * 3) {
            self.early = None;
        }
    }
}

impl PackedSparse24 {
    /// Return the wide host arrays after the training step consumed the packed copy.
    /// Never block the consumer, including during shutdown.
    pub fn recycle_host(self, batch: FastBatchHost) {
        if let Some(tx) = &self.sparse_recycle {
            let _ = tx.try_send((batch.stm, batch.nstm));
        }
    }

    /// Called on the consumer after the upload has completed. On the next
    /// use the producer writes directly into the page-locked allocation.
    #[cfg(feature = "cuda-cpp-backend")]
    pub fn recycle_cuda(mut self, batch: FastBatchHost, ctx: &bulletou_cuda_cpp::Context) {
        if self.recycle.is_some() {
            self.first.pin_for_reuse(ctx);
            self.second.pin_for_reuse(ctx);
        }
        self.recycle_host(batch);
    }

    /// Both buffers contain exactly three bytes per feature index.
    pub fn slices(&self) -> (&[u8], &[u8]) {
        (&self.first, &self.second)
    }
}

impl Clone for PackedSparse24 {
    fn clone(&self) -> Self {
        Self { first: self.first.to_vec().into(), second: self.second.to_vec().into(), sparse_recycle: None, recycle: None }
    }
}

impl Drop for PackedSparse24 {
    fn drop(&mut self) {
        if let Some(tx) = self.recycle.take() {
            let pair = (std::mem::take(&mut self.first), std::mem::take(&mut self.second));
            let _ = tx.try_send(pair);
        }
    }
}

#[derive(Clone)]
pub struct PackedSfenMemoryTeacherCache {
    data: Arc<[PackedSfenValue]>,
    source: String,
    base_record_index: u64,
    total_records: u64,
    record_size: usize,
}

impl PackedSfenMemoryTeacherCache {
    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    pub fn bytes(&self) -> usize {
        self.data.len().saturating_mul(self.record_size)
    }

    pub fn source(&self) -> &str {
        &self.source
    }

    fn dataloader_pos_after_batch(&self, batch_size: usize, visited_batches: usize) -> Option<TeacherDataloaderPos> {
        fixed_record_dataloader_pos_after_batch(
            self.base_record_index,
            self.total_records,
            self.record_size,
            batch_size,
            visited_batches,
        )
    }

    fn loader(&self, chunk_size: usize) -> MemoryDataLoader<PackedSfenValue> {
        MemoryDataLoader::new(self.data.clone(), chunk_size, self.source.clone())
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct TeacherBatchTiming {
    /// Time spent in the producer before the next complete batch is yielded by
    /// the data loader. This includes file I/O, decoding, incomplete-batch
    /// assembly, and optional teacher-shuffle window preparation.
    pub producer_load_sec: f64,
    /// Time spent materialising `FastBatchHost` from decoded teacher positions.
    pub producer_prepare_sec: f64,
    /// Time the consumer spent waiting for a prepared batch from the producer
    /// queue. A large value means the GPU-side training loop was starved by the
    /// teacher producer.
    pub consumer_queue_wait_sec: f64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TeacherBatchError {
    message: String,
}

impl TeacherBatchError {
    fn invalid_input(message: impl Into<String>) -> Self {
        Self { message: message.into() }
    }
}

impl fmt::Display for TeacherBatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl Error for TeacherBatchError {}

#[derive(Debug, Clone, Copy)]
pub struct ScoreWinrateAnalysisConfig<'a> {
    pub teacher: &'a str,
    /// Number of teacher-prefix positions used to fit the score->win-rate curves.
    pub fit_positions: usize,
    /// Number of positions after the fit prefix used for held-out evaluation.
    pub eval_positions: usize,
    /// Score bucket width used only for the printed/CSV calibration table.
    pub bin_size: u16,
    pub buffer_mb: usize,
    pub loader_threads: usize,
    pub score_drop_abs: Option<u16>,
}

#[derive(Debug, Clone, Copy)]
pub struct ScoreWinrateModelMetrics {
    pub bce: f64,
    pub brier: f64,
}

#[derive(Debug, Clone)]
pub struct ScoreWinrateAnalysisReport {
    pub sigmoid_scale: f32,
    pub sigmoid_fitted: bool,
    pub sigmoid_fit: ScoreWinrateModelMetrics,
    pub sigmoid_eval: ScoreWinrateModelMetrics,
    pub requested_fit_positions: usize,
    pub observed_fit_positions: usize,
    pub used_fit_positions: usize,
    pub decisive_fit_positions: usize,
    pub drawn_fit_positions: usize,
    pub filtered_fit_positions: usize,
    pub requested_eval_positions: usize,
    pub observed_eval_positions: usize,
    pub used_eval_positions: usize,
    pub decisive_eval_positions: usize,
    pub drawn_eval_positions: usize,
    pub filtered_eval_positions: usize,
    pub bin_size: u16,
    pub bins: Vec<ScoreWinrateBinReport>,
}

#[derive(Debug, Clone)]
pub struct ScoreWinrateBinReport {
    pub score_min: i32,
    pub score_max: i32,
    pub count: usize,
    pub wins: usize,
    pub losses: usize,
    pub draws: usize,
    pub empirical: f64,
    pub sigmoid: f64,
}

#[derive(Clone, Copy, Default)]
struct ScoreWinrateOutcomeBin {
    wins: u32,
    losses: u32,
    draws: u32,
}

impl ScoreWinrateOutcomeBin {
    fn count(self) -> usize {
        self.wins as usize + self.losses as usize + self.draws as usize
    }

    fn add_result(&mut self, result: i8) {
        match result {
            r if r > 0 => self.wins += 1,
            r if r < 0 => self.losses += 1,
            _ => self.draws += 1,
        }
    }

    fn decisive_count(self) -> usize {
        self.wins as usize + self.losses as usize
    }

    fn decisive_positives_negatives(self) -> (f64, f64) {
        (f64::from(self.wins), f64::from(self.losses))
    }
}

#[derive(Default)]
struct ScoreWinrateObservedCounts {
    observed: usize,
    used: usize,
    decisive: usize,
    draws: usize,
    filtered: usize,
}

const SCORE_WINRATE_SIGMOID_SCALE_MIN: i32 = 50;
const SCORE_WINRATE_SIGMOID_SCALE_MAX: i32 = 20_000;

pub fn analyze_score_winrate_from_teacher(
    config: &ScoreWinrateAnalysisConfig<'_>,
) -> Result<ScoreWinrateAnalysisReport, TeacherBatchError> {
    if config.fit_positions == 0 {
        return Err(TeacherBatchError::invalid_input("--fit-positions must be > 0"));
    }
    if config.eval_positions == 0 {
        return Err(TeacherBatchError::invalid_input("--analyze-positions must be > 0"));
    }
    if config.bin_size == 0 {
        return Err(TeacherBatchError::invalid_input("--bin-size must be > 0"));
    }

    let total_limit = config
        .fit_positions
        .checked_add(config.eval_positions)
        .ok_or_else(|| TeacherBatchError::invalid_input("--fit-positions + --analyze-positions overflowed usize"))?;
    let data_files_owned = expand_teacher(config.teacher).map_err(TeacherBatchError::invalid_input)?;
    let data_files_ref: Vec<&str> = data_files_owned.iter().map(String::as_str).collect();
    let format = infer_data_format(&data_files_ref).map_err(TeacherBatchError::invalid_input)?;

    let mut fit_bins = vec![ScoreWinrateOutcomeBin::default(); usize::from(u16::MAX) + 1];
    let mut eval_bins = vec![ScoreWinrateOutcomeBin::default(); usize::from(u16::MAX) + 1];
    let mut fit_counts = ScoreWinrateObservedCounts::default();
    let mut eval_counts = ScoreWinrateObservedCounts::default();
    let mut observe = |chunk: &[PackedSfenValue]| {
        for pos in chunk {
            if fit_counts.observed < config.fit_positions {
                observe_score_winrate_position(pos, config.score_drop_abs, &mut fit_bins, &mut fit_counts);
            } else if eval_counts.observed < config.eval_positions {
                observe_score_winrate_position(pos, config.score_drop_abs, &mut eval_bins, &mut eval_counts);
            } else {
                return true;
            }
        }
        fit_counts.observed >= config.fit_positions && eval_counts.observed >= config.eval_positions
    };

    match format {
        DataFormat::Hcpe => {
            let loader = HcpeDataLoader::new_concat_multiple(
                &data_files_ref,
                config.buffer_mb,
                (|_| true) as fn(&PackedSfenValue) -> bool,
            )
            .with_buffer_records(total_limit.min(65_536).max(1))
            .with_loader_threads(config.loader_threads)
            .with_single_epoch(true);
            scan_packed_teacher_prefix(&loader, total_limit, &mut observe);
        }
        DataFormat::Hcpe3 => {
            let loader = Hcpe3DataLoader::new_concat_multiple(&data_files_ref, config.buffer_mb, |_| true)
                .with_buffer_records(total_limit.min(65_536).max(1))
                .with_single_epoch(true);
            scan_packed_teacher_prefix(&loader, total_limit, &mut observe);
        }
        DataFormat::Pack => {
            let loader = ShogiPackLoader::new_concat_multiple(&data_files_ref, config.buffer_mb, |_| true)
                .with_buffer_records(total_limit.min(65_536).max(1))
                .with_single_epoch(true);
            scan_packed_teacher_prefix(&loader, total_limit, &mut observe);
        }
        DataFormat::Psv => {
            let loader = DirectSequentialDataLoader::new(&data_files_ref).with_single_epoch(true);
            scan_packed_teacher_prefix(&loader, total_limit, &mut observe);
        }
    }

    if fit_counts.used == 0 {
        return Err(TeacherBatchError::invalid_input(
            "teacher did not yield usable fit positions; lower --fit-positions or --score-drop-abs",
        ));
    }
    if eval_counts.used == 0 {
        return Err(TeacherBatchError::invalid_input(
            "teacher did not yield usable held-out analysis positions; lower --fit-positions/--analyze-positions or --score-drop-abs",
        ));
    }

    let (sigmoid_scale, _, sigmoid_fitted) = fit_sigmoid_target_scale(&fit_bins).unwrap_or((600.0, 0.0, false));

    let sigmoid_fit = score_winrate_metrics(&fit_bins, |score| sigmoid_score_probability(score, sigmoid_scale))
        .ok_or_else(|| TeacherBatchError::invalid_input("fit set has no usable score/result samples"))?;
    let sigmoid_eval = score_winrate_metrics(&eval_bins, |score| sigmoid_score_probability(score, sigmoid_scale))
        .ok_or_else(|| TeacherBatchError::invalid_input("held-out set has no usable score/result samples"))?;
    let bins = score_winrate_bin_reports(&eval_bins, config.bin_size, sigmoid_scale);

    Ok(ScoreWinrateAnalysisReport {
        sigmoid_scale,
        sigmoid_fitted,
        sigmoid_fit,
        sigmoid_eval,
        requested_fit_positions: config.fit_positions,
        observed_fit_positions: fit_counts.observed,
        used_fit_positions: fit_counts.used,
        decisive_fit_positions: fit_counts.decisive,
        drawn_fit_positions: fit_counts.draws,
        filtered_fit_positions: fit_counts.filtered,
        requested_eval_positions: config.eval_positions,
        observed_eval_positions: eval_counts.observed,
        used_eval_positions: eval_counts.used,
        decisive_eval_positions: eval_counts.decisive,
        drawn_eval_positions: eval_counts.draws,
        filtered_eval_positions: eval_counts.filtered,
        bin_size: config.bin_size,
        bins,
    })
}

fn observe_score_winrate_position(
    pos: &PackedSfenValue,
    score_drop_abs: Option<u16>,
    bins: &mut [ScoreWinrateOutcomeBin],
    counts: &mut ScoreWinrateObservedCounts,
) {
    counts.observed += 1;
    if let Some(cap) = score_drop_abs {
        if pos.score().unsigned_abs() >= cap {
            counts.filtered += 1;
            return;
        }
    }
    let score = pos.score();
    let result = pos.game_result();
    let bin = &mut bins[(i32::from(score) - i32::from(i16::MIN)) as usize];
    bin.add_result(result);
    counts.used += 1;
    if result == 0 {
        counts.draws += 1;
    } else {
        counts.decisive += 1;
    }
}

fn scan_packed_teacher_prefix<D, F>(loader: &D, limit: usize, f: &mut F)
where
    D: DataLoader<PackedSfenValue>,
    F: FnMut(&[PackedSfenValue]) -> bool,
{
    if limit == 0 {
        return;
    }
    loader.map_chunks(0, |chunk| f(chunk));
}

fn fit_sigmoid_target_scale(bins: &[ScoreWinrateOutcomeBin]) -> Option<(f32, f64, bool)> {
    let mut samples = Vec::new();
    let mut fitted_positions = 0usize;
    let mut total_pos = 0.0f64;
    let mut total_neg = 0.0f64;
    for (idx, bin) in bins.iter().enumerate() {
        let count = bin.decisive_count();
        if count == 0 {
            continue;
        }
        let score = (idx as i32 + i32::from(i16::MIN)) as f32;
        let (positives, negatives) = bin.decisive_positives_negatives();
        samples.push((score, positives, negatives));
        fitted_positions += count;
        total_pos += positives;
        total_neg += negatives;
    }
    if fitted_positions == 0 || total_pos <= 0.0 || total_neg <= 0.0 {
        return None;
    }

    let mut best = 600.0f32;
    let mut best_loss = sigmoid_target_bce_loss(&samples, best);

    for scale in (SCORE_WINRATE_SIGMOID_SCALE_MIN..=SCORE_WINRATE_SIGMOID_SCALE_MAX).step_by(10) {
        let scale = scale as f32;
        let loss = sigmoid_target_bce_loss(&samples, scale);
        if loss < best_loss {
            best = scale;
            best_loss = loss;
        }
    }

    for step in [5i32, 2, 1] {
        let span = step * 10;
        let scale_min = ((best as i32) - span).max(SCORE_WINRATE_SIGMOID_SCALE_MIN);
        let scale_max = ((best as i32) + span).min(SCORE_WINRATE_SIGMOID_SCALE_MAX);
        let mut scale = scale_min;
        while scale <= scale_max {
            let candidate = scale as f32;
            let loss = sigmoid_target_bce_loss(&samples, candidate);
            if loss < best_loss {
                best = candidate;
                best_loss = loss;
            }
            scale += step;
        }
    }

    let total = total_pos + total_neg;
    Some((best, best_loss / total, true))
}

fn sigmoid_target_bce_loss(samples: &[(f32, f64, f64)], scale: f32) -> f64 {
    let mut loss = 0.0f64;
    for &(score, positives, negatives) in samples {
        let p = f64::from(sigmoid_score_probability(score, scale)).clamp(1.0e-6, 1.0 - 1.0e-6);
        loss -= positives * p.ln() + negatives * (1.0 - p).ln();
    }
    loss
}

fn sigmoid_score_probability(score: f32, scale: f32) -> f32 {
    logistic_f64(f64::from(score) / f64::from(scale.max(f32::MIN_POSITIVE))) as f32
}

fn logistic_f64(x: f64) -> f64 {
    if x >= 0.0 {
        let z = (-x).exp();
        1.0 / (1.0 + z)
    } else {
        let z = x.exp();
        z / (1.0 + z)
    }
}

fn score_winrate_metrics<F>(bins: &[ScoreWinrateOutcomeBin], mut probability: F) -> Option<ScoreWinrateModelMetrics>
where
    F: FnMut(f32) -> f32,
{
    let mut total = 0usize;
    let mut bce = 0.0f64;
    let mut brier = 0.0f64;
    for (idx, bin) in bins.iter().enumerate() {
        let count = bin.decisive_count();
        if count == 0 {
            continue;
        }
        let score = (idx as i32 + i32::from(i16::MIN)) as f32;
        let p = f64::from(probability(score)).clamp(1.0e-6, 1.0 - 1.0e-6);
        let (positives, negatives) = bin.decisive_positives_negatives();
        bce -= positives * p.ln() + negatives * (1.0 - p).ln();
        brier += f64::from(bin.wins) * (1.0 - p).powi(2);
        brier += f64::from(bin.losses) * p.powi(2);
        total += count;
    }

    (total > 0).then_some(ScoreWinrateModelMetrics { bce: bce / total as f64, brier: brier / total as f64 })
}

#[derive(Default)]
struct ScoreWinrateDisplayBin {
    outcome: ScoreWinrateOutcomeBin,
    sigmoid_sum: f64,
}

fn score_winrate_bin_reports(
    exact_bins: &[ScoreWinrateOutcomeBin],
    bin_size: u16,
    sigmoid_scale: f32,
) -> Vec<ScoreWinrateBinReport> {
    let mut grouped: BTreeMap<i32, ScoreWinrateDisplayBin> = BTreeMap::new();
    for (idx, bin) in exact_bins.iter().enumerate() {
        let count = bin.count();
        if count == 0 {
            continue;
        }
        let score = (idx as i32 + i32::from(i16::MIN)) as i16;
        let lower = score_bin_lower(score, bin_size);
        let entry = grouped.entry(lower).or_default();
        entry.outcome.wins += bin.wins;
        entry.outcome.losses += bin.losses;
        entry.outcome.draws += bin.draws;
        entry.sigmoid_sum += f64::from(sigmoid_score_probability(score as f32, sigmoid_scale)) * count as f64;
    }

    grouped
        .into_iter()
        .filter_map(|(score_min, bin)| {
            let total_count = bin.outcome.count();
            if total_count == 0 {
                return None;
            }
            let decisive_count = bin.outcome.decisive_count();
            let empirical =
                if decisive_count == 0 { f64::NAN } else { f64::from(bin.outcome.wins) / decisive_count as f64 };
            Some(ScoreWinrateBinReport {
                score_min,
                score_max: score_min + i32::from(bin_size) - 1,
                count: total_count,
                wins: bin.outcome.wins as usize,
                losses: bin.outcome.losses as usize,
                draws: bin.outcome.draws as usize,
                empirical,
                sigmoid: bin.sigmoid_sum / total_count as f64,
            })
        })
        .collect()
}

fn score_bin_lower(score: i16, bin_size: u16) -> i32 {
    let bin_size = i32::from(bin_size);
    i32::from(score).div_euclid(bin_size) * bin_size
}

pub fn load_halfkp_teacher_fast_batch(
    config: &HalfkpTeacherBatchConfig<'_>,
) -> Result<HalfkpTeacherBatch, TeacherBatchError> {
    let mut loaded = None;
    for_each_halfkp_teacher_fast_batch(config, 1, |batch| {
        loaded = Some(batch);
        Ok::<(), TeacherBatchError>(())
    })?;

    loaded.ok_or_else(|| {
        TeacherBatchError::invalid_input(format!(
            "teacher did not yield complete batch index {} of {} positions; use a smaller --batch-size or batch-index",
            config.batch_index, config.batch_size
        ))
    })
}

pub fn for_each_halfkp_teacher_fast_batch<F, E>(
    config: &HalfkpTeacherBatchConfig<'_>,
    batch_count: usize,
    visitor: F,
) -> Result<usize, TeacherBatchError>
where
    F: FnMut(HalfkpTeacherBatch) -> Result<(), E>,
    E: fmt::Display,
{
    validate_config(config)?;
    if batch_count == 0 {
        return Ok(0);
    }

    let data_files_owned = expand_teacher(config.teacher).map_err(TeacherBatchError::invalid_input)?;
    let data_files_ref: Vec<&str> = data_files_owned.iter().map(String::as_str).collect();
    let format = infer_data_format(&data_files_ref).map_err(TeacherBatchError::invalid_input)?;

    match format {
        DataFormat::Hcpe => {
            let mut loader = HcpeDataLoader::new_concat_multiple(
                &data_files_ref,
                config.buffer_mb,
                (|_| true) as fn(&PackedSfenValue) -> bool,
            )
            .with_buffer_records(config.batch_size)
            .with_loader_threads(config.loader_threads)
            .with_single_epoch(false);
            if let Some(pos) = config.dataloader_resume_pos {
                if pos.plies != 0 {
                    return Err(TeacherBatchError::invalid_input(format!(
                        "HCPE dataloader resume position must have plies=0, got {}",
                        pos.plies
                    )));
                }
            }
            let total_bytes = total_hcpe_teacher_bytes(&data_files_owned)?;
            let (loader_start_position, base_byte_offset) = if let Some(pos) = config.dataloader_resume_pos {
                if config.teacher_shuffle_buffer_batches > 0 {
                    let record_index =
                        fixed_record_resume_start_position("HCPE", pos, crate::value::loader::hcpe::HCPE_RECORD_SIZE)?;
                    (record_index, pos.byte_offset % total_bytes)
                } else {
                    loader = loader.with_exact_resume_offset(pos.byte_offset);
                    (0, pos.byte_offset % total_bytes)
                }
            } else {
                let consumed_records = checked_batch_start_position("HCPE", config.batch_index, config.batch_size)?;
                let base_byte_offset = (consumed_records as u64)
                    .checked_mul(crate::value::loader::hcpe::HCPE_RECORD_SIZE as u64)
                    .ok_or_else(|| {
                        TeacherBatchError::invalid_input(format!(
                            "HCPE dataloader resume byte offset overflow: consumed_records={consumed_records}"
                        ))
                    })?;
                (config.batch_index, base_byte_offset % total_bytes)
            };
            visit_halfkp_batches(
                loader,
                format,
                config,
                batch_count,
                loader_start_position,
                move |visited_batches| {
                    hcpe_dataloader_pos_after_batch(base_byte_offset, total_bytes, config.batch_size, visited_batches)
                },
                visitor,
            )
        }
        DataFormat::Hcpe3 => {
            let mut loader = Hcpe3DataLoader::new_concat_multiple(&data_files_ref, config.buffer_mb, |_| true)
                .with_buffer_records(config.batch_size)
                .with_single_epoch(false);
            let offset_handle = loader.consumed_offset_handle();
            let plies_handle = loader.consumed_plies_handle();
            let loader_start_position = if let Some(pos) = config.dataloader_resume_pos {
                loader = loader.with_exact_resume_offset(pos.byte_offset, pos.plies);
                0
            } else {
                checked_batch_start_position("HCPE3", config.batch_index, config.batch_size)?
            };
            visit_halfkp_batches(
                loader,
                format,
                config,
                batch_count,
                loader_start_position,
                |_| {
                    Some(TeacherDataloaderPos {
                        byte_offset: offset_handle.load(Ordering::Acquire),
                        plies: plies_handle.load(Ordering::Acquire),
                    })
                },
                visitor,
            )
        }
        DataFormat::Pack => {
            let mut loader = ShogiPackLoader::new_concat_multiple(&data_files_ref, config.buffer_mb, |_| true)
                .with_buffer_records(config.batch_size)
                .with_single_epoch(false);
            let offset_handle = loader.consumed_offset_handle();
            let plies_handle = loader.consumed_plies_handle();
            let loader_start_position = if let Some(pos) = config.dataloader_resume_pos {
                loader = loader.with_exact_resume_offset(pos.byte_offset, pos.plies);
                0
            } else {
                checked_batch_start_position("Pack", config.batch_index, config.batch_size)?
            };
            visit_halfkp_batches(
                loader,
                format,
                config,
                batch_count,
                loader_start_position,
                |_| {
                    Some(TeacherDataloaderPos {
                        byte_offset: offset_handle.load(Ordering::Acquire),
                        plies: plies_handle.load(Ordering::Acquire),
                    })
                },
                visitor,
            )
        }
        DataFormat::Psv => {
            let loader = DirectSequentialDataLoader::new(&data_files_ref).with_single_epoch(false);
            let record_size = std::mem::size_of::<PackedSfenValue>();
            let total_records = total_fixed_record_teacher_records("PSV", &data_files_owned, record_size)?;
            let (loader_start_position, base_record_index) = match config.dataloader_resume_pos {
                Some(pos) => {
                    let record_index = fixed_record_resume_start_position("PSV", pos, record_size)?;
                    (record_index, (record_index as u64) % total_records)
                }
                None => {
                    let record_index = checked_batch_start_position("PSV", config.batch_index, config.batch_size)?;
                    (record_index, (record_index as u64) % total_records)
                }
            };
            visit_halfkp_batches(
                loader,
                format,
                config,
                batch_count,
                loader_start_position,
                move |visited_batches| {
                    fixed_record_dataloader_pos_after_batch(
                        base_record_index,
                        total_records,
                        record_size,
                        config.batch_size,
                        visited_batches,
                    )
                },
                visitor,
            )
        }
    }
}

pub fn for_each_kp_teacher_fast_batch<F, E>(
    config: &KpTeacherBatchConfig<'_>,
    batch_count: usize,
    visitor: F,
) -> Result<usize, TeacherBatchError>
where
    F: FnMut(KpTeacherBatch) -> Result<(), E>,
    E: fmt::Display,
{
    validate_kp_config(config)?;
    if batch_count == 0 {
        return Ok(0);
    }

    let data_files_owned = expand_teacher(config.teacher).map_err(TeacherBatchError::invalid_input)?;
    let data_files_ref: Vec<&str> = data_files_owned.iter().map(String::as_str).collect();
    let format = infer_data_format(&data_files_ref).map_err(TeacherBatchError::invalid_input)?;

    match format {
        DataFormat::Hcpe => {
            let mut loader = HcpeDataLoader::new_concat_multiple(
                &data_files_ref,
                config.buffer_mb,
                (|_| true) as fn(&PackedSfenValue) -> bool,
            )
            .with_buffer_records(config.batch_size)
            .with_loader_threads(config.loader_threads)
            .with_single_epoch(false);
            if let Some(pos) = config.dataloader_resume_pos {
                if pos.plies != 0 {
                    return Err(TeacherBatchError::invalid_input(format!(
                        "HCPE dataloader resume position must have plies=0, got {}",
                        pos.plies
                    )));
                }
            }
            let total_bytes = total_hcpe_teacher_bytes(&data_files_owned)?;
            let (loader_start_position, base_byte_offset) = if let Some(pos) = config.dataloader_resume_pos {
                if config.teacher_shuffle_buffer_batches > 0 {
                    let record_index =
                        fixed_record_resume_start_position("HCPE", pos, crate::value::loader::hcpe::HCPE_RECORD_SIZE)?;
                    (record_index, pos.byte_offset % total_bytes)
                } else {
                    loader = loader.with_exact_resume_offset(pos.byte_offset);
                    (0, pos.byte_offset % total_bytes)
                }
            } else {
                let consumed_records = checked_batch_start_position("HCPE", config.batch_index, config.batch_size)?;
                let base_byte_offset = (consumed_records as u64)
                    .checked_mul(crate::value::loader::hcpe::HCPE_RECORD_SIZE as u64)
                    .ok_or_else(|| {
                        TeacherBatchError::invalid_input(format!(
                            "HCPE dataloader resume byte offset overflow: consumed_records={consumed_records}"
                        ))
                    })?;
                (config.batch_index, base_byte_offset % total_bytes)
            };
            visit_kp_batches(
                loader,
                format,
                config,
                batch_count,
                loader_start_position,
                move |visited_batches| {
                    hcpe_dataloader_pos_after_batch(base_byte_offset, total_bytes, config.batch_size, visited_batches)
                },
                visitor,
            )
        }
        DataFormat::Hcpe3 => {
            let mut loader = Hcpe3DataLoader::new_concat_multiple(&data_files_ref, config.buffer_mb, |_| true)
                .with_buffer_records(config.batch_size)
                .with_single_epoch(false);
            let offset_handle = loader.consumed_offset_handle();
            let plies_handle = loader.consumed_plies_handle();
            let loader_start_position = if let Some(pos) = config.dataloader_resume_pos {
                loader = loader.with_exact_resume_offset(pos.byte_offset, pos.plies);
                0
            } else {
                checked_batch_start_position("HCPE3", config.batch_index, config.batch_size)?
            };
            visit_kp_batches(
                loader,
                format,
                config,
                batch_count,
                loader_start_position,
                |_| {
                    Some(TeacherDataloaderPos {
                        byte_offset: offset_handle.load(Ordering::Acquire),
                        plies: plies_handle.load(Ordering::Acquire),
                    })
                },
                visitor,
            )
        }
        DataFormat::Pack => {
            let mut loader = ShogiPackLoader::new_concat_multiple(&data_files_ref, config.buffer_mb, |_| true)
                .with_buffer_records(config.batch_size)
                .with_single_epoch(false);
            let offset_handle = loader.consumed_offset_handle();
            let plies_handle = loader.consumed_plies_handle();
            let loader_start_position = if let Some(pos) = config.dataloader_resume_pos {
                loader = loader.with_exact_resume_offset(pos.byte_offset, pos.plies);
                0
            } else {
                checked_batch_start_position("Pack", config.batch_index, config.batch_size)?
            };
            visit_kp_batches(
                loader,
                format,
                config,
                batch_count,
                loader_start_position,
                |_| {
                    Some(TeacherDataloaderPos {
                        byte_offset: offset_handle.load(Ordering::Acquire),
                        plies: plies_handle.load(Ordering::Acquire),
                    })
                },
                visitor,
            )
        }
        DataFormat::Psv => {
            let loader = DirectSequentialDataLoader::new(&data_files_ref).with_single_epoch(false);
            let record_size = std::mem::size_of::<PackedSfenValue>();
            let total_records = total_fixed_record_teacher_records("PSV", &data_files_owned, record_size)?;
            let (loader_start_position, base_record_index) = match config.dataloader_resume_pos {
                Some(pos) => {
                    let record_index = fixed_record_resume_start_position("PSV", pos, record_size)?;
                    (record_index, (record_index as u64) % total_records)
                }
                None => {
                    let record_index = checked_batch_start_position("PSV", config.batch_index, config.batch_size)?;
                    (record_index, (record_index as u64) % total_records)
                }
            };
            visit_kp_batches(
                loader,
                format,
                config,
                batch_count,
                loader_start_position,
                move |visited_batches| {
                    fixed_record_dataloader_pos_after_batch(
                        base_record_index,
                        total_records,
                        record_size,
                        config.batch_size,
                        visited_batches,
                    )
                },
                visitor,
            )
        }
    }
}

pub fn for_each_kppt_teacher_fast_batch<I, F, E>(
    input_getter: I,
    input_label: &'static str,
    config: &KpptTeacherBatchConfig<'_>,
    batch_count: usize,
    visitor: F,
) -> Result<usize, TeacherBatchError>
where
    I: SparseInputType<RequiredDataType = PackedSfenValue> + Send,
    F: FnMut(KpptTeacherBatch) -> Result<(), E>,
    E: fmt::Display,
{
    validate_kppt_config(config)?;
    if batch_count == 0 {
        return Ok(0);
    }

    let data_files_owned = expand_teacher(config.teacher).map_err(TeacherBatchError::invalid_input)?;
    let data_files_ref: Vec<&str> = data_files_owned.iter().map(String::as_str).collect();
    let format = infer_data_format(&data_files_ref).map_err(TeacherBatchError::invalid_input)?;

    match format {
        DataFormat::Hcpe => {
            let mut loader = HcpeDataLoader::new_concat_multiple(
                &data_files_ref,
                config.buffer_mb,
                (|_| true) as fn(&PackedSfenValue) -> bool,
            )
            .with_buffer_records(config.batch_size)
            .with_loader_threads(config.loader_threads)
            .with_single_epoch(false);
            if let Some(pos) = config.dataloader_resume_pos {
                if pos.plies != 0 {
                    return Err(TeacherBatchError::invalid_input(format!(
                        "HCPE dataloader resume position must have plies=0, got {}",
                        pos.plies
                    )));
                }
            }
            let total_bytes = total_hcpe_teacher_bytes(&data_files_owned)?;
            let (loader_start_position, base_byte_offset) = if let Some(pos) = config.dataloader_resume_pos {
                if config.teacher_shuffle_buffer_batches > 0 {
                    let record_index =
                        fixed_record_resume_start_position("HCPE", pos, crate::value::loader::hcpe::HCPE_RECORD_SIZE)?;
                    (record_index, pos.byte_offset % total_bytes)
                } else {
                    loader = loader.with_exact_resume_offset(pos.byte_offset);
                    (0, pos.byte_offset % total_bytes)
                }
            } else {
                let consumed_records = checked_batch_start_position("HCPE", config.batch_index, config.batch_size)?;
                let base_byte_offset = (consumed_records as u64)
                    .checked_mul(crate::value::loader::hcpe::HCPE_RECORD_SIZE as u64)
                    .ok_or_else(|| {
                        TeacherBatchError::invalid_input(format!(
                            "HCPE dataloader resume byte offset overflow: consumed_records={consumed_records}"
                        ))
                    })?;
                (config.batch_index, base_byte_offset % total_bytes)
            };
            visit_kppt_batches(
                input_getter,
                input_label,
                loader,
                format,
                config,
                batch_count,
                loader_start_position,
                move |visited_batches| {
                    hcpe_dataloader_pos_after_batch(base_byte_offset, total_bytes, config.batch_size, visited_batches)
                },
                visitor,
            )
        }
        DataFormat::Hcpe3 => {
            let mut loader = Hcpe3DataLoader::new_concat_multiple(&data_files_ref, config.buffer_mb, |_| true)
                .with_buffer_records(config.batch_size)
                .with_single_epoch(false);
            let offset_handle = loader.consumed_offset_handle();
            let plies_handle = loader.consumed_plies_handle();
            let loader_start_position = if let Some(pos) = config.dataloader_resume_pos {
                loader = loader.with_exact_resume_offset(pos.byte_offset, pos.plies);
                0
            } else {
                checked_batch_start_position("HCPE3", config.batch_index, config.batch_size)?
            };
            visit_kppt_batches(
                input_getter,
                input_label,
                loader,
                format,
                config,
                batch_count,
                loader_start_position,
                |_| {
                    Some(TeacherDataloaderPos {
                        byte_offset: offset_handle.load(Ordering::Acquire),
                        plies: plies_handle.load(Ordering::Acquire),
                    })
                },
                visitor,
            )
        }
        DataFormat::Pack => {
            let mut loader = ShogiPackLoader::new_concat_multiple(&data_files_ref, config.buffer_mb, |_| true)
                .with_buffer_records(config.batch_size)
                .with_single_epoch(false);
            let offset_handle = loader.consumed_offset_handle();
            let plies_handle = loader.consumed_plies_handle();
            let loader_start_position = if let Some(pos) = config.dataloader_resume_pos {
                loader = loader.with_exact_resume_offset(pos.byte_offset, pos.plies);
                0
            } else {
                checked_batch_start_position("Pack", config.batch_index, config.batch_size)?
            };
            visit_kppt_batches(
                input_getter,
                input_label,
                loader,
                format,
                config,
                batch_count,
                loader_start_position,
                |_| {
                    Some(TeacherDataloaderPos {
                        byte_offset: offset_handle.load(Ordering::Acquire),
                        plies: plies_handle.load(Ordering::Acquire),
                    })
                },
                visitor,
            )
        }
        DataFormat::Psv => {
            let loader = DirectSequentialDataLoader::new(&data_files_ref).with_single_epoch(false);
            let record_size = std::mem::size_of::<PackedSfenValue>();
            let total_records = total_fixed_record_teacher_records("PSV", &data_files_owned, record_size)?;
            let (loader_start_position, base_record_index) = match config.dataloader_resume_pos {
                Some(pos) => {
                    let record_index = fixed_record_resume_start_position("PSV", pos, record_size)?;
                    (record_index, (record_index as u64) % total_records)
                }
                None => {
                    let record_index = checked_batch_start_position("PSV", config.batch_index, config.batch_size)?;
                    (record_index, (record_index as u64) % total_records)
                }
            };
            visit_kppt_batches(
                input_getter,
                input_label,
                loader,
                format,
                config,
                batch_count,
                loader_start_position,
                move |visited_batches| {
                    fixed_record_dataloader_pos_after_batch(
                        base_record_index,
                        total_records,
                        record_size,
                        config.batch_size,
                        visited_batches,
                    )
                },
                visitor,
            )
        }
    }
}

pub fn for_each_sfnn_halfka2_teacher_fast_batch<F, E>(
    config: &SfnnTeacherBatchConfig<'_>,
    batch_count: usize,
    visitor: F,
) -> Result<usize, TeacherBatchError>
where
    F: FnMut(SfnnTeacherBatch) -> Result<(), E>,
    E: fmt::Display,
{
    for_each_sfnn_teacher_fast_batch(ShogiHalfKa2, "halfka2", config, batch_count, visitor)
}

pub fn for_each_sfnn_teacher_fast_batch<I, F, E>(
    input_getter: I,
    input_label: &'static str,
    config: &SfnnTeacherBatchConfig<'_>,
    batch_count: usize,
    visitor: F,
) -> Result<usize, TeacherBatchError>
where
    I: SparseInputType<RequiredDataType = PackedSfenValue> + Send,
    F: FnMut(SfnnTeacherBatch) -> Result<(), E>,
    E: fmt::Display,
{
    for_each_sfnn_teacher_fast_batch_with_epoch_mode(input_getter, input_label, config, batch_count, false, false, visitor)
}

/// Like for_each_sfnn_teacher_fast_batch, but the consumer accepts packed24
/// instead of duplicate i32 sparse arrays. When batch.layout.max_active is
/// zero, use packed24. Other batches keep the standard representation.
pub fn for_each_sfnn_teacher_fast_batch_packed<I, F, E>(
    input_getter: I,
    input_label: &'static str,
    config: &SfnnTeacherBatchConfig<'_>,
    batch_count: usize,
    visitor: F,
) -> Result<usize, TeacherBatchError>
where
    I: SparseInputType<RequiredDataType = PackedSfenValue> + Send,
    F: FnMut(SfnnTeacherBatch) -> Result<(), E>,
    E: fmt::Display,
{
    for_each_sfnn_teacher_fast_batch_with_epoch_mode(input_getter, input_label, config, batch_count, false, true, visitor)
}

pub fn for_each_sfnn_teacher_fast_batch_single_epoch<I, F, E>(
    input_getter: I,
    input_label: &'static str,
    config: &SfnnTeacherBatchConfig<'_>,
    batch_count: usize,
    visitor: F,
) -> Result<usize, TeacherBatchError>
where
    I: SparseInputType<RequiredDataType = PackedSfenValue> + Send,
    F: FnMut(SfnnTeacherBatch) -> Result<(), E>,
    E: fmt::Display,
{
    for_each_sfnn_teacher_fast_batch_with_epoch_mode(input_getter, input_label, config, batch_count, true, false, visitor)
}

pub fn load_packed_sfen_memory_teacher_cache(
    config: &SfnnTeacherBatchConfig<'_>,
    record_count: usize,
) -> Result<PackedSfenMemoryTeacherCache, TeacherBatchError> {
    validate_sfnn_config(config)?;
    if record_count == 0 {
        return Err(TeacherBatchError::invalid_input("teacher memory cache record count must be > 0"));
    }

    let data_files_owned = expand_teacher(config.teacher).map_err(TeacherBatchError::invalid_input)?;
    let data_files_ref: Vec<&str> = data_files_owned.iter().map(String::as_str).collect();
    let format = infer_data_format(&data_files_ref).map_err(TeacherBatchError::invalid_input)?;
    if format != DataFormat::Psv {
        return Err(TeacherBatchError::invalid_input(format!(
            "teacher memory cache currently supports only PSV-compatible .psv/.bin teachers; got {format:?}"
        )));
    }

    let record_size = std::mem::size_of::<PackedSfenValue>();
    let total_records = total_fixed_record_teacher_records("PSV", &data_files_owned, record_size)?;
    let (loader_start_position, base_record_index) = match config.dataloader_resume_pos {
        Some(pos) => {
            let record_index = fixed_record_resume_start_position("PSV", pos, record_size)?;
            (record_index, (record_index as u64) % total_records)
        }
        None => {
            let record_index = checked_batch_start_position("PSV", config.batch_index, config.batch_size)?;
            (record_index, (record_index as u64) % total_records)
        }
    };

    let loader = DirectSequentialDataLoader::new(&data_files_ref).with_single_epoch(false);
    let mut data = Vec::<PackedSfenValue>::with_capacity(record_count);
    loader.map_chunks(loader_start_position, |chunk: &[PackedSfenValue]| {
        let remaining = record_count.saturating_sub(data.len());
        if remaining == 0 {
            return true;
        }
        let take = remaining.min(chunk.len());
        data.extend_from_slice(&chunk[..take]);
        data.len() >= record_count
    });
    if data.len() != record_count {
        return Err(TeacherBatchError::invalid_input(format!(
            "teacher memory cache loaded {} records, expected {record_count}",
            data.len()
        )));
    }
    let source = format!("memory-cache: {} records from {}", data.len(), config.teacher);
    Ok(PackedSfenMemoryTeacherCache {
        data: Arc::<[PackedSfenValue]>::from(data.into_boxed_slice()),
        source,
        base_record_index,
        total_records,
        record_size,
    })
}

pub fn for_each_sfnn_teacher_fast_batch_from_memory<I, F, E>(
    input_getter: I,
    input_label: &'static str,
    config: &SfnnTeacherBatchConfig<'_>,
    cache: PackedSfenMemoryTeacherCache,
    batch_count: usize,
    visitor: F,
) -> Result<usize, TeacherBatchError>
where
    I: SparseInputType<RequiredDataType = PackedSfenValue> + Send,
    F: FnMut(SfnnTeacherBatch) -> Result<(), E>,
    E: fmt::Display,
{
    if config.skip_in_check || config.refill_score_drop_abs.is_some() {
        return Err(TeacherBatchError::invalid_input("skip_in_check or score filtering requires streaming teachers, disable teacher_memory_cache_sbs"));
    }
    validate_sfnn_config(config)?;
    let required_records = batch_count.checked_mul(config.batch_size).ok_or_else(|| {
        TeacherBatchError::invalid_input(format!(
            "teacher memory cache required-record count overflow: batch_count={batch_count}, batch_size={}",
            config.batch_size
        ))
    })?;
    if cache.len() < required_records {
        return Err(TeacherBatchError::invalid_input(format!(
            "teacher memory cache has {} records but this trial needs {required_records}; increase --teacher-memory-cache-sbs",
            cache.len()
        )));
    }
    let loader = cache.loader(config.batch_size.saturating_mul(16).max(config.batch_size));
    visit_sfnn_batches(
        input_getter,
        input_label,
        None,
        None,
        loader,
        DataFormat::Psv,
        config,
        batch_count,
        false,
        false,
        0,
        move |visited_batches| cache.dataloader_pos_after_batch(config.batch_size, visited_batches),
        visitor,
    )
}

// The fixed-record filter emits exactly one ordered batch synchronously.
// Share its decoded boards with the compact feature builder only for that call.
// No per-record locking and no boards live in the GPU prefetch queue.
type DecodedBatch = Arc<std::sync::Mutex<CheckedBoards>>;

#[derive(Default)]
struct CheckedBoards {
    storage: Vec<ShogiBoard>,
    rows: Vec<usize>,
    next: usize,
}

impl CheckedBoards {
    // Reuse contiguous slots in a ring. Usually a batch spans two input
    // blocks. If many positions are rejected, compact just the live rows.
    fn reserve_block(&mut self, batch_size: usize, count: usize) -> usize {
        if self.storage.is_empty() {
            self.storage.resize_with(3 * batch_size, ShogiBoard::default);
            self.rows.reserve(batch_size);
        }
        if self.next + count > self.storage.len() { self.next = 0; }
        if self.rows.iter().any(|&i| i >= self.next && i < self.next + count) {
            let live: Vec<_> = self.rows.iter().map(|&i| self.storage[i].clone()).collect();
            self.next = live.len();
            for (i, board) in live.into_iter().enumerate() {
                self.storage[i] = board;
                self.rows[i] = i;
            }
        }
        let start = self.next;
        self.next += count;
        start
    }
}

// Filter before feature preparation. The consumer may stop at any batch,
// so publish the raw cursor at the last accepted record, never at read-ahead.
#[derive(Clone)]
struct CheckFilter<D> {
    inner: D,
    skip_in_check: bool,
    score_cap: Option<u16>,
    batch_size: usize,
    records: u64,
    single_epoch: bool,
    consumed: Arc<AtomicUsize>,
    decoded: Option<DecodedBatch>,
    pool: Option<Arc<rayon::ThreadPool>>,
}

impl<D: DataLoader<PackedSfenValue>> DataLoader<PackedSfenValue> for CheckFilter<D> {
    fn data_file_paths(&self) -> &[String] { self.inner.data_file_paths() }

    fn map_chunks<F: FnMut(&[PackedSfenValue]) -> bool>(&self, start: usize, mut emit: F) {
        let Some(pool) = &self.pool else { return self.inner.map_chunks(start, emit); };
        let mut kept = Vec::with_capacity(self.batch_size);
        let mut flags = Vec::new();
        let mut boards = CheckedBoards::default();
        let mut consumed = 0usize;
        let mut skipped = 0u64;
        self.inner.map_chunks(start, |chunk| {
            for block in chunk.chunks(self.batch_size) {
                let start = if self.decoded.is_some() {
                    let start = boards.reserve_block(self.batch_size, block.len());
                    let dst = &mut boards.storage[start..start + block.len()];
                    pool.install(|| block.par_iter().zip(dst.par_iter_mut()).map(|(pos, slot)| {
                        if self.score_cap.is_some_and(|c| pos.score().unsigned_abs() >= c) { return false; }
                        *slot = pos.decode();
                        !slot.in_check()
                    }).collect_into_vec(&mut flags));
                    start
                } else {
                    pool.install(|| block.par_iter().map(|pos| {
                        self.score_cap.is_none_or(|c| pos.score().unsigned_abs() < c)
                            && (!self.skip_in_check || !pos.decode().in_check())
                    }).collect_into_vec(&mut flags));
                    0
                };
                for (index, (pos, &keep)) in block.iter().zip(&flags).enumerate() {
                    consumed += 1;
                    if !keep {
                        skipped += 1;
                        if skipped >= self.records { return true; }
                        continue;
                    }
                    skipped = 0;
                    kept.push(*pos);
                    if self.decoded.is_some() { boards.rows.push(start + index); }
                    if kept.len() == self.batch_size {
                        self.consumed.store(consumed, Ordering::Release);
                        if let Some(slot) = &self.decoded {
                            std::mem::swap(&mut *slot.lock().unwrap(), &mut boards);
                        }
                        if emit(&kept) { return true; }
                        if let Some(slot) = &self.decoded {
                            std::mem::swap(&mut *slot.lock().unwrap(), &mut boards);
                            boards.rows.clear();
                        }
                        kept.clear();
                    }
                }
            }
            false
        });
        // A finite scan can end between accepted records. Keep the decoded
        // rows available until the outer batcher emits its final short batch.
        // A full buffer here means the consumer already asked us to stop.
        if self.single_epoch && !kept.is_empty() && kept.len() < self.batch_size {
            self.consumed.store(consumed, Ordering::Release);
            if let Some(slot) = &self.decoded {
                *slot.lock().unwrap() = boards;
            }
            let _ = emit(&kept);
        }
    }
}

fn check_filter<D>(inner: D, cfg: &SfnnTeacherBatchConfig<'_>, label: &'static str, records: u64, single_epoch: bool)
    -> Result<CheckFilter<D>, TeacherBatchError>
{
    let pool = if cfg.skip_in_check || cfg.refill_score_drop_abs.is_some() {
        Some(Arc::new(rayon::ThreadPoolBuilder::new().num_threads(cfg.threads.max(1))
            .thread_name(move |index| format!("bulletou-sfnn-{label}-prepare-{index}"))
            .build().map_err(|e| TeacherBatchError::invalid_input(e.to_string()))?))
    } else { None };
    let decoded = (cfg!(target_arch = "x86_64") && cfg.skip_in_check && cfg.compact_sparse
        && label.starts_with("halfkahm2_cyf") && cfg.queue_depth > 1 && !cfg.profile_prepare
        && std::env::var_os("BULLETOU_REDECODE_CHECKED").is_none()).then(DecodedBatch::default);
    Ok(CheckFilter { inner, skip_in_check: cfg.skip_in_check, score_cap: cfg.refill_score_drop_abs, batch_size: cfg.batch_size, records, single_epoch, decoded,
        consumed: Arc::new(AtomicUsize::new(0)), pool })
}

fn for_each_sfnn_teacher_fast_batch_with_epoch_mode<I, F, E>(
    input_getter: I,
    input_label: &'static str,
    config: &SfnnTeacherBatchConfig<'_>,
    batch_count: usize,
    single_epoch: bool,
    packed_only: bool,
    visitor: F,
) -> Result<usize, TeacherBatchError>
where
    I: SparseInputType<RequiredDataType = PackedSfenValue> + Send,
    F: FnMut(SfnnTeacherBatch) -> Result<(), E>,
    E: fmt::Display,
{
    validate_sfnn_config(config)?;
    if batch_count == 0 {
        return Ok(0);
    }

    let groups = crate::teacher_path::teacher_groups(config.teacher).map_err(TeacherBatchError::invalid_input)?;
    let data_files_owned: Vec<_> = groups.iter().flatten().cloned().collect();
    let data_files_ref: Vec<&str> = data_files_owned.iter().map(String::as_str).collect();
    let format = infer_data_format(&data_files_ref).map_err(TeacherBatchError::invalid_input)?;

    let check = config.skip_in_check;
    let cap = config.refill_score_drop_abs;
    let skip = check || cap.is_some();
    let accept = move |pos: &PackedSfenValue| cap.is_none_or(|c| pos.score().unsigned_abs() < c)
        && (!check || !pos.decode().in_check());
    match format {
        DataFormat::Hcpe => {
            let mut loader = HcpeDataLoader::new_concat_multiple(
                &data_files_ref,
                config.buffer_mb,
                (|_| true) as fn(&PackedSfenValue) -> bool,
            )
            .with_buffer_records(config.batch_size)
            .with_loader_threads(config.loader_threads)
            .with_single_epoch(single_epoch);
            if let Some(pos) = config.dataloader_resume_pos {
                if pos.plies != 0 {
                    return Err(TeacherBatchError::invalid_input(format!(
                        "HCPE dataloader resume position must have plies=0, got {}",
                        pos.plies
                    )));
                }
            }
            let total_bytes = total_hcpe_teacher_bytes(&data_files_owned)?;
            let (loader_start_position, base_byte_offset) = if let Some(pos) = config.dataloader_resume_pos {
                if config.teacher_shuffle_buffer_batches > 0 {
                    let record_index =
                        fixed_record_resume_start_position("HCPE", pos, crate::value::loader::hcpe::HCPE_RECORD_SIZE)?;
                    (record_index, pos.byte_offset % total_bytes)
                } else {
                    loader = loader.with_exact_resume_offset(pos.byte_offset);
                    (0, pos.byte_offset % total_bytes)
                }
            } else {
                let consumed_records = checked_batch_start_position("HCPE", config.batch_index, config.batch_size)?;
                let base_byte_offset = (consumed_records as u64)
                    .checked_mul(crate::value::loader::hcpe::HCPE_RECORD_SIZE as u64)
                    .ok_or_else(|| {
                        TeacherBatchError::invalid_input(format!(
                            "HCPE dataloader resume byte offset overflow: consumed_records={consumed_records}"
                        ))
                    })?;
                (config.batch_index, base_byte_offset % total_bytes)
            };
            let loader = check_filter(loader, config, input_label, total_bytes / crate::value::loader::hcpe::HCPE_RECORD_SIZE as u64, single_epoch)?;
            let consumed = loader.consumed.clone();
            visit_sfnn_batches(
                input_getter,
                input_label,
                loader.decoded.clone(),
                loader.pool.clone(),
                loader,
                format,
                config,
                batch_count,
                single_epoch,
                packed_only,
                loader_start_position,
                move |visited_batches| {
                    if skip {
                        hcpe_dataloader_pos_after_batch(base_byte_offset, total_bytes, consumed.load(Ordering::Acquire), 0)
                    } else {
                        hcpe_dataloader_pos_after_batch(base_byte_offset, total_bytes, config.batch_size, visited_batches)
                    }
                },
                visitor,
            )
        }
        DataFormat::Hcpe3 => {
            let mut loader = Hcpe3DataLoader::new_concat_multiple(&data_files_ref, config.buffer_mb, accept)
                .with_buffer_records(config.batch_size)
                .with_single_epoch(single_epoch);
            let offset_handle = loader.consumed_offset_handle();
            let plies_handle = loader.consumed_plies_handle();
            let loader_start_position = if let Some(pos) = config.dataloader_resume_pos {
                loader = loader.with_exact_resume_offset(pos.byte_offset, pos.plies);
                0
            } else {
                checked_batch_start_position("HCPE3", config.batch_index, config.batch_size)?
            };
            visit_sfnn_batches(
                input_getter,
                input_label,
                None,
                None,
                loader,
                format,
                config,
                batch_count,
                single_epoch,
                packed_only,
                loader_start_position,
                |_| {
                    Some(TeacherDataloaderPos {
                        byte_offset: offset_handle.load(Ordering::Acquire),
                        plies: plies_handle.load(Ordering::Acquire),
                    })
                },
                visitor,
            )
        }
        DataFormat::Pack => {
            let mut loader = ShogiPackLoader::new_concat_multiple(&data_files_ref, config.buffer_mb, accept)
                .with_buffer_records(config.batch_size)
                .with_single_epoch(single_epoch);
            let offset_handle = loader.consumed_offset_handle();
            let plies_handle = loader.consumed_plies_handle();
            let loader_start_position = if let Some(pos) = config.dataloader_resume_pos {
                loader = loader.with_exact_resume_offset(pos.byte_offset, pos.plies);
                0
            } else {
                checked_batch_start_position("Pack", config.batch_index, config.batch_size)?
            };
            visit_sfnn_batches(
                input_getter,
                input_label,
                None,
                None,
                loader,
                format,
                config,
                batch_count,
                single_epoch,
                packed_only,
                loader_start_position,
                |_| {
                    Some(TeacherDataloaderPos {
                        byte_offset: offset_handle.load(Ordering::Acquire),
                        plies: plies_handle.load(Ordering::Acquire),
                    })
                },
                visitor,
            )
        }
        DataFormat::Psv => {
            let loader = PsvStream::new(groups, single_epoch, config.teacher_shuffle_buffer_batches == 0)
                .map_err(TeacherBatchError::invalid_input)?;
            let record_size = std::mem::size_of::<PackedSfenValue>();
            let total_records = loader.records();
            let read_error = loader.error.clone();
            let (loader_start_position, base_record_index) = match config.dataloader_resume_pos {
                Some(pos) => {
                    let record_index = fixed_record_resume_start_position("PSV", pos, record_size)?;
                    (record_index, (record_index as u64) % total_records)
                }
                None => {
                    let record_index = checked_batch_start_position("PSV", config.batch_index, config.batch_size)?;
                    (record_index, (record_index as u64) % total_records)
                }
            };
            let loader = check_filter(loader, config, input_label, total_records, single_epoch)?;
            let consumed = loader.consumed.clone();
            let mut visitor = visitor;
            let result = visit_sfnn_batches(
                input_getter,
                input_label,
                loader.decoded.clone(),
                loader.pool.clone(),
                loader,
                format,
                config,
                batch_count,
                single_epoch,
                packed_only,
                loader_start_position,
                move |visited_batches| {
                    fixed_record_dataloader_pos_after_batch(
                        base_record_index,
                        total_records,
                        record_size,
                        if skip { consumed.load(Ordering::Acquire) } else { config.batch_size },
                        if skip { 0 } else { visited_batches },
                    )
                },
                |sample| {
                    if let Some(message) = read_error.get() { return Err(message.clone()); }
                    visitor(sample).map_err(|e| e.to_string())
                },
            );
            if let Some(message) = read_error.get() {
                return Err(TeacherBatchError::invalid_input(message.clone()));
            }
            result
        }
    }
}

fn checked_batch_start_position(
    label: &'static str,
    batch_index: usize,
    batch_size: usize,
) -> Result<usize, TeacherBatchError> {
    batch_index.checked_mul(batch_size).ok_or_else(|| {
        TeacherBatchError::invalid_input(format!(
            "{label} dataloader resume position overflow: batch_index={batch_index} batch_size={batch_size}"
        ))
    })
}

fn total_fixed_record_teacher_records(
    label: &'static str,
    paths: &[String],
    record_size: usize,
) -> Result<u64, TeacherBatchError> {
    if record_size == 0 {
        return Err(TeacherBatchError::invalid_input(format!("{label} record size must be > 0")));
    }
    let mut total = 0u64;
    for path in paths {
        let len = std::fs::metadata(path)
            .map_err(|err| TeacherBatchError::invalid_input(format!("failed to stat {label} teacher {path}: {err}")))?
            .len();
        if len % record_size as u64 != 0 {
            return Err(TeacherBatchError::invalid_input(format!(
                "{label} teacher file {path} has byte size {len}, not aligned to record size {record_size}"
            )));
        }
        total = total
            .checked_add(len / record_size as u64)
            .ok_or_else(|| TeacherBatchError::invalid_input(format!("{label} teacher record count overflow")))?;
    }
    if total == 0 {
        return Err(TeacherBatchError::invalid_input(format!("{label} teacher contains no records")));
    }
    Ok(total)
}

fn fixed_record_resume_start_position(
    label: &'static str,
    pos: TeacherDataloaderPos,
    record_size: usize,
) -> Result<usize, TeacherBatchError> {
    if pos.plies != 0 {
        return Err(TeacherBatchError::invalid_input(format!(
            "{label} dataloader resume position must have plies=0, got {}",
            pos.plies
        )));
    }
    if record_size == 0 {
        return Err(TeacherBatchError::invalid_input(format!("{label} record size must be > 0")));
    }
    if pos.byte_offset % record_size as u64 != 0 {
        return Err(TeacherBatchError::invalid_input(format!(
            "{label} dataloader resume byte offset {} is not aligned to record size {record_size}",
            pos.byte_offset
        )));
    }
    let record_index = (pos.byte_offset / record_size as u64) as usize;
    Ok(record_index)
}

fn fixed_record_dataloader_pos_after_batch(
    base_record_index: u64,
    total_records: u64,
    record_size: usize,
    batch_size: usize,
    visited_batches: usize,
) -> Option<TeacherDataloaderPos> {
    if total_records == 0 {
        return None;
    }
    let completed_batches = visited_batches.checked_add(1)?;
    let consumed_records = (completed_batches as u64).checked_mul(batch_size as u64)?;
    let record_index = base_record_index.checked_add(consumed_records)? % total_records;
    let byte_offset = record_index.checked_mul(record_size as u64)?;
    Some(TeacherDataloaderPos { byte_offset, plies: 0 })
}

fn total_hcpe_teacher_bytes(paths: &[String]) -> Result<u64, TeacherBatchError> {
    let mut total = 0u64;
    for path in paths {
        let len = std::fs::metadata(path)
            .map_err(|err| TeacherBatchError::invalid_input(format!("failed to stat HCPE teacher {path}: {err}")))?
            .len();
        total = total.checked_add(len).ok_or_else(|| {
            TeacherBatchError::invalid_input(format!("HCPE teacher byte size overflow while adding {path}"))
        })?;
    }
    if total == 0 {
        return Err(TeacherBatchError::invalid_input("HCPE teacher contains no bytes"));
    }
    Ok(total)
}

fn hcpe_dataloader_pos_after_batch(
    base_byte_offset: u64,
    total_bytes: u64,
    batch_size: usize,
    visited_batches: usize,
) -> Option<TeacherDataloaderPos> {
    let completed_batches = visited_batches.checked_add(1)?;
    let consumed_records = completed_batches.checked_mul(batch_size)?;
    let consumed_bytes = (consumed_records as u64).checked_mul(crate::value::loader::hcpe::HCPE_RECORD_SIZE as u64)?;
    let raw_offset = base_byte_offset.checked_add(consumed_bytes)?;
    Some(TeacherDataloaderPos { byte_offset: raw_offset % total_bytes, plies: 0 })
}

fn validate_config(config: &HalfkpTeacherBatchConfig<'_>) -> Result<(), TeacherBatchError> {
    if config.batch_size == 0 {
        return Err(TeacherBatchError::invalid_input("--batch-size must be greater than zero"));
    }
    validate_teacher_shuffle_size(config.batch_size, config.teacher_shuffle_buffer_batches)?;
    if !(0.0..=1.0).contains(&config.lambda) {
        return Err(TeacherBatchError::invalid_input("--lambda must be in [0, 1]"));
    }
    if !(config.scale.is_finite() && config.scale > 0.0) {
        return Err(TeacherBatchError::invalid_input("--scale must be finite and > 0"));
    }
    validate_wrm_target(config.win_rate_model, config.wrm_target)?;
    Ok(())
}

fn validate_kp_config(config: &KpTeacherBatchConfig<'_>) -> Result<(), TeacherBatchError> {
    if config.batch_size == 0 {
        return Err(TeacherBatchError::invalid_input("--batch-size must be greater than zero"));
    }
    validate_teacher_shuffle_size(config.batch_size, config.teacher_shuffle_buffer_batches)?;
    if !(0.0..=1.0).contains(&config.lambda) {
        return Err(TeacherBatchError::invalid_input("--lambda must be in [0, 1]"));
    }
    if !(config.scale.is_finite() && config.scale > 0.0) {
        return Err(TeacherBatchError::invalid_input("--scale must be finite and > 0"));
    }
    validate_wrm_target(config.win_rate_model, config.wrm_target)?;
    Ok(())
}

fn validate_kppt_config(config: &KpptTeacherBatchConfig<'_>) -> Result<(), TeacherBatchError> {
    if config.batch_size == 0 {
        return Err(TeacherBatchError::invalid_input("--batch-size must be greater than zero"));
    }
    validate_teacher_shuffle_size(config.batch_size, config.teacher_shuffle_buffer_batches)?;
    if !(0.0..=1.0).contains(&config.lambda) {
        return Err(TeacherBatchError::invalid_input("--lambda must be in [0, 1]"));
    }
    if !(config.scale.is_finite() && config.scale > 0.0) {
        return Err(TeacherBatchError::invalid_input("--scale must be finite and > 0"));
    }
    validate_wrm_target(config.win_rate_model, config.wrm_target)?;
    Ok(())
}

fn validate_sfnn_config(config: &SfnnTeacherBatchConfig<'_>) -> Result<(), TeacherBatchError> {
    if (config.skip_in_check || config.refill_score_drop_abs.is_some()) && config.teacher_shuffle_buffer_batches != 0 {
        return Err(TeacherBatchError::invalid_input("skip_in_check or score filtering requires teacher_shuffle_buffer_sbs=0 for exact resume"));
    }
    if (config.skip_in_check || config.refill_score_drop_abs.is_some()) && config.batch_index != 0 && config.dataloader_resume_pos.is_none() {
        return Err(TeacherBatchError::invalid_input("skip_in_check or score filtering requires a raw teacher cursor to resume"));
    }
    if config.batch_size == 0 {
        return Err(TeacherBatchError::invalid_input("--batch-size must be greater than zero"));
    }
    validate_teacher_shuffle_size(config.batch_size, config.teacher_shuffle_buffer_batches)?;
    if !(0.0..=1.0).contains(&config.lambda) {
        return Err(TeacherBatchError::invalid_input("--lambda must be in [0, 1]"));
    }
    if !(config.scale.is_finite() && config.scale > 0.0) {
        return Err(TeacherBatchError::invalid_input("--scale must be finite and > 0"));
    }
    validate_wrm_target(config.win_rate_model, config.wrm_target)?;
    Ok(())
}

fn validate_wrm_target(enabled: bool, params: WinRateModelTargetParams) -> Result<(), TeacherBatchError> {
    if enabled && (WinRateModelTargetParams::with_epsilon(params.offset, params.scaling, params.epsilon).is_none()
        || params.mate_remap.is_some_and(|r| !r.base.is_finite() || !r.scale.is_finite() || !r.decay.is_finite() || r.decay < 0.0)) {
        return Err(TeacherBatchError::invalid_input(format!(
            "WRM target parameters must be finite, scaling > 0, 0 <= epsilon < 0.5 (offset={}, scaling={}, epsilon={})",
            params.offset, params.scaling, params.epsilon
        )));
    }
    Ok(())
}

fn validate_teacher_shuffle_size(batch_size: usize, buffer_batches: usize) -> Result<(), TeacherBatchError> {
    if buffer_batches == 0 {
        return Ok(());
    }
    teacher_shuffle_window_records(batch_size, buffer_batches).ok_or_else(|| {
        TeacherBatchError::invalid_input(format!(
            "teacher shuffle buffer size overflow: batch_size={batch_size}, buffer_batches={buffer_batches}"
        ))
    })?;
    Ok(())
}

fn visit_halfkp_batches<D, P, F, E>(
    loader: D,
    format: DataFormat,
    config: &HalfkpTeacherBatchConfig<'_>,
    batch_count: usize,
    loader_start_position: usize,
    dataloader_pos: P,
    visitor: F,
) -> Result<usize, TeacherBatchError>
where
    D: DataLoader<PackedSfenValue>,
    P: FnMut(usize) -> Option<TeacherDataloaderPos> + Send,
    F: FnMut(HalfkpTeacherBatch) -> Result<(), E>,
    E: fmt::Display,
{
    if config.ft_factorize {
        visit_halfkp_batches_with_input(
            Factorised::from_parts(ShogiHalfKP, ShogiHalfKPPieceFactorizer),
            loader,
            format,
            config,
            batch_count,
            loader_start_position,
            dataloader_pos,
            visitor,
        )
    } else {
        visit_halfkp_batches_direct(loader, format, config, batch_count, loader_start_position, dataloader_pos, visitor)
    }
}

fn prepare_halfkp_direct_fast_batch(
    data: &[PackedSfenValue],
    config: &HalfkpTeacherBatchConfig<'_>,
    threads: usize,
    rayon_pool: Option<&rayon::ThreadPool>,
) -> FastBatchHost {
    let batch_size = data.len();
    let max_active = HALFKP_MAX_ACTIVE_FEATURES;
    let sparse_len = batch_size * max_active;
    let mut batch = FastBatchHost {
        layout: FastBatchLayout { batch_size, max_active, output_size: 1, hand_count_dim: 0 },
        stm: vec![-1; sparse_len],
        nstm: vec![-1; sparse_len],
        buckets: vec![0; batch_size],
        targets: vec![0.0; batch_size],
        weights: vec![0.0; batch_size],
        hand_count: None,
        progress: None,
    };

    let chunk_size = batch_size.div_ceil(threads.max(1));
    let sparse_chunk_size = max_active * chunk_size;
    let result_blend = 1.0 - config.lambda;
    let score_blend = config.lambda;
    let rscale = 1.0 / config.scale;
    let wrm_score_table = config.win_rate_model.then(|| win_rate_model_score_table(config.wrm_target));
    let fill_chunk = |data_chunk: &[PackedSfenValue],
                      stm_chunk: &mut [i32],
                      nstm_chunk: &mut [i32],
                      targets: &mut [f32],
                      weights: &mut [f32]| {
        for i in 0..data_chunk.len() {
            let pos = &data_chunk[i];
            let sparse_offset = max_active * i;
            let (stm_count, nstm_count) = fill_halfkp_feature_indices(
                pos,
                &mut stm_chunk[sparse_offset..sparse_offset + max_active],
                &mut nstm_chunk[sparse_offset..sparse_offset + max_active],
            );
            assert!(
                stm_count <= max_active && nstm_count <= max_active,
                "More inputs provided than the specified maximum!"
            );

            let mut weight = 1.0;
            if let Some(cap) = config.score_drop_abs {
                if pos.score().unsigned_abs() >= cap {
                    weight = 0.0;
                }
            }
            weights[i] = weight;

            let score = if let Some(table) = wrm_score_table.as_deref() {
                win_rate_model_score_from_table(table, pos.score())
            } else {
                1.0 / (1.0 + (-(rscale * f32::from(pos.score()))).exp())
            };
            let result = match pos.game_result() {
                r if r > 0 => 1.0,
                r if r < 0 => 0.0,
                _ => 0.5,
            };
            targets[i] = result_blend * result + score_blend * score;
        }
    };

    if let Some(pool) = rayon_pool
        && threads > 1
        && batch_size > 1
    {
        pool.install(|| {
            data.par_chunks(chunk_size)
                .zip(batch.stm.par_chunks_mut(sparse_chunk_size))
                .zip(batch.nstm.par_chunks_mut(sparse_chunk_size))
                .zip(batch.targets.par_chunks_mut(chunk_size))
                .zip(batch.weights.par_chunks_mut(chunk_size))
                .for_each(|((((data_chunk, stm_chunk), nstm_chunk), targets), weights)| {
                    fill_chunk(data_chunk, stm_chunk, nstm_chunk, targets, weights);
                });
        });
    } else {
        data.chunks(chunk_size)
            .zip(batch.stm.chunks_mut(sparse_chunk_size))
            .zip(batch.nstm.chunks_mut(sparse_chunk_size))
            .zip(batch.targets.chunks_mut(chunk_size))
            .zip(batch.weights.chunks_mut(chunk_size))
            .for_each(|((((data_chunk, stm_chunk), nstm_chunk), targets), weights)| {
                fill_chunk(data_chunk, stm_chunk, nstm_chunk, targets, weights);
            });
    }

    batch
}

fn prepare_kp_direct_fast_batch(
    data: &[PackedSfenValue],
    config: &KpTeacherBatchConfig<'_>,
    threads: usize,
    rayon_pool: Option<&rayon::ThreadPool>,
) -> FastBatchHost {
    let batch_size = data.len();
    let max_active = KP_MAX_ACTIVE;
    let sparse_len = batch_size * max_active;
    let mut batch = FastBatchHost {
        layout: FastBatchLayout { batch_size, max_active, output_size: 1, hand_count_dim: 0 },
        stm: vec![-1; sparse_len],
        nstm: vec![-1; sparse_len],
        buckets: vec![0; batch_size],
        targets: vec![0.0; batch_size],
        weights: vec![0.0; batch_size],
        hand_count: None,
        progress: None,
    };

    let chunk_size = batch_size.div_ceil(threads.max(1));
    let sparse_chunk_size = max_active * chunk_size;
    let result_blend = 1.0 - config.lambda;
    let score_blend = config.lambda;
    let rscale = 1.0 / config.scale;
    let wrm_score_table = config.win_rate_model.then(|| win_rate_model_score_table(config.wrm_target));
    let fill_chunk = |data_chunk: &[PackedSfenValue],
                      stm_chunk: &mut [i32],
                      nstm_chunk: &mut [i32],
                      targets: &mut [f32],
                      weights: &mut [f32]| {
        for i in 0..data_chunk.len() {
            let pos = &data_chunk[i];
            let sparse_offset = max_active * i;
            let (stm_count, nstm_count) = fill_kp_feature_indices(
                pos,
                &mut stm_chunk[sparse_offset..sparse_offset + max_active],
                &mut nstm_chunk[sparse_offset..sparse_offset + max_active],
            );
            assert!(
                stm_count <= max_active && nstm_count <= max_active,
                "More inputs provided than the specified maximum!"
            );

            let mut weight = 1.0;
            if let Some(cap) = config.score_drop_abs {
                if pos.score().unsigned_abs() >= cap {
                    weight = 0.0;
                }
            }
            weights[i] = weight;

            let score = if let Some(table) = wrm_score_table.as_deref() {
                win_rate_model_score_from_table(table, pos.score())
            } else {
                1.0 / (1.0 + (-(rscale * f32::from(pos.score()))).exp())
            };
            let result = match pos.game_result() {
                r if r > 0 => 1.0,
                r if r < 0 => 0.0,
                _ => 0.5,
            };
            targets[i] = result_blend * result + score_blend * score;
        }
    };

    if let Some(pool) = rayon_pool
        && threads > 1
        && batch_size > 1
    {
        pool.install(|| {
            data.par_chunks(chunk_size)
                .zip(batch.stm.par_chunks_mut(sparse_chunk_size))
                .zip(batch.nstm.par_chunks_mut(sparse_chunk_size))
                .zip(batch.targets.par_chunks_mut(chunk_size))
                .zip(batch.weights.par_chunks_mut(chunk_size))
                .for_each(|((((data_chunk, stm_chunk), nstm_chunk), targets), weights)| {
                    fill_chunk(data_chunk, stm_chunk, nstm_chunk, targets, weights);
                });
        });
    } else {
        data.chunks(chunk_size)
            .zip(batch.stm.chunks_mut(sparse_chunk_size))
            .zip(batch.nstm.chunks_mut(sparse_chunk_size))
            .zip(batch.targets.chunks_mut(chunk_size))
            .zip(batch.weights.chunks_mut(chunk_size))
            .for_each(|((((data_chunk, stm_chunk), nstm_chunk), targets), weights)| {
                fill_chunk(data_chunk, stm_chunk, nstm_chunk, targets, weights);
            });
    }

    batch
}

fn load_and_map_packed_batches<D, F>(
    loader: &D,
    start_position: usize,
    batch_size: usize,
    shuffle_buffer_batches: usize,
    shuffle_seed: u64,
    mut f: F,
) where
    D: DataLoader<PackedSfenValue>,
    F: FnMut(&[PackedSfenValue]) -> bool,
{
    if shuffle_buffer_batches > 0 {
        load_and_map_shuffled_batches_with_prefetch(
            loader.clone(),
            start_position,
            batch_size,
            shuffle_buffer_batches,
            shuffle_seed,
            f,
        );
        return;
    }

    let mut incomplete_buf = Vec::new();

    loader.map_chunks(start_position, |chunk| {
        let remainder = if !incomplete_buf.is_empty() {
            let remainder = batch_size - incomplete_buf.len();

            if chunk.len() >= remainder {
                incomplete_buf.extend_from_slice(&chunk[..remainder]);
                let should_break = f(&incomplete_buf);
                incomplete_buf.clear();

                if should_break {
                    return true;
                }
            } else {
                incomplete_buf.extend_from_slice(chunk);
            }

            remainder
        } else {
            0
        };

        if chunk.len() >= remainder {
            let chunks = chunk[remainder..chunk.len()].chunks_exact(batch_size);
            incomplete_buf.extend_from_slice(chunks.remainder());

            for batch in chunks {
                let should_break = f(batch);

                if should_break {
                    return true;
                }
            }
        }

        false
    });
}
fn visit_halfkp_batches_direct<D, P, F, E>(
    loader: D,
    format: DataFormat,
    config: &HalfkpTeacherBatchConfig<'_>,
    batch_count: usize,
    loader_start_position: usize,
    mut dataloader_pos: P,
    mut visitor: F,
) -> Result<usize, TeacherBatchError>
where
    D: DataLoader<PackedSfenValue> + Send,
    P: FnMut(usize) -> Option<TeacherDataloaderPos> + Send,
    F: FnMut(HalfkpTeacherBatch) -> Result<(), E>,
    E: fmt::Display,
{
    let threads = config.threads.max(1);
    let rayon_pool = if threads > 1 {
        Some(
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .thread_name(|index| format!("bulletou-halfkp-direct-prepare-{index}"))
                .build()
                .map_err(|err| {
                    TeacherBatchError::invalid_input(format!(
                        "failed to create HalfKP direct teacher prepare thread pool with {threads} threads: {err}"
                    ))
                })?,
        )
    } else {
        None
    };

    if config.queue_depth > 1 && !config.profile_prepare {
        let (sender, receiver) =
            mpsc::sync_channel::<Result<HalfkpTeacherBatch, TeacherBatchError>>(config.queue_depth);
        return std::thread::scope(|scope| {
            let producer = scope.spawn(move || -> Result<usize, TeacherBatchError> {
                let mut produced_batches = 0usize;
                let mut producer_error = None;
                load_and_map_packed_batches(
                    &loader,
                    loader_start_position,
                    config.batch_size,
                    config.teacher_shuffle_buffer_batches,
                    config.teacher_shuffle_seed,
                    |raw_batch| {
                    let batch_index = config.batch_index + produced_batches;
                    let batch = prepare_halfkp_direct_fast_batch(raw_batch, config, threads, rayon_pool.as_ref());
                    if let Err(err) = batch.validate() {
                        producer_error = Some(TeacherBatchError::invalid_input(err.to_string()));
                        return true;
                    }

                    let source = format!("{format:?} teacher batch {batch_index}: {}", config.teacher);
                    let dataloader_pos = dataloader_pos(produced_batches);
                    if sender.send(Ok(HalfkpTeacherBatch { batch, source, dataloader_pos })).is_err() {
                        return true;
                    }

                    produced_batches += 1;
                    produced_batches >= batch_count
                    },
                );

                if let Some(err) = producer_error {
                    let _ = sender.send(Err(err.clone()));
                    return Err(err);
                }
                if produced_batches != batch_count {
                    return Err(TeacherBatchError::invalid_input(format!(
                        "teacher did not yield {batch_count} complete batches starting at batch index {} of {} positions; use a smaller --batch-size, batch-index, or batch count",
                        config.batch_index, config.batch_size
                    )));
                }
                Ok(produced_batches)
            });

            let mut consumed_batches = 0usize;
            let mut visit_error = None;
            while consumed_batches < batch_count {
                match receiver.recv() {
                    Ok(Ok(batch)) => {
                        if let Err(err) = visitor(batch) {
                            visit_error = Some(TeacherBatchError::invalid_input(format!(
                                "teacher batch callback failed at batch {}: {err}",
                                config.batch_index + consumed_batches
                            )));
                            break;
                        }
                        consumed_batches += 1;
                    }
                    Ok(Err(err)) => {
                        visit_error = Some(err);
                        break;
                    }
                    Err(_) => break,
                }
            }
            drop(receiver);

            let producer_result = producer
                .join()
                .map_err(|_| TeacherBatchError::invalid_input("HalfKP direct teacher producer thread panicked"))?;
            if let Some(err) = visit_error {
                return Err(err);
            }
            producer_result?;
            if consumed_batches != batch_count {
                return Err(TeacherBatchError::invalid_input(format!(
                    "teacher did not deliver {batch_count} complete prepared batches starting at batch index {} of {} positions; use a smaller --batch-size, batch-index, or batch count",
                    config.batch_index, config.batch_size
                )));
            }
            Ok(consumed_batches)
        });
    }

    let mut visited_batches = 0usize;
    let mut visit_error = None;
    load_and_map_packed_batches(
        &loader,
        loader_start_position,
        config.batch_size,
        config.teacher_shuffle_buffer_batches,
        config.teacher_shuffle_seed,
        |raw_batch| {
            let batch_index = config.batch_index + visited_batches;
            let prepare_started = config.profile_prepare.then(std::time::Instant::now);
            let batch = prepare_halfkp_direct_fast_batch(raw_batch, config, threads, rayon_pool.as_ref());
            if let Some(started) = prepare_started {
                println!(
                    "  profile_teacher : batch={batch_index:<6} prepare {:>9.3} ms",
                    started.elapsed().as_secs_f64() * 1000.0
                );
            }
            if let Err(err) = batch.validate() {
                visit_error = Some(TeacherBatchError::invalid_input(err.to_string()));
                return true;
            }

            let source = format!("{format:?} teacher batch {batch_index}: {}", config.teacher);
            let dataloader_pos = dataloader_pos(visited_batches);
            if let Err(err) = visitor(HalfkpTeacherBatch { batch, source, dataloader_pos }) {
                visit_error = Some(TeacherBatchError::invalid_input(format!(
                    "teacher batch callback failed at batch {batch_index}: {err}"
                )));
                return true;
            }

            visited_batches += 1;
            visited_batches >= batch_count
        },
    );
    if let Some(err) = visit_error {
        return Err(err);
    }
    if visited_batches != batch_count {
        return Err(TeacherBatchError::invalid_input(format!(
            "teacher did not yield {batch_count} complete batches starting at batch index {} of {} positions; use a smaller --batch-size, batch-index, or batch count",
            config.batch_index, config.batch_size
        )));
    }
    Ok(visited_batches)
}

fn visit_kp_batches<D, P, F, E>(
    loader: D,
    format: DataFormat,
    config: &KpTeacherBatchConfig<'_>,
    batch_count: usize,
    loader_start_position: usize,
    mut dataloader_pos: P,
    mut visitor: F,
) -> Result<usize, TeacherBatchError>
where
    D: DataLoader<PackedSfenValue> + Send,
    P: FnMut(usize) -> Option<TeacherDataloaderPos> + Send,
    F: FnMut(KpTeacherBatch) -> Result<(), E>,
    E: fmt::Display,
{
    let threads = config.threads.max(1);
    let rayon_pool = if threads > 1 {
        Some(
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .thread_name(|index| format!("bulletou-kp-direct-prepare-{index}"))
                .build()
                .map_err(|err| {
                    TeacherBatchError::invalid_input(format!(
                        "failed to create KP direct teacher prepare thread pool with {threads} threads: {err}"
                    ))
                })?,
        )
    } else {
        None
    };

    if config.queue_depth > 1 && !config.profile_prepare {
        let (sender, receiver) = mpsc::sync_channel::<Result<KpTeacherBatch, TeacherBatchError>>(config.queue_depth);
        return std::thread::scope(|scope| {
            let producer = scope.spawn(move || -> Result<usize, TeacherBatchError> {
                let mut produced_batches = 0usize;
                let mut producer_error = None;
                load_and_map_packed_batches(
                    &loader,
                    loader_start_position,
                    config.batch_size,
                    config.teacher_shuffle_buffer_batches,
                    config.teacher_shuffle_seed,
                    |raw_batch| {
                    let batch_index = config.batch_index + produced_batches;
                    let batch = prepare_kp_direct_fast_batch(raw_batch, config, threads, rayon_pool.as_ref());
                    if let Err(err) = batch.validate() {
                        producer_error = Some(TeacherBatchError::invalid_input(err.to_string()));
                        return true;
                    }

                    let source = format!("{format:?} KP teacher batch {batch_index}: {}", config.teacher);
                    let dataloader_pos = dataloader_pos(produced_batches);
                    if sender.send(Ok(KpTeacherBatch { batch, source, dataloader_pos })).is_err() {
                        return true;
                    }

                    produced_batches += 1;
                    produced_batches >= batch_count
                    },
                );

                if let Some(err) = producer_error {
                    let _ = sender.send(Err(err.clone()));
                    return Err(err);
                }
                if produced_batches != batch_count {
                    return Err(TeacherBatchError::invalid_input(format!(
                        "teacher did not yield {batch_count} complete KP batches starting at batch index {} of {} positions; use a smaller --batch-size, batch-index, or batch count",
                        config.batch_index, config.batch_size
                    )));
                }
                Ok(produced_batches)
            });

            let mut consumed_batches = 0usize;
            let mut visit_error = None;
            while consumed_batches < batch_count {
                match receiver.recv() {
                    Ok(Ok(batch)) => {
                        if let Err(err) = visitor(batch) {
                            visit_error = Some(TeacherBatchError::invalid_input(format!(
                                "teacher batch callback failed at KP batch {}: {err}",
                                config.batch_index + consumed_batches
                            )));
                            break;
                        }
                        consumed_batches += 1;
                    }
                    Ok(Err(err)) => {
                        visit_error = Some(err);
                        break;
                    }
                    Err(_) => break,
                }
            }
            drop(receiver);

            let producer_result =
                producer.join().map_err(|_| TeacherBatchError::invalid_input("KP teacher producer thread panicked"))?;
            if let Some(err) = visit_error {
                return Err(err);
            }
            producer_result?;
            if consumed_batches != batch_count {
                return Err(TeacherBatchError::invalid_input(format!(
                    "teacher did not deliver {batch_count} complete prepared KP batches starting at batch index {} of {} positions; use a smaller --batch-size, batch-index, or batch count",
                    config.batch_index, config.batch_size
                )));
            }
            Ok(consumed_batches)
        });
    }

    let mut visited_batches = 0usize;
    let mut visit_error = None;
    load_and_map_packed_batches(
        &loader,
        loader_start_position,
        config.batch_size,
        config.teacher_shuffle_buffer_batches,
        config.teacher_shuffle_seed,
        |raw_batch| {
            let batch_index = config.batch_index + visited_batches;
            let prepare_started = config.profile_prepare.then(std::time::Instant::now);
            let batch = prepare_kp_direct_fast_batch(raw_batch, config, threads, rayon_pool.as_ref());
            if let Some(started) = prepare_started {
                println!(
                    "  profile_teacher : batch={batch_index:<6} prepare {:>9.3} ms",
                    started.elapsed().as_secs_f64() * 1000.0
                );
            }
            if let Err(err) = batch.validate() {
                visit_error = Some(TeacherBatchError::invalid_input(err.to_string()));
                return true;
            }

            let source = format!("{format:?} KP teacher batch {batch_index}: {}", config.teacher);
            let dataloader_pos = dataloader_pos(visited_batches);
            if let Err(err) = visitor(KpTeacherBatch { batch, source, dataloader_pos }) {
                visit_error = Some(TeacherBatchError::invalid_input(format!(
                    "teacher batch callback failed at KP batch {batch_index}: {err}"
                )));
                return true;
            }

            visited_batches += 1;
            visited_batches >= batch_count
        },
    );
    if let Some(err) = visit_error {
        return Err(err);
    }
    if visited_batches != batch_count {
        return Err(TeacherBatchError::invalid_input(format!(
            "teacher did not yield {batch_count} complete KP batches starting at batch index {} of {} positions; use a smaller --batch-size, batch-index, or batch count",
            config.batch_index, config.batch_size
        )));
    }
    Ok(visited_batches)
}

fn visit_halfkp_batches_with_input<I, D, P, F, E>(
    input_getter: I,
    loader: D,
    format: DataFormat,
    config: &HalfkpTeacherBatchConfig<'_>,
    batch_count: usize,
    loader_start_position: usize,
    mut dataloader_pos: P,
    mut visitor: F,
) -> Result<usize, TeacherBatchError>
where
    I: SparseInputType<RequiredDataType = PackedSfenValue> + Send,
    D: DataLoader<PackedSfenValue> + Send,
    P: FnMut(usize) -> Option<TeacherDataloaderPos> + Send,
    F: FnMut(HalfkpTeacherBatch) -> Result<(), E>,
    E: fmt::Display,
{
    let threads = config.threads.max(1);
    let rayon_pool = if threads > 1 {
        Some(
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .thread_name(|index| format!("bulletou-halfkp-prepare-{index}"))
                .build()
                .map_err(|err| {
                    TeacherBatchError::invalid_input(format!(
                        "failed to create HalfKP teacher prepare thread pool with {threads} threads: {err}"
                    ))
                })?,
        )
    } else {
        None
    };
    let dataloader = DefaultDataLoader::new(
        input_getter,
        NoOutputBuckets,
        (|_, blend| blend) as fn(&PackedSfenValue, f32) -> f32,
        None,
        false,
        config.scale,
        config.score_drop_abs,
        loader,
    )
    .with_win_rate_model_target(config.win_rate_model, config.wrm_target)
    .with_teacher_shuffle(config.teacher_shuffle_buffer_batches, config.teacher_shuffle_seed);

    if config.queue_depth > 1 && !config.profile_prepare {
        let (sender, receiver) =
            mpsc::sync_channel::<Result<HalfkpTeacherBatch, TeacherBatchError>>(config.queue_depth);
        return std::thread::scope(|scope| {
            let producer = scope.spawn(move || -> Result<usize, TeacherBatchError> {
                let mut produced_batches = 0usize;
                let mut producer_error = None;
                dataloader.load_and_map_batches_from_position(loader_start_position, config.batch_size, |batch| {
                    let batch_index = config.batch_index + produced_batches;
                    let prepared = match rayon_pool.as_ref() {
                        Some(pool) => dataloader.prepare_with_pool(batch, pool, threads, 1.0 - config.lambda),
                        None => dataloader.prepare(batch, threads, 1.0 - config.lambda),
                    };
                    let batch = FastBatchHost::from(prepared);
                    if let Err(err) = batch.validate() {
                        producer_error = Some(TeacherBatchError::invalid_input(err.to_string()));
                        return true;
                    }

                    let source = format!("{format:?} teacher batch {batch_index}: {}", config.teacher);
                    let dataloader_pos = dataloader_pos(produced_batches);
                    if sender.send(Ok(HalfkpTeacherBatch { batch, source, dataloader_pos })).is_err() {
                        return true;
                    }

                    produced_batches += 1;
                    produced_batches >= batch_count
                });

                if let Some(err) = producer_error {
                    let _ = sender.send(Err(err.clone()));
                    return Err(err);
                }
                if produced_batches != batch_count {
                    return Err(TeacherBatchError::invalid_input(format!(
                        "teacher did not yield {batch_count} complete batches starting at batch index {} of {} positions; use a smaller --batch-size, batch-index, or batch count",
                        config.batch_index, config.batch_size
                    )));
                }
                Ok(produced_batches)
            });

            let mut consumed_batches = 0usize;
            let mut visit_error = None;
            while consumed_batches < batch_count {
                match receiver.recv() {
                    Ok(Ok(batch)) => {
                        if let Err(err) = visitor(batch) {
                            visit_error = Some(TeacherBatchError::invalid_input(format!(
                                "teacher batch callback failed at batch {}: {err}",
                                config.batch_index + consumed_batches
                            )));
                            break;
                        }
                        consumed_batches += 1;
                    }
                    Ok(Err(err)) => {
                        visit_error = Some(err);
                        break;
                    }
                    Err(_) => break,
                }
            }
            drop(receiver);

            let producer_result = producer
                .join()
                .map_err(|_| TeacherBatchError::invalid_input("HalfKP teacher producer thread panicked"))?;
            if let Some(err) = visit_error {
                return Err(err);
            }
            producer_result?;
            if consumed_batches != batch_count {
                return Err(TeacherBatchError::invalid_input(format!(
                    "teacher did not deliver {batch_count} complete prepared batches starting at batch index {} of {} positions; use a smaller --batch-size, batch-index, or batch count",
                    config.batch_index, config.batch_size
                )));
            }
            Ok(consumed_batches)
        });
    }

    let mut visited_batches = 0usize;
    let mut visit_error = None;
    dataloader.load_and_map_batches_from_position(loader_start_position, config.batch_size, |batch| {
        let batch_index = config.batch_index + visited_batches;
        let prepare_started = config.profile_prepare.then(std::time::Instant::now);
        let prepared = match rayon_pool.as_ref() {
            Some(pool) => dataloader.prepare_with_pool(batch, pool, threads, 1.0 - config.lambda),
            None => dataloader.prepare(batch, threads, 1.0 - config.lambda),
        };
        if let Some(started) = prepare_started {
            println!(
                "  profile_teacher : batch={batch_index:<6} prepare {:>9.3} ms",
                started.elapsed().as_secs_f64() * 1000.0
            );
        }
        let batch = FastBatchHost::from(prepared);
        if let Err(err) = batch.validate() {
            visit_error = Some(TeacherBatchError::invalid_input(err.to_string()));
            return true;
        }

        let source = format!("{format:?} teacher batch {batch_index}: {}", config.teacher);
        let dataloader_pos = dataloader_pos(visited_batches);
        if let Err(err) = visitor(HalfkpTeacherBatch { batch, source, dataloader_pos }) {
            visit_error = Some(TeacherBatchError::invalid_input(format!(
                "teacher batch callback failed at batch {batch_index}: {err}"
            )));
            return true;
        }

        visited_batches += 1;
        visited_batches >= batch_count
    });

    if let Some(err) = visit_error {
        return Err(err);
    }
    if visited_batches != batch_count {
        return Err(TeacherBatchError::invalid_input(format!(
            "teacher did not yield {batch_count} complete batches starting at batch index {} of {} positions; use a smaller --batch-size, batch-index, or batch count",
            config.batch_index, config.batch_size
        )));
    }

    Ok(visited_batches)
}

fn visit_kppt_batches<I, D, P, F, E>(
    input_getter: I,
    input_label: &'static str,
    loader: D,
    format: DataFormat,
    config: &KpptTeacherBatchConfig<'_>,
    batch_count: usize,
    loader_start_position: usize,
    mut dataloader_pos: P,
    mut visitor: F,
) -> Result<usize, TeacherBatchError>
where
    I: SparseInputType<RequiredDataType = PackedSfenValue> + Send,
    D: DataLoader<PackedSfenValue> + Send,
    P: FnMut(usize) -> Option<TeacherDataloaderPos> + Send,
    F: FnMut(KpptTeacherBatch) -> Result<(), E>,
    E: fmt::Display,
{
    let threads = config.threads.max(1);
    let rayon_pool = if threads > 1 {
        Some(
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .thread_name(move |index| format!("bulletou-kppt-{input_label}-prepare-{index}"))
                .build()
                .map_err(|err| {
                    TeacherBatchError::invalid_input(format!(
                        "failed to create KPPT {input_label} teacher prepare thread pool with {threads} threads: {err}"
                    ))
                })?,
        )
    } else {
        None
    };
    let dataloader = DefaultDataLoader::new(
        input_getter,
        NoOutputBuckets,
        (|_, blend| blend) as fn(&PackedSfenValue, f32) -> f32,
        None,
        false,
        config.scale,
        config.score_drop_abs,
        loader,
    )
    .with_win_rate_model_target(config.win_rate_model, config.wrm_target)
    .with_teacher_shuffle(config.teacher_shuffle_buffer_batches, config.teacher_shuffle_seed);

    if config.queue_depth > 1 && !config.profile_prepare {
        let (sender, receiver) = mpsc::sync_channel::<Result<KpptTeacherBatch, TeacherBatchError>>(config.queue_depth);
        return std::thread::scope(|scope| {
            let producer = scope.spawn(move || -> Result<usize, TeacherBatchError> {
                let mut produced_batches = 0usize;
                let mut producer_error = None;
                dataloader.load_and_map_batches_from_position(loader_start_position, config.batch_size, |batch| {
                    let batch_index = config.batch_index + produced_batches;
                    let prepared = match rayon_pool.as_ref() {
                        Some(pool) => dataloader.prepare_with_pool(batch, pool, threads, 1.0 - config.lambda),
                        None => dataloader.prepare(batch, threads, 1.0 - config.lambda),
                    };
                    let batch = FastBatchHost::from(prepared);
                    if let Err(err) = batch.validate() {
                        producer_error = Some(TeacherBatchError::invalid_input(err.to_string()));
                        return true;
                    }

                    let source = format!("{format:?} KPPT/{input_label} teacher batch {batch_index}: {}", config.teacher);
                    let dataloader_pos = dataloader_pos(produced_batches);
                    if sender.send(Ok(KpptTeacherBatch { batch, source, dataloader_pos })).is_err() {
                        return true;
                    }

                    produced_batches += 1;
                    produced_batches >= batch_count
                });

                if let Some(err) = producer_error {
                    let _ = sender.send(Err(err.clone()));
                    return Err(err);
                }
                if produced_batches != batch_count {
                    return Err(TeacherBatchError::invalid_input(format!(
                        "KPPT/{input_label} teacher did not yield {batch_count} complete batches starting at batch index {} of {} positions; use a smaller --batch-size, batch-index, or batch count",
                        config.batch_index, config.batch_size
                    )));
                }
                Ok(produced_batches)
            });

            let mut consumed_batches = 0usize;
            let mut visit_error = None;
            while consumed_batches < batch_count {
                match receiver.recv() {
                    Ok(Ok(batch)) => {
                        if let Err(err) = visitor(batch) {
                            visit_error = Some(TeacherBatchError::invalid_input(format!(
                                "KPPT/{input_label} teacher batch callback failed at batch {}: {err}",
                                config.batch_index + consumed_batches
                            )));
                            break;
                        }
                        consumed_batches += 1;
                    }
                    Ok(Err(err)) => {
                        visit_error = Some(err);
                        break;
                    }
                    Err(_) => break,
                }
            }
            drop(receiver);

            let producer_result = producer.join().map_err(|_| {
                TeacherBatchError::invalid_input(format!("KPPT/{input_label} teacher producer thread panicked"))
            })?;
            if let Some(err) = visit_error {
                return Err(err);
            }
            producer_result?;
            if consumed_batches != batch_count {
                return Err(TeacherBatchError::invalid_input(format!(
                    "KPPT/{input_label} teacher did not deliver {batch_count} complete prepared batches starting at batch index {} of {} positions; use a smaller --batch-size, batch-index, or batch count",
                    config.batch_index, config.batch_size
                )));
            }
            Ok(consumed_batches)
        });
    }

    let mut visited_batches = 0usize;
    let mut visit_error = None;
    dataloader.load_and_map_batches_from_position(loader_start_position, config.batch_size, |batch| {
        let batch_index = config.batch_index + visited_batches;
        let prepare_started = config.profile_prepare.then(std::time::Instant::now);
        let prepared = match rayon_pool.as_ref() {
            Some(pool) => dataloader.prepare_with_pool(batch, pool, threads, 1.0 - config.lambda),
            None => dataloader.prepare(batch, threads, 1.0 - config.lambda),
        };
        if let Some(started) = prepare_started {
            println!(
                "  profile_teacher : input={input_label:<3} batch={batch_index:<6} prepare {:>9.3} ms",
                started.elapsed().as_secs_f64() * 1000.0
            );
        }
        let batch = FastBatchHost::from(prepared);
        if let Err(err) = batch.validate() {
            visit_error = Some(TeacherBatchError::invalid_input(err.to_string()));
            return true;
        }

        let source = format!("{format:?} KPPT/{input_label} teacher batch {batch_index}: {}", config.teacher);
        let dataloader_pos = dataloader_pos(visited_batches);
        if let Err(err) = visitor(KpptTeacherBatch { batch, source, dataloader_pos }) {
            visit_error = Some(TeacherBatchError::invalid_input(format!(
                "KPPT/{input_label} teacher batch callback failed at batch {batch_index}: {err}"
            )));
            return true;
        }

        visited_batches += 1;
        visited_batches >= batch_count
    });

    if let Some(err) = visit_error {
        return Err(err);
    }
    if visited_batches != batch_count {
        return Err(TeacherBatchError::invalid_input(format!(
            "KPPT/{input_label} teacher did not yield {batch_count} complete batches starting at batch index {} of {} positions; use a smaller --batch-size, batch-index, or batch count",
            config.batch_index, config.batch_size
        )));
    }

    Ok(visited_batches)
}

fn visit_sfnn_batches<I, D, P, F, E>(
    input_getter: I,
    input_label: &'static str,
    decoded: Option<DecodedBatch>,
    filter_pool: Option<Arc<rayon::ThreadPool>>,
    loader: D,
    format: DataFormat,
    config: &SfnnTeacherBatchConfig<'_>,
    batch_count: usize,
    single_epoch: bool,
    packed_only: bool,
    loader_start_position: usize,
    mut dataloader_pos: P,
    mut visitor: F,
) -> Result<usize, TeacherBatchError>
where
    I: SparseInputType<RequiredDataType = PackedSfenValue> + Send,
    D: DataLoader<PackedSfenValue> + Send,
    P: FnMut(usize) -> Option<TeacherDataloaderPos> + Send,
    F: FnMut(SfnnTeacherBatch) -> Result<(), E>,
    E: fmt::Display,
{
    let threads = config.threads.max(1);
    let input_size = input_getter.num_inputs();
    let max_active = input_getter.max_active();
    // A short fixed-record batch can only be emitted at the end of a
    // finite scan. The next raw record is the first one of the next pass.
    let mut batch_cursor = move |index, actual| {
        if single_epoch && actual < config.batch_size && matches!(format, DataFormat::Psv | DataFormat::Hcpe) {
            Some(TeacherDataloaderPos { byte_offset: 0, plies: 0 })
        } else {
            dataloader_pos(index)
        }
    };
    // CheckFilter finishes its parallel work before emitting each batch.
    // Reuse those workers to avoid waking a second pool on every handoff.
    let rayon_pool = if threads <= 1 {
        None
    } else if let Some(pool) = filter_pool {
        Some(pool)
    } else {
        Some(Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .thread_name(move |index| format!("bulletou-sfnn-{input_label}-prepare-{index}"))
                .build()
                .map_err(|err| {
                    TeacherBatchError::invalid_input(format!(
                        "failed to create SFNN/{input_label} teacher prepare thread pool with {threads} threads: {err}"
                    ))
                })?,
        ))
    };
    let dataloader = DefaultDataLoader::new(
        input_getter,
        ShogiSfnnLayerStackBucket::new(config.layerstack_bucket),
        (|_, blend| blend) as fn(&PackedSfenValue, f32) -> f32,
        None,
        false,
        config.scale,
        config.score_drop_abs,
        loader,
    )
    .with_win_rate_model_target(config.win_rate_model, config.wrm_target)
    .with_teacher_shuffle(config.teacher_shuffle_buffer_batches, config.teacher_shuffle_seed);

    if config.queue_depth > 1 && !config.profile_prepare {
        let (sender, receiver) = mpsc::sync_channel::<Result<SfnnTeacherBatch, TeacherBatchError>>(config.queue_depth);
        #[cfg(target_arch = "x86_64")]
        let (sparse_tx, sparse_rx) = mpsc::sync_channel(config.queue_depth.saturating_add(1));
        #[cfg(target_arch = "x86_64")]
        let (packed_recycle_tx, packed_recycle_rx) = mpsc::sync_channel::<TransferPair>(config.queue_depth.saturating_add(1));
        return std::thread::scope(|scope| {
            let producer = scope.spawn(move || -> Result<usize, TeacherBatchError> {
                let mut produced_batches = 0usize;
                let mut producer_error = None;
                let mut producer_ready = std::time::Instant::now();
                #[cfg(target_arch = "x86_64")]
                let mut compact_bound = 96;
                #[cfg(target_arch = "x86_64")]
                let mut predicted_width = 96usize;
                let packed_only = packed_only && std::env::var_os("BULLETOU_KEEP_WIDE_SPARSE").is_none();
                dataloader.load_and_map_batches_from_position(loader_start_position, config.batch_size, |batch| {
                    let producer_load_sec = producer_ready.elapsed().as_secs_f64();
                    let batch_index = config.batch_index + produced_batches;
                    let prepare_started = std::time::Instant::now();
                    #[cfg(target_arch = "x86_64")]
                    let mut transfer = SparseTransfer { packed_only, ..Default::default() };
                    let batch = match input_label {
                        #[cfg(target_arch = "x86_64")]
                        label if config.compact_sparse && label.starts_with("halfkahm2_cyf") => {
                            let boards = decoded.as_ref().map(|slot| slot.lock().unwrap());
                            let can_pack = input_size <= (1 << 23) && sparse24_available()
                                && std::env::var_os("BULLETOU_SEPARATE_ROW_COMPACTION").is_none();
                            if can_pack && batch.len() >= 8192 && threads > 1 && max_active > 256
                                && (config.layerstack_bucket.progress_bucket_count() <= 1 || config.hard_progress_params.is_some())
                                && std::env::var_os("BULLETOU_LATE_PACK").is_none() {
                                let len = batch.len() * predicted_width * 3;
                                let (mut first, mut second) = packed_recycle_rx.try_recv().unwrap_or_default();
                                first.resize(len);
                                second.resize(len);
                                transfer.early = Some(PackedSparse24 { first, second, sparse_recycle: None,
                                    recycle: Some(packed_recycle_tx.clone()) });
                            }
                            let prepared = prepare_sfnn_fast_batch_with_compact_bound(
                                label, batch, boards.as_deref(), config, rayon_pool.as_deref(), cyf_variant_filler(label),
                                input_size, max_active, compact_bound, sparse_rx.try_recv().unwrap_or_default(),
                                can_pack.then_some(&mut transfer),
                            );
                            // Track the last batch for transfer padding but keep
                            // the high-water mark for reusable host row storage.
                            let used = if transfer.used == 0 { prepared.layout.max_active } else { transfer.used };
                            predicted_width = used.clamp(1, 256).next_multiple_of(16);
                            compact_bound = compact_bound.max(used.next_multiple_of(16).min(256));
                            prepared
                        }
                        "halfka2" => prepare_sfnn_fast_batch_from_board_features(
                            input_label,
                            batch,
                            config,
                            rayon_pool.as_deref(),
                            fill_halfka2_feature_indices_from_board,
                            input_size,
                            max_active,
                        ),
                        "halfkahm1" | "halfkahm2" => prepare_sfnn_fast_batch_from_board_features(
                            input_label, batch, config, rayon_pool.as_deref(),
                            if input_label == "halfkahm1" { fill_halfka_hm1_feature_indices_from_board }
                            else { fill_halfka_hm2_feature_indices_from_board }, input_size, max_active,
                        ),
                        "halfkahm2_cyf" | "halfkahm2_cyf_base" | "halfkahm2_cyf_ek" | "halfkahm2_cyf_threat" | "halfkahm2_cyf_threat_ek" | "halfkahm2_cyf_threat_symdedup" | "halfkahm2_cyf_threat_nee" => prepare_sfnn_fast_batch_from_board_features(
                            input_label, batch, config, rayon_pool.as_deref(),
                            cyf_variant_filler(input_label), input_size, max_active,
                        ),
                        "ka2" => prepare_sfnn_fast_batch_from_board_features(
                            input_label,
                            batch,
                            config,
                            rayon_pool.as_deref(),
                            fill_ka2_feature_indices_from_board,
                            input_size,
                            max_active,
                        ),
                        _ => {
                            let prepared = match rayon_pool.as_deref() {
                                Some(pool) => dataloader.prepare_with_pool(batch, pool, threads, 1.0 - config.lambda),
                                None => dataloader.prepare(batch, threads, 1.0 - config.lambda),
                            };
                            FastBatchHost::from(prepared)
                        }
                    };
                    #[cfg(target_arch = "x86_64")]
                    let packed24 = if config.compact_sparse && input_label.starts_with("halfkahm2_cyf")
                        && input_size <= (1 << 23) && batch.layout.max_active <= 256 {
                        transfer.early.or_else(|| maybe_pack_sparse24(
                            &batch, transfer.used, &packed_recycle_rx, &packed_recycle_tx, rayon_pool.as_deref()))
                            .map(|mut packed| {
                                if !batch.stm.is_empty() { packed.sparse_recycle = Some(sparse_tx.clone()); }
                                packed
                            })
                    } else { None };
                    #[cfg(not(target_arch = "x86_64"))]
                    let packed24 = None;
                    let producer_prepare_sec = prepare_started.elapsed().as_secs_f64();
                    if let Err(err) = batch.validate() {
                        producer_error = Some(TeacherBatchError::invalid_input(err.to_string()));
                        return true;
                    }

                    let source =
                        format!("{format:?} SFNN/{input_label} teacher batch {batch_index}: {}", config.teacher);
                    let dataloader_pos = batch_cursor(produced_batches, batch.layout.batch_size);
                    let timing = TeacherBatchTiming {
                        producer_load_sec,
                        producer_prepare_sec,
                        consumer_queue_wait_sec: 0.0,
                    };
                    if sender
                        .send(Ok(SfnnTeacherBatch { batch, packed24, source, dataloader_pos, timing }))
                        .is_err()
                    {
                        return true;
                    }

                    produced_batches += 1;
                    producer_ready = std::time::Instant::now();
                    produced_batches >= batch_count
                });

                if let Some(err) = producer_error {
                    let _ = sender.send(Err(err.clone()));
                    return Err(err);
                }
                if !single_epoch && produced_batches != batch_count {
                    return Err(TeacherBatchError::invalid_input(format!(
                        "SFNN/{input_label} teacher did not yield {batch_count} complete batches starting at batch index {} of {} positions; use a smaller --batch-size, batch-index, or batch count",
                        config.batch_index, config.batch_size
                    )));
                }
                Ok(produced_batches)
            });

            let mut consumed_batches = 0usize;
            let mut visit_error = None;
            while consumed_batches < batch_count {
                let recv_started = std::time::Instant::now();
                match receiver.recv() {
                    Ok(Ok(mut batch)) => {
                        batch.timing.consumer_queue_wait_sec = recv_started.elapsed().as_secs_f64();
                        if let Err(err) = visitor(batch) {
                            visit_error = Some(TeacherBatchError::invalid_input(format!(
                                "SFNN/{input_label} teacher batch callback failed at batch {}: {err}",
                                config.batch_index + consumed_batches
                            )));
                            break;
                        }
                        consumed_batches += 1;
                    }
                    Ok(Err(err)) => {
                        visit_error = Some(err);
                        break;
                    }
                    Err(_) => break,
                }
            }
            drop(receiver);

            let producer_result = producer.join().map_err(|_| {
                TeacherBatchError::invalid_input(format!("SFNN/{input_label} teacher producer thread panicked"))
            })?;
            if let Some(err) = visit_error {
                return Err(err);
            }
            producer_result?;
            if !single_epoch && consumed_batches != batch_count {
                return Err(TeacherBatchError::invalid_input(format!(
                    "SFNN/{input_label} teacher did not deliver {batch_count} complete prepared batches starting at batch index {} of {} positions; use a smaller --batch-size, batch-index, or batch count",
                    config.batch_index, config.batch_size
                )));
            }
            Ok(consumed_batches)
        });
    }

    let mut visited_batches = 0usize;
    let mut visit_error = None;
    let mut producer_ready = std::time::Instant::now();
    dataloader.load_and_map_batches_from_position(loader_start_position, config.batch_size, |batch| {
        let producer_load_sec = producer_ready.elapsed().as_secs_f64();
        let batch_index = config.batch_index + visited_batches;
        let prepare_started = config.profile_prepare.then(std::time::Instant::now);
        let prepare_timing_started = std::time::Instant::now();
        let batch = match input_label {
            "halfka2" => prepare_sfnn_fast_batch_from_board_features(
                input_label,
                batch,
                config,
                rayon_pool.as_deref(),
                fill_halfka2_feature_indices_from_board,
                input_size,
                max_active,
            ),
            "halfkahm1" | "halfkahm2" => prepare_sfnn_fast_batch_from_board_features(
                input_label, batch, config, rayon_pool.as_deref(),
                if input_label == "halfkahm1" { fill_halfka_hm1_feature_indices_from_board }
                else { fill_halfka_hm2_feature_indices_from_board }, input_size, max_active,
            ),
            "halfkahm2_cyf" | "halfkahm2_cyf_base" | "halfkahm2_cyf_ek" | "halfkahm2_cyf_threat" | "halfkahm2_cyf_threat_ek" | "halfkahm2_cyf_threat_symdedup" | "halfkahm2_cyf_threat_nee" => prepare_sfnn_fast_batch_from_board_features(
                input_label, batch, config, rayon_pool.as_deref(),
                cyf_variant_filler(input_label), input_size, max_active,
            ),
            "ka2" => prepare_sfnn_fast_batch_from_board_features(
                input_label,
                batch,
                config,
                rayon_pool.as_deref(),
                fill_ka2_feature_indices_from_board,
                input_size,
                max_active,
            ),
            _ => {
                let prepared = match rayon_pool.as_deref() {
                    Some(pool) => dataloader.prepare_with_pool(batch, pool, threads, 1.0 - config.lambda),
                    None => dataloader.prepare(batch, threads, 1.0 - config.lambda),
                };
                FastBatchHost::from(prepared)
            }
        };
        let producer_prepare_sec = prepare_timing_started.elapsed().as_secs_f64();
        if let Some(started) = prepare_started {
            println!(
                "  profile_teacher : batch={batch_index:<6} prepare {:>9.3} ms",
                started.elapsed().as_secs_f64() * 1000.0
            );
        }
        if let Err(err) = batch.validate() {
            visit_error = Some(TeacherBatchError::invalid_input(err.to_string()));
            return true;
        }

        let source = format!("{format:?} SFNN/{input_label} teacher batch {batch_index}: {}", config.teacher);
        let dataloader_pos = batch_cursor(visited_batches, batch.layout.batch_size);
        let timing = TeacherBatchTiming { producer_load_sec, producer_prepare_sec, consumer_queue_wait_sec: 0.0 };
        if let Err(err) = visitor(SfnnTeacherBatch { batch, packed24: None, source, dataloader_pos, timing }) {
            visit_error = Some(TeacherBatchError::invalid_input(format!(
                "SFNN/{input_label} teacher batch callback failed at batch {batch_index}: {err}"
            )));
            return true;
        }

        visited_batches += 1;
        producer_ready = std::time::Instant::now();
        visited_batches >= batch_count
    });

    if let Some(err) = visit_error {
        return Err(err);
    }
    if !single_epoch && visited_batches != batch_count {
        return Err(TeacherBatchError::invalid_input(format!(
            "SFNN/{input_label} teacher did not yield {batch_count} complete batches starting at batch index {} of {} positions; use a smaller --batch-size, batch-index, or batch count",
            config.batch_index, config.batch_size
        )));
    }

    Ok(visited_batches)
}

fn fill_cyf_variant<const T: bool, const N: bool, const E: bool>(board: &ShogiBoard, stm: &mut [i32], nstm: &mut [i32]) -> (usize, usize) {
    fill_halfkahm2_cyf_options(board, stm, nstm, T, N, E)
}
fn cyf_variant_filler(label: &str) -> fn(&ShogiBoard, &mut [i32], &mut [i32]) -> (usize, usize) {
    match label {
        "halfkahm2_cyf_base" => fill_cyf_variant::<false,false,false>,
        "halfkahm2_cyf_ek" => fill_cyf_variant::<false,false,true>,
        "halfkahm2_cyf_threat" => fill_cyf_variant::<true,false,false>,
        "halfkahm2_cyf_threat_symdedup" => |board, stm, nstm|
            crate::game::inputs::ShogiHalfKaHm2CyfOptions::full_threat(true).fill(board, stm, nstm),
        "halfkahm2_cyf_threat_ek" => fill_cyf_variant::<true,false,true>,
        "halfkahm2_cyf_threat_nee" => fill_cyf_variant::<true,true,false>,
        "halfkahm2_cyf" => fill_cyf_variant::<true,true,true>,
        _ => unreachable!("invalid CYF input label"),
    }
}

#[inline]
fn sfnn_feature_indices_valid(indices: &[i32], input_size: usize) -> bool {
    if input_size > i32::MAX as usize {
        indices.iter().all(|&idx| idx >= 0 && (idx as usize) < input_size)
    } else {
        indices.is_empty() || (indices.iter().fold(0u32, |max, &idx| max.max(idx as u32)) as usize) < input_size
    }
}

// Reduce both perspectives together. A negative index is an out-of-range
// unsigned value. The last vector may overlap its predecessor since max
// is idempotent, but never reads padding or the next position.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn feature_pair_valid_avx2(stm: &[i32], nstm: &[i32], limit: i32) -> bool {
    use std::arch::x86_64::*;
    debug_assert!(limit > 0);
    let mut largest = _mm256_setzero_si256();
    for row in [stm, nstm] {
        if row.len() < 8 {
            if !sfnn_feature_indices_valid(row, limit as usize) { return false; }
            continue;
        }
        let last = row.len() - 8;
        let mut i = 0;
        // SAFETY: each unaligned load starts at or before len - 8.
        unsafe {
            while i < last {
                largest = _mm256_max_epu32(largest, _mm256_loadu_si256(row.as_ptr().add(i).cast()));
                i += 8;
            }
            largest = _mm256_max_epu32(largest, _mm256_loadu_si256(row.as_ptr().add(last).cast()));
        }
    }
    let upper = _mm256_set1_epi32(limit - 1);
    _mm256_movemask_epi8(_mm256_cmpeq_epi32(_mm256_max_epu32(largest, upper), upper)) == -1
}

#[inline]
fn feature_pair_valid(stm: &[i32], nstm: &[i32], input_size: usize) -> bool {
    #[cfg(target_arch = "x86_64")]
    if (1..=i32::MAX as usize).contains(&input_size) && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is available and the exclusive limit fits in a positive i32.
        return unsafe { feature_pair_valid_avx2(stm, nstm, input_size as i32) };
    }
    sfnn_feature_indices_valid(stm, input_size) && sfnn_feature_indices_valid(nstm, input_size)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack_sparse24_avx2(src: &[i32], dst: &mut [u8]) {
    use std::arch::x86_64::*;
    unsafe {
        let n = src.len();
        assert!(n <= dst.len() / 3);
        if n < 8 {
            for (&v, bytes) in src.iter().zip(dst.chunks_exact_mut(3)) {
                bytes.copy_from_slice(&v.to_le_bytes()[..3]);
            }
            return;
        }
        // Drop the high byte of each index in each 128-bit lane, then join
        // the two 12-byte payloads. Store exactly 24 bytes, even at row ends.
        let mask = _mm256_broadcastsi128_si256(_mm_setr_epi8(0,1,2,4,5,6,8,9,10,12,13,14,-1,-1,-1,-1));
        let order = _mm256_setr_epi32(0,1,2,4,5,6,7,7);
        let mut pack = |i: usize| {
            let v = _mm256_loadu_si256(src.as_ptr().add(i).cast());
            let pairs = _mm256_shuffle_epi8(v, mask);
            let packed = _mm256_permutevar8x32_epi32(pairs, order);
            let ptr = dst.as_mut_ptr().add(i * 3);
            _mm_storeu_si128(ptr.cast(), _mm256_castsi256_si128(packed));
            _mm_storel_epi64(ptr.add(16).cast(), _mm256_extracti128_si256(packed, 1));
        };
        let mut i = 0;
        while i < n - 8 {
            pack(i);
            i += 8;
        }
        // Overlap the previous group with identical bytes for a partial tail.
        pack(n - 8);
    }
}

#[cfg(target_arch = "x86_64")]
fn sparse24_available() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
        && std::env::var_os("BULLETOU_SFNN2_PACK24_REFERENCE").is_none()
}

// The transfer buffer is consumed by DMA, not read back by the producer.
// Stage short runs in L1 and stream complete cache lines to avoid reading
// old destination contents into the CPU cache on a write miss.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn stream_sparse24(src: &[i32], dst: &mut [u8], stride: usize, width: usize) {
    use std::arch::x86_64::*;
    const BLOCK: usize = 16;
    assert!(width <= stride && stride <= 256 && width > 0);
    assert_eq!(src.len() % stride, 0);
    assert_eq!(src.len() / stride * width * 3, dst.len());
    // Align the destination once. Three bytes per
    // index and 43 * 3 == 1 (mod 64), so at most 63 indices precede it.
    let n = dst.len() / 3;
    // For trimmed rows the prefix and tail must fit within one row.
    // An 8-byte aligned destination makes prefix a multiple of 8, so
    // each 8-index load fits on one side of the source padding.
    let grouped = width >= 64 && width % 8 == 0 && dst.as_ptr().align_offset(8) == 0;
    if (width == stride || grouped) && n >= 128 {
        let prefix = (dst.as_ptr().align_offset(64) * 43) % 64;
        let end = prefix + (n - prefix) / 64 * 64;
        unsafe {
            pack_sparse24_avx2(&src[..prefix], &mut dst[..3 * prefix]);
            let mask = _mm256_broadcastsi128_si256(_mm_setr_epi8(
                0,1,2,4,5,6,8,9,10,12,13,14,-1,-1,-1,-1));
            let mut base = 0;
            let mut boundary = if width == stride { n } else { width };
            for i in (prefix..end).step_by(32) {
                // Four 24-byte groups occupy three complete vectors. Rotate
                // each group into place while removing the shuffle gaps.
                if i >= boundary {
                    base += stride - width;
                    boundary += width;
                }
                let group = |j: usize, order| {
                    let jump = if i + j >= boundary { stride - width } else { 0 };
                    let x = _mm256_loadu_si256(src.as_ptr().add(base + i + j + jump).cast());
                    _mm256_permutevar8x32_epi32(_mm256_shuffle_epi8(x, mask), order)
                };
                let a = group(0,  _mm256_setr_epi32(0,1,2,4,5,6,0,0));
                let b = group(8,  _mm256_setr_epi32(2,4,5,6,0,0,0,1));
                let c = group(16, _mm256_setr_epi32(5,6,0,0,0,1,2,4));
                let d = group(24, _mm256_setr_epi32(0,0,0,1,2,4,5,6));
                let out = dst.as_mut_ptr().add(i*3).cast::<__m256i>();
                _mm256_stream_si256(out, _mm256_blend_epi32::<0xc0>(a,b));
                _mm256_stream_si256(out.add(1), _mm256_blend_epi32::<0xf0>(b,c));
                _mm256_stream_si256(out.add(2), _mm256_blend_epi32::<0xfc>(c,d));
            }
            let last = src.len() - (stride - width);
            pack_sparse24_avx2(&src[last - (n - end)..last], &mut dst[3 * end..]);
            _mm_sfence();
        }
        return;
    }
    let mut temp = [0u8; BLOCK*256*3];
    unsafe {
        for (input, out) in src.chunks(stride*BLOCK).zip(dst.chunks_mut(width*3*BLOCK)) {
            let stage = &mut temp[..out.len()];
            for (row, bytes) in input.chunks_exact(stride).zip(stage.chunks_exact_mut(width*3)) {
                pack_sparse24_avx2(&row[..width], bytes);
            }
            // A worker can start at an arbitrary byte. Keep partial lines
            // on the ordinary store path, including the final short block.
            let mut i = out.as_ptr().align_offset(64).min(out.len());
            out[..i].copy_from_slice(&stage[..i]);
            while i+64 <= out.len() {
                let a = _mm256_loadu_si256(stage.as_ptr().add(i).cast());
                let b = _mm256_loadu_si256(stage.as_ptr().add(i+32).cast());
                _mm256_stream_si256(out.as_mut_ptr().add(i).cast(),a);
                _mm256_stream_si256(out.as_mut_ptr().add(i+32).cast(),b);
                i += 64;
            }
            out[i..].copy_from_slice(&stage[i..]);
        }
        // Order this worker's streaming stores before publishing the batch.
        _mm_sfence();
    }
}

#[cfg(target_arch = "x86_64")]
fn maybe_pack_sparse24(batch: &FastBatchHost, transfer_stride: usize, recycled: &mpsc::Receiver<TransferPair>,
    recycle: &mpsc::SyncSender<TransferPair>, pool: Option<&rayon::ThreadPool>) -> Option<PackedSparse24> {
    if !sparse24_available() { return None; }
    let src_width = batch.layout.max_active;
    let width = if transfer_stride == 0 { src_width } else { transfer_stride };
    if width == 0 || width > src_width { return None; }
    let len = batch.layout.batch_size.checked_mul(width)?.checked_mul(3)?;
    let (mut a, mut b) = recycled.try_recv().unwrap_or_default();
    a.resize(len);
    b.resize(len);
    // The CYF builder checks every non-padding feature against input_size;
    // the caller requires input_size <= 2^23, so signed 24-bit is lossless.
    let stream = pool.is_some() && src_width <= 256 && len >= 1024*1024;
    if stream || width < src_width {
        // Encode directly from the producer rows. The 32-bit buffers keep
        // their original stride and are immediately reusable next batch.
        let encode = |(src, dst): (&[i32], &mut [u8])| {
            if stream {
                // AVX2 was checked at entry. Each worker owns both slices.
                return unsafe { stream_sparse24(src, dst, src_width, width) };
            }
            for (row, bytes) in src.chunks_exact(src_width).zip(dst.chunks_exact_mut(width*3)) {
                unsafe { pack_sparse24_avx2(&row[..width], bytes); }
            }
        };
        if let Some(pool) = pool {
            const ROWS: usize = 256;
            pool.install(|| {
                batch.stm.par_chunks(src_width*ROWS).zip(a.par_chunks_mut(width*3*ROWS))
                    .chain(batch.nstm.par_chunks(src_width*ROWS).zip(b.par_chunks_mut(width*3*ROWS)))
                    .for_each(encode);
            });
        } else {
            encode((&batch.stm, &mut a));
            encode((&batch.nstm, &mut b));
        }
    } else if let Some(pool) = pool {
        const BLOCK: usize = 128 * 1024;
        pool.install(|| {
            batch.stm.par_chunks(BLOCK).zip(a.par_chunks_mut(BLOCK*3))
                .chain(batch.nstm.par_chunks(BLOCK).zip(b.par_chunks_mut(BLOCK*3)))
                .for_each(|(src, dst)| unsafe { pack_sparse24_avx2(src, dst) });
        });
    } else {
        unsafe { pack_sparse24_avx2(&batch.stm,&mut a); pack_sparse24_avx2(&batch.nstm,&mut b); }
    }
    Some(PackedSparse24 { sparse_recycle: None, first: a, second: b, recycle: Some(recycle.clone()) })
}

fn prepare_sfnn_fast_batch_from_board_features(
    input_label: &'static str,
    data: &[PackedSfenValue],
    config: &SfnnTeacherBatchConfig<'_>,
    pool: Option<&rayon::ThreadPool>,
    fill_features: fn(&ShogiBoard, &mut [i32], &mut [i32]) -> (usize, usize),
    input_size: usize,
    max_active: usize,
) -> FastBatchHost {
    prepare_sfnn_fast_batch_with_compact_bound(input_label, data, None, config, pool, fill_features,
        input_size, max_active, 128, Default::default(), None)
}

fn prepare_sfnn_fast_batch_with_compact_bound(
    input_label: &'static str,
    data: &[PackedSfenValue],
    decoded: Option<&CheckedBoards>,
    config: &SfnnTeacherBatchConfig<'_>,
    pool: Option<&rayon::ThreadPool>,
    fill_features: fn(&ShogiBoard, &mut [i32], &mut [i32]) -> (usize, usize),
    input_size: usize,
    max_active: usize,
    compact_bound: usize,
    (mut stm, mut nstm): (Vec<i32>, Vec<i32>),
    mut transfer: Option<&mut SparseTransfer>,
) -> FastBatchHost {
    let batch_size = data.len();
    if let Some(cache) = decoded { assert_eq!(cache.rows.len(), batch_size); }
    let full_max_active = max_active;
    let compact = config.compact_sparse && input_label.starts_with("halfkahm2_cyf") && max_active > 256;
    // A batch exceeding the provisional bound is rebuilt with a larger bound.
    let max_active = if compact { compact_bound } else { max_active };
    // Retain only the packed rows when the caller supports them. The
    // worker overwrites its scratch, so even the first batch must pad tails.
    let local = cfg!(target_arch = "x86_64") && compact && batch_size > 1
        && pool.is_some() && config.threads > 1
        && (config.layerstack_bucket.progress_bucket_count() <= 1 || config.hard_progress_params.is_some())
        && transfer.as_ref().is_some_and(|t| t.packed_only && t.early.is_some());
    let sparse_len = if local { 0 } else { max_active * batch_size };
    let reused = local || !stm.is_empty() || !nstm.is_empty();
    stm.resize(sparse_len, -1);
    nstm.resize(sparse_len, -1);
    let progress_bucket_count = config.layerstack_bucket.progress_bucket_count();
    let progress_enabled = progress_bucket_count > 1;
    let hard_progress_params = config.hard_progress_params.as_ref();
    let collect_progress_features = progress_enabled && hard_progress_params.is_none();
    let mut batch = FastBatchHost {
        layout: FastBatchLayout { batch_size, max_active, output_size: 1, hand_count_dim: 0 },
        stm,
        nstm,
        buckets: vec![0; batch_size],
        targets: vec![0.0; batch_size],
        weights: vec![0.0; batch_size],
        hand_count: None,
        progress: collect_progress_features.then(|| FastBatchProgressHost {
            base_buckets: vec![0; batch_size],
            active_indices: vec![-1; batch_size * SHOGI_SFNN_PROGRESS_MAX_ACTIVE],
            max_active: SHOGI_SFNN_PROGRESS_MAX_ACTIVE,
        }),
    };
    let threads = config.threads.max(1);
    // More tasks than workers lets Rayon balance position-dependent decode and
    // feature extraction costs, especially when workers outnumber CPU cores.
    let chunks = if threads > 1 { threads.saturating_mul(4) } else { 1 };
    // The decoded-board cache and every output slice must use the same
    // row partition. Keep the freshly generated indices hot for packing.
    let chunk_size = if transfer.as_ref().is_some_and(|t| t.early.is_some()) {
        128
    } else {
        batch_size.div_ceil(chunks).max(1)
    };
    let sparse_chunk_size = max_active * chunk_size;
    let target_blend = 1.0 - config.lambda;
    let rscale = 1.0 / config.scale;
    let layerstack_bucket = config.layerstack_bucket;
    let wrm_score_table = config.win_rate_model.then(|| win_rate_model_score_table(config.wrm_target));
    let zero_records = AtomicUsize::new(0);
    let overflow = AtomicUsize::new(0);
    let largest_row = AtomicUsize::new(0);

    let fill_chunk = |chunk_index: usize,
                      data_chunk: &[PackedSfenValue],
                      stm_chunk: &mut [i32],
                      nstm_chunk: &mut [i32],
                      buckets_chunk: &mut [i32],
                      targets_chunk: &mut [f32],
                      weights_chunk: &mut [f32],
                      mut progress_base_chunk: Option<&mut [i32]>,
                      mut progress_active_chunk: Option<&mut [i32]>| {
        let mut progress_indices = Vec::<usize>::with_capacity(SHOGI_SFNN_PROGRESS_MAX_ACTIVE);
        let mut skipped = 0usize;
        let mut local_largest_row = 0usize;
        for (i, pos) in data_chunk.iter().enumerate() {
            // An all-zero PackedSfenValue cannot encode a valid position: both
            // king squares are zero. Keep the source slot (and thus the exact
            // dataloader cursor) but exclude it from loss and gradients.
            if pos.as_bytes().iter().all(|&v| v == 0) {
                stm_chunk[i*max_active..(i+1)*max_active].fill(-1);
                nstm_chunk[i*max_active..(i+1)*max_active].fill(-1);
                skipped += 1;
                targets_chunk[i] = 0.5;
                continue;
            }
            let temporary;
            let board = if let Some(cache) = decoded {
                &cache.storage[cache.rows[chunk_index * chunk_size + i]]
            } else {
                temporary = pos.decode();
                &temporary
            };
            let sparse_offset = max_active * i;
            let (stm_count, nstm_count) = fill_features(
                board,
                &mut stm_chunk[sparse_offset..sparse_offset + max_active],
                &mut nstm_chunk[sparse_offset..sparse_offset + max_active],
            );
            if compact && (stm_count > max_active || nstm_count > max_active) {
                overflow.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            assert!(
                stm_count <= max_active && nstm_count <= max_active,
                "SFNN/{input_label} active feature count exceeded max_active {max_active}"
            );
            let stm_indices = &stm_chunk[sparse_offset..sparse_offset + stm_count];
            let nstm_indices = &nstm_chunk[sparse_offset..sparse_offset + nstm_count];
            if !feature_pair_valid(stm_indices, nstm_indices, input_size) {
                let view = if sfnn_feature_indices_valid(stm_indices, input_size) { "NSTM" } else { "STM" };
                panic!("SFNN/{input_label} {view} feature index exceeded input size");
            }
            // Recycled rows may contain features from a longer previous row.
            if reused {
                stm_chunk[sparse_offset + stm_count..sparse_offset + max_active].fill(-1);
                nstm_chunk[sparse_offset + nstm_count..sparse_offset + max_active].fill(-1);
            }
            if compact { local_largest_row = local_largest_row.max(stm_count).max(nstm_count); }

            if progress_enabled {
                let base_bucket = layerstack_bucket.hand_king_bucket_from_board(board);
                if let Some(params) = hard_progress_params {
                    let progress_value = shogi_sfnn_progress_0_to_255_from_board_with_params(board, params);
                    let progress_bucket = shogi_sfnn_progress_bucket_from_value(progress_value, progress_bucket_count);
                    buckets_chunk[i] = (base_bucket * progress_bucket_count + progress_bucket) as i32;
                } else {
                    if let Some(base_chunk) = progress_base_chunk.as_deref_mut() {
                        base_chunk[i] = base_bucket as i32;
                    }
                    if let Some(active_chunk) = progress_active_chunk.as_deref_mut() {
                        let progress_offset = SHOGI_SFNN_PROGRESS_MAX_ACTIVE * i;
                        let progress_slice =
                            &mut active_chunk[progress_offset..progress_offset + SHOGI_SFNN_PROGRESS_MAX_ACTIVE];
                        progress_slice.fill(-1);
                        ShogiProgressKPAbs::collect_active_indices_from_board(board, &mut progress_indices);
                        assert!(
                            progress_indices.len() <= SHOGI_SFNN_PROGRESS_MAX_ACTIVE,
                            "SFNN/{input_label} progress active feature count {} exceeded max_active {}",
                            progress_indices.len(),
                            SHOGI_SFNN_PROGRESS_MAX_ACTIVE
                        );
                        for (dst, &idx) in progress_slice.iter_mut().zip(progress_indices.iter()) {
                            *dst = idx as i32;
                        }
                        progress_indices.clear();
                    }
                    // Keep the generic bucket field for consumers using the
                    // process-global classifier. The SFNN trainer uses the
                    // emitted indices and its own fixed classifier instead.
                    buckets_chunk[i] = layerstack_bucket.bucket_from_board(board) as i32;
                }
            } else {
                buckets_chunk[i] = layerstack_bucket.bucket_from_board(board) as i32;
            }
            let mut weight = 1.0;
            if let Some(cap) = config.score_drop_abs {
                if pos.score().unsigned_abs() >= cap {
                    weight = 0.0;
                }
            }
            weights_chunk[i] = weight;

            let score = if let Some(table) = wrm_score_table.as_deref() {
                win_rate_model_score_from_table(table, pos.score())
            } else {
                1.0 / (1.0 + (-(rscale * f32::from(pos.score()))).exp())
            };
            let result = match pos.game_result() {
                r if r > 0 => 1.0,
                r if r < 0 => 0.0,
                _ => 0.5,
            };
            targets_chunk[i] = target_blend * result + (1.0 - target_blend) * score;
        }
        if skipped != 0 {
            zero_records.fetch_add(skipped, Ordering::Relaxed);
        }
        if compact { largest_row.fetch_max(local_largest_row, Ordering::Relaxed); }
        local_largest_row
    };

    // A fixed classifier needs no per-position progress feature array. This
    // includes progress architectures: they must use the parallel path too.
    if !collect_progress_features
        && let Some(pool) = pool
        && threads > 1
        && batch_size > 1
    {
        pool.install(|| {
            #[cfg(target_arch = "x86_64")]
            if local {
                let packed = transfer.as_mut().unwrap().early.as_mut().unwrap();
                let width = packed.first.len() / (batch_size * 3);
                assert!(width <= max_active && max_active <= 256 && sparse24_available());
                let bytes = 3 * width * chunk_size;
                // Usually only a few rows exceed the predicted width.
                // Save their suffixes before reusing worker-local scratch.
                let tails = std::sync::Mutex::new([Vec::new(), Vec::new()]);
                // Rayon owns the workers for this producer. Keep at most
                // two 128 x 256 i32 arrays per worker, never per queued batch.
                thread_local! {
                    static SCRATCH: std::cell::RefCell<Vec<i32>> = const { std::cell::RefCell::new(Vec::new()) };
                }
                data.par_chunks(chunk_size).enumerate()
                    .zip_eq(batch.buckets.par_chunks_mut(chunk_size))
                    .zip_eq(batch.targets.par_chunks_mut(chunk_size))
                    .zip_eq(batch.weights.par_chunks_mut(chunk_size))
                    .zip_eq(packed.first.par_chunks_mut(bytes))
                    .zip_eq(packed.second.par_chunks_mut(bytes))
                    .for_each(|((((((i, positions), buckets), targets), weights), first), second)| {
                        SCRATCH.with_borrow_mut(|scratch| {
                            let n = positions.len() * max_active;
                            if scratch.len() < 2 * n { scratch.resize(2 * n, -1); }
                            let (a, b) = scratch[..2 * n].split_at_mut(n);
                            let longest = fill_chunk(i, positions, a, b, buckets, targets, weights, None, None);
                            if longest > width {
                                let mut saved = tails.lock().unwrap();
                                for (view, indices) in saved.iter_mut().zip([&*a, &*b]) {
                                    for (r, row) in indices.chunks_exact(max_active).enumerate() {
                                        if row[width] >= 0 {
                                            view.push((i * chunk_size + r, row[width..longest].to_vec()));
                                        }
                                    }
                                }
                            }
                            // AVX2 checked above. Both byte slices are disjoint
                            // complete rows, including a possible short final chunk.
                            unsafe {
                                stream_sparse24(a, first, max_active, width);
                                stream_sparse24(b, second, max_active, width);
                            }
                        });
                    });
                let used = largest_row.load(Ordering::Relaxed);
                if used > width && overflow.load(Ordering::Relaxed) == 0 {
                    let [first, second] = tails.into_inner().unwrap();
                    rayon::join(
                        || packed.first.widen_packed_rows(width, used, &first),
                        || packed.second.widen_packed_rows(width, used, &second),
                    );
                }
                return;
            }
            let rows = data.par_chunks(chunk_size)
                .enumerate()
                .zip(batch.stm.par_chunks_mut(sparse_chunk_size))
                .zip(batch.nstm.par_chunks_mut(sparse_chunk_size))
                .zip(batch.buckets.par_chunks_mut(chunk_size))
                .zip(batch.targets.par_chunks_mut(chunk_size))
                .zip(batch.weights.par_chunks_mut(chunk_size))
                .map(|((((((i, positions), stm), nstm), buckets), targets), weights)| {
                    fill_chunk(i, positions, stm, nstm, buckets, targets, weights, None, None);
                    (stm, nstm)
                });
            #[cfg(target_arch = "x86_64")]
            if let Some(packed) = transfer.as_mut().and_then(|t| t.early.as_mut()) {
                let width = packed.first.len() / (batch_size * 3);
                assert!(width <= max_active && max_active <= 256 && sparse24_available());
                let bytes = 3 * width * chunk_size;
                rows.zip_eq(packed.first.par_chunks_mut(bytes))
                    .zip_eq(packed.second.par_chunks_mut(bytes))
                    .for_each(|(((stm, nstm), first), second)| {
                        // Each worker owns disjoint complete rows of both views.
                        unsafe {
                            stream_sparse24(stm, first, max_active, width);
                            stream_sparse24(nstm, second, max_active, width);
                        }
                    });
                return;
            }
            rows.for_each(drop);
        });
    } else if let Some(progress) = batch.progress.as_mut()
        && threads > 1
        && batch_size > 1
    {
        let progress_chunk_size = SHOGI_SFNN_PROGRESS_MAX_ACTIVE * chunk_size;
        let Some(pool) = pool else {
            unreachable!("parallel progress branch requires a rayon pool");
        };
        pool.install(|| {
            data.par_chunks(chunk_size)
                .enumerate()
                .zip(batch.stm.par_chunks_mut(sparse_chunk_size))
                .zip(batch.nstm.par_chunks_mut(sparse_chunk_size))
                .zip(batch.buckets.par_chunks_mut(chunk_size))
                .zip(batch.targets.par_chunks_mut(chunk_size))
                .zip(batch.weights.par_chunks_mut(chunk_size))
                .zip(progress.base_buckets.par_chunks_mut(chunk_size))
                .zip(progress.active_indices.par_chunks_mut(progress_chunk_size))
                .for_each(
                    |(
                        (
                            (((((data_chunk, stm_chunk), nstm_chunk), buckets_chunk), targets_chunk), weights_chunk),
                            progress_base_chunk,
                        ),
                        progress_active_chunk,
                    )| {
                        let (chunk_index, data_chunk) = data_chunk;
                        fill_chunk(
                            chunk_index,
                            data_chunk,
                            stm_chunk,
                            nstm_chunk,
                            buckets_chunk,
                            targets_chunk,
                            weights_chunk,
                            Some(progress_base_chunk),
                            Some(progress_active_chunk),
                        );
                    },
                );
        });
    } else {
        for (chunk_index, data_chunk) in data.chunks(chunk_size).enumerate() {
            let start = chunk_index * chunk_size;
            let sparse_start = start * max_active;
            let sparse_end = sparse_start + data_chunk.len() * max_active;
            let end = start + data_chunk.len();
            if let Some(progress) = batch.progress.as_mut() {
                let progress_base = &mut progress.base_buckets[start..end];
                let progress_active = {
                    let progress_start = start * SHOGI_SFNN_PROGRESS_MAX_ACTIVE;
                    let progress_end = end * SHOGI_SFNN_PROGRESS_MAX_ACTIVE;
                    &mut progress.active_indices[progress_start..progress_end]
                };
                fill_chunk(
                    chunk_index,
                    data_chunk,
                    &mut batch.stm[sparse_start..sparse_end],
                    &mut batch.nstm[sparse_start..sparse_end],
                    &mut batch.buckets[start..end],
                    &mut batch.targets[start..end],
                    &mut batch.weights[start..end],
                    Some(progress_base),
                    Some(progress_active),
                );
            } else {
                fill_chunk(
                    chunk_index,
                    data_chunk,
                    &mut batch.stm[sparse_start..sparse_end],
                    &mut batch.nstm[sparse_start..sparse_end],
                    &mut batch.buckets[start..end],
                    &mut batch.targets[start..end],
                    &mut batch.weights[start..end],
                    None,
                    None,
                );
            }
        }
    }

    if overflow.load(Ordering::Relaxed) != 0 {
        if let Some(t) = transfer.as_mut() { t.early = None; }
        // Keep the previous 256-wide compact layout when it is sufficient;
        // exceptionally crowded batches retain the full-width fallback.
        if compact_bound < 256 {
            return prepare_sfnn_fast_batch_with_compact_bound(input_label, data, decoded, config, pool,
                fill_features, input_size, full_max_active, 256, (batch.stm, batch.nstm), transfer);
        }
        let mut fallback = config.clone();
        fallback.compact_sparse = false;
        return prepare_sfnn_fast_batch_with_compact_bound(input_label, data, decoded, &fallback, pool,
            fill_features, input_size, full_max_active, 256, (batch.stm, batch.nstm), transfer);
    }
    if compact {
        let stride = largest_row.load(Ordering::Relaxed).max(1);
        if let Some(t) = transfer {
            t.finish(stride, batch_size);
            if local {
                if t.early.is_none() {
                    // An underestimated width needs the same input batch again,
                    // this time with ordinary i32 rows for exact repacking.
                    return prepare_sfnn_fast_batch_with_compact_bound(input_label, data, decoded, config, pool,
                        fill_features, input_size, full_max_active, compact_bound, (batch.stm, batch.nstm), Some(t));
                }
                batch.layout.max_active = 0;
            }
        } else if stride < max_active {
            let compact_rows = |values: &mut [i32]| {
                for row in 1..batch_size {
                    let src = row * max_active;
                    values.copy_within(src..src + stride, row * stride);
                }
            };
            if let Some(pool) = pool {
                pool.install(|| rayon::join(|| compact_rows(&mut batch.stm), || compact_rows(&mut batch.nstm)));
            } else {
                compact_rows(&mut batch.stm);
                compact_rows(&mut batch.nstm);
            }
            batch.stm.truncate(batch_size * stride);
            batch.nstm.truncate(batch_size * stride);
            batch.layout.max_active = stride;
        }
    }
    let skipped = zero_records.load(Ordering::Relaxed);
    if skipped != 0 {
        eprintln!("  WARN: ignored {skipped} all-zero teacher records in this batch (zero loss weight; source positions retained)");
    }
    batch
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn zero_psv_records_keep_source_cursor_and_do_not_contribute() {
        use crate::game::inputs::ShogiHalfKaHm2;
        use crate::game::outputs::{ShogiSfnnHandBucketKind, ShogiSfnnKingBucketKind, ShogiSfnnProgressBucketKind};
        let mut valid = PackedSfenValue::default();
        valid.as_bytes_mut()[0] = 8;
        valid.as_bytes_mut()[1] = 76;
        for i in 0..54 {
            let bit = 94 + i * 3 + 1;
            valid.as_bytes_mut()[bit / 8] |= 1 << (bit % 8);
        }
        assert_ne!(valid.as_bytes(), &[0; 40]);
        let zero = PackedSfenValue::default();
        let path = tmp_teacher_path("zero_record", "bin");
        let mut bytes = Vec::new();
        for pos in [valid, zero, valid, valid] {
            bytes.extend_from_slice(pos.as_bytes());
        }
        fs::write(&path, bytes).unwrap();
        for queue in [1, 2] {
            for deferred_progress in [false, true] {
                let mut cfg = sfnn_config();
                cfg.teacher = path.to_str().unwrap();
                cfg.batch_size = 2;
                cfg.threads = 2;
                cfg.queue_depth = queue;
                cfg.layerstack_bucket = ShogiSfnnLayerStackBucketKind::new(
                    ShogiSfnnHandBucketKind::None,
                    ShogiSfnnKingBucketKind::KingRank9,
                    ShogiSfnnProgressBucketKind::Progress8,
                );
                if !deferred_progress {
                    cfg.hard_progress_params = Some(ShogiSfnnProgressQ16Params::zero());
                }
                let mut batches = Vec::new();
                for_each_sfnn_teacher_fast_batch(ShogiHalfKaHm2, "halfkahm2", &cfg, 2, |b| {
                    batches.push(b); Ok::<(),String>(())
                }).unwrap();
                assert_eq!(batches.len(), 2);
                let first = &batches[0].batch;
                assert_eq!(first.weights, vec![1.0, 0.0]);
                assert_eq!(first.targets[1], 0.5);
                assert!(first.stm[40..80].iter().all(|&x| x == -1));
                assert!(first.nstm[40..80].iter().all(|&x| x == -1));
                assert_eq!(batches[0].dataloader_pos, Some(TeacherDataloaderPos { byte_offset: 80, plies: 0 }));
                assert_eq!(batches[1].dataloader_pos, Some(TeacherDataloaderPos { byte_offset: 0, plies: 0 }));
                assert_eq!(batches[1].batch.weights, vec![1.0, 1.0]);
                if let Some(progress) = &first.progress {
                    assert!(progress.active_indices[progress.max_active..2 * progress.max_active].iter().all(|&x| x == -1));
                }
            }
        }
        fs::remove_file(path).unwrap();
    }

    #[test]
    #[ignore = "requires a user-provided four-record PSV fixture"]
    fn real_zero_psv_boundary_preserves_cursor() {
        use crate::game::inputs::ShogiHalfKaHm2;
        let path = std::env::var("BULLETOU_ZERO_RECORD_FIXTURE").expect("set BULLETOU_ZERO_RECORD_FIXTURE");
        let mut cfg = sfnn_config();
        cfg.teacher = &path;
        cfg.batch_size = 2;
        cfg.threads = 2;
        cfg.queue_depth = 2;
        let mut batches = Vec::new();
        for_each_sfnn_teacher_fast_batch(ShogiHalfKaHm2, "halfkahm2", &cfg, 2, |batch| {
            batches.push(batch);
            Ok::<(), String>(())
        }).unwrap();
        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0].batch.weights, [1.0, 0.0]);
        assert_eq!(batches[0].dataloader_pos, Some(TeacherDataloaderPos { byte_offset: 80, plies: 0 }));
        assert_eq!(batches[1].batch.weights, [1.0, 1.0]);
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn sparse24_stream_preserves_partial_rows_and_unaligned_boundaries() {
        if !std::arch::is_x86_feature_detected!("avx2") { return; }
        // Include a short final staging block and non-padding data in the
        // discarded columns, so an incorrect source stride cannot go unnoticed.
        for (stride, width) in [(1, 1), (4, 4), (8, 1), (9, 9), (96, 89), (112, 90), (112, 96), (128, 112), (112, 112), (256, 255), (256, 256)] {
            let input: Vec<i32> = (0..35*stride).map(|i| match i % 7 {
                0 => -1, 1 => (1 << 23) - 1, _ => i as i32,
            }).collect();
            let expected: Vec<u8> = input.chunks_exact(stride)
                .flat_map(|row| row[..width].iter().flat_map(|x| x.to_le_bytes().into_iter().take(3)))
                .collect();
            for offset in 0..64 {
                let mut dst = vec![0x55; expected.len() + 64];
                let end = offset + expected.len();
                unsafe { stream_sparse24(&input, &mut dst[offset..end], stride, width); }
                assert_eq!(&dst[offset..end], &expected);
                assert!(dst[..offset].iter().chain(&dst[end..]).all(|&x| x == 0x55));
            }
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn sparse24_pack_roundtrips_padding_and_boundaries() {
        if !std::arch::is_x86_feature_detected!("avx2") { return; }
        for n in 0..=257 {
            let input: Vec<i32> = (0..n).map(|i| match i % 5 {
                0 => -1, 1 => 0, 2 => 73_305, 3 => 291_320, _ => (1 << 23) - 1,
            }).collect();
            let mut storage = vec![0xa5; n * 3 + 2];
            unsafe { pack_sparse24_avx2(&input, &mut storage[1..1 + n * 3]); }
            assert_eq!(storage[0], 0xa5);
            assert_eq!(storage[1 + n * 3], 0xa5);
            let packed = &storage[1..1 + n * 3];
            for (i, &expected) in input.iter().enumerate() {
                let j = i * 3;
                let v = u32::from(packed[j]) | (u32::from(packed[j + 1]) << 8) | (u32::from(packed[j + 2]) << 16);
                assert_eq!(((v << 8) as i32) >> 8, expected, "length={n}, index={i}");
            }
        }
    }

    #[test]
    fn sparse24_buffers_recycle_without_blocking() {
        let (tx, rx) = mpsc::sync_channel(1);
        let value = PackedSparse24 { sparse_recycle: None, first: vec![1, 2].into(), second: vec![3].into(), recycle: Some(tx.clone()) };
        let copy = value.clone();
        drop(value);
        let (a,b) = rx.try_recv().unwrap();
        assert_eq!((&a[..],&b[..]), (&[1,2][..],&[3][..]));
        drop(copy);
        assert!(rx.try_recv().is_err());
        tx.try_send(TransferPair::default()).unwrap();
        drop(PackedSparse24 { sparse_recycle: None, first: vec![4].into(), second: vec![5].into(), recycle: Some(tx) });
        let (a,b) = rx.try_recv().unwrap();
        assert!(a.is_empty() && b.is_empty());
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn sparse24_compaction_preserves_rows_and_reuse() {
        if !sparse24_available() { return; }
        let (tx,rx) = mpsc::sync_channel(2);
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        for width in [89, 1, 128, 8, 16, 17, 127] {
            let rows = 513;
            let mut data = vec![-1; rows*128];
            for (i, row) in data.chunks_exact_mut(128).enumerate() {
                for j in 0..(width - i%width) { row[j] = (i*128+j) as i32; }
            }
            let mut other = data.clone();
            other.rotate_left(128);
            let host = FastBatchHost { layout: FastBatchLayout { batch_size: rows,
                max_active: 128, output_size: 1, hand_count_dim: 0 },
                stm: data, nstm: other, buckets: vec![0;rows], targets: vec![0.5;rows],
                weights: vec![1.0;rows], hand_count: None, progress: None };
            for workers in [None, Some(&pool)] {
                let packed = maybe_pack_sparse24(&host, width, &rx, &tx, workers).unwrap();
                for (src, bytes) in [(&host.stm,packed.slices().0), (&host.nstm,packed.slices().1)] {
                    assert_eq!(bytes.len(), 3*width*rows);
                    for (row, encoded) in src.chunks_exact(128).zip(bytes.chunks_exact(width*3)) {
                        for (idx, v) in row.iter().zip(encoded.chunks_exact(3)) {
                            assert_eq!(&idx.to_le_bytes()[..3],v);
                        }
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn sparse24_reused_buffers_preserve_varying_batch_sizes() {
        if !std::arch::is_x86_feature_detected!("avx2")
            || std::env::var_os("BULLETOU_SFNN2_PACK24_REFERENCE").is_some() { return; }
        let (tx, rx) = mpsc::sync_channel(2);
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        for n in [32, 7, 65, 8, 1, 40, 131072, 131081, 262144] {
            let first: Vec<i32> = (0..n).map(|i| if i % 3 == 0 { -1 } else { ((i % 800) * 10_001) as i32 }).collect();
            let second: Vec<i32> = first.iter().rev().copied().collect();
            let batch = FastBatchHost { layout: crate::value::fast_batch::FastBatchLayout {
                batch_size: 1, max_active: n, output_size: 1, hand_count_dim: 0 },
                stm: first.clone(), nstm: second.clone(), buckets: vec![0], targets: vec![0.5],
                weights: vec![1.0], hand_count: None, progress: None };
            let packed = maybe_pack_sparse24(&batch, 0, &rx, &tx, Some(&pool)).unwrap();
            for (bytes, expected) in [packed.slices().0, packed.slices().1].into_iter().zip([first, second]) {
                for (i, &value) in expected.iter().enumerate() {
                    let j = i * 3;
                    let v = u32::from(bytes[j]) | (u32::from(bytes[j + 1]) << 8) | (u32::from(bytes[j + 2]) << 16);
                    assert_eq!(((v << 8) as i32) >> 8, value);
                }
            }
            drop(packed);
        }
    }

    #[test]
    #[cfg(feature = "cuda-cpp-backend")]
    #[ignore = "requires CUDA"]
    fn sparse24_pinned_buffer_reuse_and_fallback() {
        let ctx = bulletou_cuda_cpp::Context::new(0).unwrap();
        let mut bytes = TransferBytes::from(vec![0; 1024*1024]);
        bytes.pin_for_reuse(&ctx);
        assert!(bytes.pinned.is_some());
        let mut bytes = std::thread::spawn(move || {
            bytes.resize(2*1024*1024);
            bytes.fill(0x73);
            bytes
        }).join().unwrap();
        assert!(bytes.pinned.is_some());
        assert!(bytes.iter().all(|v| *v == 0x73));
        bytes.resize(5*1024*1024);
        assert!(bytes.pinned.is_none());
        assert_eq!(bytes.len(), 5*1024*1024);
        bytes.pin_for_reuse(&ctx);
        assert!(bytes.pinned.is_some());
        let ptr = bytes.as_ptr();
        bytes.resize(7*1024*1024);
        bytes.pin_for_reuse(&ctx);
        assert_eq!(bytes.as_ptr(), ptr);

        // A small tail on first use must not prevent pinning a full batch.
        let mut tail = TransferBytes::from(vec![0; 128]);
        tail.pin_for_reuse(&ctx);
        assert!(tail.pinned.is_none());
        tail.resize(1024*1024);
        tail.pin_for_reuse(&ctx);
        assert!(tail.pinned.is_some());

        let mut failed = TransferBytes { pin_failed: true, ..Default::default() };
        failed.resize(1024*1024);
        failed.pin_for_reuse(&ctx);
        assert!(failed.pinned.is_none());
        assert_eq!(failed.len(), 1024*1024);
    }

    #[test]
    fn sfnn_feature_validation_preserves_range_checks() {
        for input_size in [0, 1, 73_305, i32::MAX as usize, i32::MAX as usize + 1, usize::MAX] {
            for values in [&[][..], &[0][..], &[-1][..], &[0, 42, i32::MAX][..], &[i32::MIN, 1][..]] {
                assert_eq!(sfnn_feature_indices_valid(values, input_size),
                    values.iter().all(|&idx| idx >= 0 && (idx as usize) < input_size));
            }
        }
    }

    #[test]
    fn feature_pair_checks_every_lane_and_ignores_padding() {
        for limit in [0, 1, 73_305, i32::MAX as usize, i32::MAX as usize + 1, usize::MAX] {
            let high = limit.saturating_sub(1).min(i32::MAX as usize) as i32;
            let other = [high; 41];
            for len in 0..=97 {
                let mut row = [-1; 100];
                let values = &mut row[1..1+len];
                values.fill(high);
                let check = |x: &[i32]| {
                    let want = sfnn_feature_indices_valid(x, limit) && sfnn_feature_indices_valid(&other, limit);
                    assert_eq!(feature_pair_valid(x, &other, limit), want);
                    assert_eq!(feature_pair_valid(&other, x, limit), want);
                };
                check(values);
                for i in 0..len {
                    for bad in [-1, i32::MIN, high.saturating_add(1)] {
                        values[i] = bad;
                        check(values);
                    }
                    values[i] = high;
                }
            }
        }
    }

    #[test]
    fn cyf_fast_batch_matches_feature_enumerator() {
        use crate::game::inputs::{CYF_INPUTS, CYF_MAX_ACTIVE, fill_halfkahm2_cyf_indices};
        let mut pos = PackedSfenValue::default();
        pos.as_bytes_mut()[0] = 8;
        pos.as_bytes_mut()[1] = 76;
        for i in 0..54 { let bit = 94 + i * 3 + 1; pos.as_bytes_mut()[bit / 8] |= 1 << (bit % 8); }
        pos.as_bytes_mut()[38] = 1;
        let mut other = pos;
        other.as_bytes_mut()[32..34].copy_from_slice(&(-600i16).to_le_bytes());
        let data = [pos, other];
        let mut config = sfnn_config();
        config.lambda = 1.0;
        config.win_rate_model = true;
        config.wrm_target = WinRateModelTargetParams::new(0.0, 380.0).unwrap();
        let batch = prepare_sfnn_fast_batch_from_board_features(
            "halfkahm2_cyf", &data, &config, None, fill_halfkahm2_cyf_indices, CYF_INPUTS, CYF_MAX_ACTIVE,
        );
        batch.validate().unwrap();
        for (sample, position) in data.iter().enumerate() {
            let expected = config.wrm_target.probability(f32::from(position.score()));
            assert!((batch.targets[sample] - expected).abs() < 1e-7, "teacher/validation target mismatch");
        }
        let mut stm = [0; CYF_MAX_ACTIVE];
        let mut nstm = [0; CYF_MAX_ACTIVE];
        let (a, b) = fill_halfkahm2_cyf_indices(&pos.decode(), &mut stm, &mut nstm);
        assert!(a > 0 && b > 0);
        assert_eq!(&batch.stm[..a], &stm[..a]);
        assert_eq!(&batch.nstm[..b], &nstm[..b]);
        assert_eq!(&batch.stm[CYF_MAX_ACTIVE..CYF_MAX_ACTIVE + a], &stm[..a]);
        assert_eq!(&batch.nstm[CYF_MAX_ACTIVE..CYF_MAX_ACTIVE + b], &nstm[..b]);
        assert!(batch.stm[a..CYF_MAX_ACTIVE].iter().all(|&i| i == -1));
        assert!(batch.nstm[b..CYF_MAX_ACTIVE].iter().all(|&i| i == -1));
    }

    #[test]
    fn cyf_variant_fast_batch_uses_selected_features() {
        use crate::game::inputs::ShogiHalfKaHm2CyfOptions;
        let mut pos = PackedSfenValue::default(); pos.as_bytes_mut()[0] = 8; pos.as_bytes_mut()[1] = 76;
        for i in 0..54 { let bit = 94 + i * 3 + 1; pos.as_bytes_mut()[bit / 8] |= 1 << (bit % 8); }
        for (label, t, n, e) in [("halfkahm2_cyf_base",false,false,false), ("halfkahm2_cyf_ek",false,false,true),
            ("halfkahm2_cyf_threat",true,false,false), ("halfkahm2_cyf_threat_ek",true,false,true),
            ("halfkahm2_cyf_threat_nee",true,true,false), ("halfkahm2_cyf",true,true,true)] {
            let opt = ShogiHalfKaHm2CyfOptions::new(t,n,e);
            let batch = prepare_sfnn_fast_batch_from_board_features(label, &[pos], &sfnn_config(), None,
                cyf_variant_filler(label), opt.input_size(), opt.active_bound());
            let mut stm=vec![-1;opt.active_bound()]; let mut nstm=stm.clone();
            let (a,b)=opt.fill(&pos.decode(), &mut stm, &mut nstm);
            assert_eq!(&batch.stm[..a], &stm[..a], "{label}");
            assert_eq!(&batch.nstm[..b], &nstm[..b], "{label}");
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn pack_during_feature_generation_follows_cached_rows_across_chunks() {
        if !sparse24_available() { return; }
        use crate::game::inputs::{CYF_INPUTS, CYF_MAX_ACTIVE};
        let mut pos = PackedSfenValue::default();
        pos.as_bytes_mut()[0] = 34;
        pos.as_bytes_mut()[1] = 76;
        for bit in [31, 34].into_iter().chain((98..256).step_by(3)) {
            pos.as_bytes_mut()[bit / 8] |= 1 << (bit % 8);
        }
        let mut other = pos;
        other.as_bytes_mut()[0] = 43;
        let n = 515;
        let mut cfg = sfnn_config();
        cfg.threads = 3;
        cfg.compact_sparse = true;
        cfg.batch_size = n;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
        let cache = CheckedBoards {
            storage: vec![pos.decode(), other.decode()],
            rows: (0..n).map(|i| usize::from(i % 7 < 3)).collect(),
            next: 0,
        };
        let mut data: Vec<_> = cache.rows.iter().map(|&i| [pos, other][i]).collect();
        data[256] = PackedSfenValue::default();
        let label = "halfkahm2_cyf_threat_symdedup";
        let expected = prepare_sfnn_fast_batch_from_board_features(label, &data, &cfg,
            None, cyf_variant_filler(label), CYF_INPUTS, CYF_MAX_ACTIVE);
        let width = 64;
        let packed = PackedSparse24 {
            first: vec![42; n*width*3].into(), second: vec![42; n*width*3].into(),
            sparse_recycle: None, recycle: None,
        };
        let mut transfer = SparseTransfer { used: 0, packed_only: false, early: Some(packed) };
        let batch = prepare_sfnn_fast_batch_with_compact_bound(label, &data, Some(&cache), &cfg,
            Some(&pool), cyf_variant_filler(label), CYF_INPUTS, CYF_MAX_ACTIVE, 96,
            (vec![7; n*96], vec![9; n*96]), Some(&mut transfer));
        let used = transfer.used;
        let packed = transfer.early.take().unwrap();
        assert_eq!(used, expected.layout.max_active);
        assert!(used <= width);
        assert_eq!(batch.targets, expected.targets);
        assert_eq!(batch.weights, expected.weights);
        assert_eq!(batch.buckets, expected.buckets);
        for predicted in [width, 16] {
            let candidate = PackedSparse24 {
                first: vec![42; n*predicted*3].into(), second: vec![42; n*predicted*3].into(),
                sparse_recycle: None, recycle: None,
            };
            let mut transfer = SparseTransfer { packed_only: true, used: 0, early: Some(candidate) };
            let actual = prepare_sfnn_fast_batch_with_compact_bound(label, &data, Some(&cache), &cfg,
                Some(&pool), cyf_variant_filler(label), CYF_INPUTS, CYF_MAX_ACTIVE, 96,
                Default::default(), Some(&mut transfer));
            actual.validate().unwrap();
            assert_eq!(actual.targets, expected.targets);
            assert_eq!(actual.weights, expected.weights);
            assert_eq!(actual.buckets, expected.buckets);
            assert_eq!(transfer.used, used);
            if predicted >= used {
                assert!(actual.stm.is_empty() && actual.nstm.is_empty());
                assert_eq!(actual.layout.max_active, 0);
                assert_eq!(transfer.early.unwrap().slices(), packed.slices());
            } else {
                assert!(actual.stm.is_empty() && actual.nstm.is_empty());
                let widened = transfer.early.unwrap();
                for (actual, original) in [(widened.slices().0, packed.slices().0), (widened.slices().1, packed.slices().1)] {
                    assert_eq!(actual.len(), n * used * 3);
                    for (row, full) in actual.chunks_exact(used * 3).zip(original.chunks_exact(width * 3)) {
                        assert_eq!(row, &full[..used * 3]);
                    }
                }
            }
        }
        for (bytes, indices) in [(&packed.first, expected.stm), (&packed.second, expected.nstm)] {
            for (row, values) in bytes.chunks_exact(width*3).zip(indices.chunks_exact(used)) {
                for (i, triple) in row.chunks_exact(3).enumerate() {
                    assert_eq!(triple, &values.get(i).copied().unwrap_or(-1).to_le_bytes()[..3]);
                }
            }
        }
    }

    #[test]
    fn narrow_prediction_discards_partial_transfer() {
        let mut transfer = SparseTransfer { used: 0, packed_only: false, early: Some(PackedSparse24 {
            first: vec![0; 128 * 96 * 3].into(), second: vec![0; 128 * 96 * 3].into(),
            recycle: None, sparse_recycle: None,
        }) };
        transfer.finish(96, 128);
        assert!(transfer.early.is_some());
        transfer.finish(97, 128);
        assert!(transfer.early.is_none());
        assert_eq!(transfer.used, 97);
    }

    #[test]
    fn compact_cyf_batch_matches_full_and_retries_overflow() {
        use crate::game::inputs::{CYF_INPUTS, CYF_MAX_ACTIVE, fill_halfkahm2_cyf_indices};
        fn crowded(_: &ShogiBoard, stm: &mut [i32], nstm: &mut [i32]) -> (usize, usize) {
            for (i, v) in stm.iter_mut().take(300).enumerate() { *v = i as i32; }
            for (i, v) in nstm.iter_mut().take(300).enumerate() { *v = (299-i) as i32; }
            (300, 300)
        }
        fn medium(_: &ShogiBoard, stm: &mut [i32], nstm: &mut [i32]) -> (usize, usize) {
            for (i, v) in stm.iter_mut().take(200).enumerate() { *v = i as i32; }
            for (i, v) in nstm.iter_mut().take(200).enumerate() { *v = (199-i) as i32; }
            (200, 200)
        }
        let mut pos = PackedSfenValue::default();
        pos.as_bytes_mut()[0] = 8;
        pos.as_bytes_mut()[1] = 76;
        for i in 0..54 { let bit = 94 + i * 3 + 1; pos.as_bytes_mut()[bit / 8] |= 1 << (bit % 8); }
        let data = [pos, PackedSfenValue::default()];
        let mut cfg = sfnn_config();
        let full = prepare_sfnn_fast_batch_from_board_features("halfkahm2_cyf", &data, &cfg, None,
            fill_halfkahm2_cyf_indices, CYF_INPUTS, CYF_MAX_ACTIVE);
        cfg.compact_sparse = true;
        let compact = prepare_sfnn_fast_batch_from_board_features("halfkahm2_cyf", &data, &cfg, None,
            fill_halfkahm2_cyf_indices, CYF_INPUTS, CYF_MAX_ACTIVE);
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let mut parallel = cfg.clone();
        parallel.threads = 2;
        let reused = prepare_sfnn_fast_batch_with_compact_bound("halfkahm2_cyf", &data, None, &parallel, Some(&pool),
            fill_halfkahm2_cyf_indices, CYF_INPUTS, CYF_MAX_ACTIVE, 128, (vec![123; 256], vec![456; 256]), None);
        assert_eq!(reused.stm, compact.stm);
        assert_eq!(reused.nstm, compact.nstm);
        let stride = compact.layout.max_active;
        assert!((1..=256).contains(&stride));
        for i in 0..data.len() {
            for (a, b) in [(&compact.stm, &full.stm), (&compact.nstm, &full.nstm)] {
                let row = &b[i*CYF_MAX_ACTIVE..(i+1)*CYF_MAX_ACTIVE];
                assert_eq!(&a[i*stride..(i+1)*stride], &row[..stride]);
                assert!(row[stride..].iter().all(|&v| v == -1));
            }
        }
        assert_eq!(compact.targets, full.targets);
        assert_eq!(compact.weights, full.weights);
        assert_eq!(compact.buckets, full.buckets);
        let empty = prepare_sfnn_fast_batch_from_board_features("halfkahm2_cyf", &[PackedSfenValue::default()], &cfg, None,
            fill_halfkahm2_cyf_indices, CYF_INPUTS, CYF_MAX_ACTIVE);
        assert_eq!(empty.layout.max_active, 1);
        assert_eq!(empty.stm, [-1]); assert_eq!(empty.nstm, [-1]);
        assert_eq!(empty.weights, [0.0]);
        // The streaming producer starts at 96. A retry may allocate wider
        // rows, but only the populated prefix is transferred to the GPU.
        fn just_over(_: &ShogiBoard, stm: &mut [i32], nstm: &mut [i32]) -> (usize, usize) {
            for (i, v) in stm.iter_mut().take(97).enumerate() { *v = i as i32; }
            nstm[0] = 7;
            (97, 1)
        }
        let mut transfer = SparseTransfer::default();
        let wide = prepare_sfnn_fast_batch_with_compact_bound("halfkahm2_cyf", &data, None, &parallel,
            Some(&pool), just_over, CYF_INPUTS, CYF_MAX_ACTIVE, 96,
            (vec![123; 192], vec![456; 192]), Some(&mut transfer));
        assert_eq!(transfer.used, 97);
        assert_eq!(wide.stm[96], 96);
        assert!(wide.stm[97..].iter().all(|&v| v == -1));
        assert_eq!(wide.nstm[0], 7);
        assert!(wide.nstm[1..].iter().all(|&v| v == -1));
        let medium_retry = prepare_sfnn_fast_batch_from_board_features("halfkahm2_cyf", &data, &cfg, None,
            medium, CYF_INPUTS, CYF_MAX_ACTIVE);
        assert_eq!(medium_retry.layout.max_active, 200);
        assert_eq!(medium_retry.stm[199], 199);
        assert_eq!(medium_retry.nstm[199], 0);
        assert_eq!(medium_retry.weights[1], 0.0);
        let medium_reference = prepare_sfnn_fast_batch_with_compact_bound("halfkahm2_cyf", &data, None, &cfg, None,
            medium, CYF_INPUTS, CYF_MAX_ACTIVE, 256, Default::default(), None);
        assert_eq!(medium_retry.stm, medium_reference.stm);
        assert_eq!(medium_retry.nstm, medium_reference.nstm);
        assert_eq!(medium_retry.buckets, medium_reference.buckets);
        assert_eq!(medium_retry.targets, medium_reference.targets);
        assert_eq!(medium_retry.weights, medium_reference.weights);
        let retry = prepare_sfnn_fast_batch_from_board_features("halfkahm2_cyf", &data, &cfg, None,
            crowded, CYF_INPUTS, CYF_MAX_ACTIVE);
        assert_eq!(retry.layout.max_active, CYF_MAX_ACTIVE);
        assert_eq!(retry.stm[299], 299);
        assert_eq!(retry.nstm[299], 0);
        assert_eq!(retry.weights[1], 0.0);
    }

    #[test]
    #[ignore = "requires real HCPE fixture and large validation batch"]
    fn compact_cyf_real_batch_matches_full() {
        use crate::game::inputs::{CYF_INPUTS, CYF_MAX_ACTIVE, fill_halfkahm2_cyf_indices};
        let path = std::env::var("BULLETOU_SFNN2_TEST_TEACHER").unwrap();
        let loader = HcpeDataLoader::new_concat_multiple(&[path.as_str()], 8, (|_| true) as fn(&PackedSfenValue) -> bool)
            .with_buffer_records(65_536).with_loader_threads(1).with_single_epoch(true);
        let mut data = Vec::new();
        loader.map_chunks(0, |chunk| { data.extend_from_slice(chunk); data.len() >= 65_536 });
        data.truncate(65_536);
        assert_eq!(data.len(), 65_536);
        let mut config = sfnn_config(); config.batch_size = data.len(); config.threads = 1;
        let full = prepare_sfnn_fast_batch_from_board_features("halfkahm2_cyf", &data, &config, None,
            fill_halfkahm2_cyf_indices, CYF_INPUTS, CYF_MAX_ACTIVE);
        config.compact_sparse = true; config.threads = 4;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let compact = prepare_sfnn_fast_batch_with_compact_bound("halfkahm2_cyf", &data, None, &config, Some(&pool),
            fill_halfkahm2_cyf_indices, CYF_INPUTS, CYF_MAX_ACTIVE, 96, Default::default(), None);
        let stride = compact.layout.max_active;
        assert!((1..=256).contains(&stride));
        assert_eq!(compact.targets, full.targets); assert_eq!(compact.weights, full.weights);
        assert_eq!(compact.buckets, full.buckets);
        for i in 0..data.len() {
            for (a,b) in [(&compact.stm,&full.stm),(&compact.nstm,&full.nstm)] {
                let expected = &b[i*CYF_MAX_ACTIVE..(i+1)*CYF_MAX_ACTIVE];
                assert_eq!(&a[i*stride..(i+1)*stride], &expected[..stride], "position {i}");
                assert!(expected[stride..].iter().all(|&v| v == -1), "position {i}");
            }
        }
    }

    fn tmp_teacher_path(name: &str, ext: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("bulletou_teacher_batch_test_{name}"));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join(format!("teacher.{ext}"));
        fs::write(&path, b"").unwrap();
        path
    }

    fn write_tiny_pack(path: &std::path::Path) {
        let mut bytes = Vec::new();
        bytes.push(1); // hirate start position
        for (move16, eval) in [
            (59u16 | (60u16 << 7), 10i16),
            (21u16 | (20u16 << 7), -20i16),
            (14u16 | (15u16 << 7), 30i16),
            (66u16 | (65u16 << 7), -40i16),
        ] {
            bytes.extend_from_slice(&move16.to_le_bytes());
            bytes.extend_from_slice(&eval.to_le_bytes());
        }
        bytes.extend_from_slice(&(1u16 | (1u16 << 7)).to_le_bytes()); // black-win end marker
        bytes.push(0); // reason
        fs::write(path, bytes).unwrap();
    }

    fn config() -> HalfkpTeacherBatchConfig<'static> {
        HalfkpTeacherBatchConfig {
            teacher: "missing.hcpe",
            batch_size: 2,
            batch_index: 0,
            dataloader_resume_pos: None,
            buffer_mb: 1,
            loader_threads: 1,
            threads: 1,
            queue_depth: 1,
            lambda: 1.0,
            scale: 400.0,
            win_rate_model: false,
            wrm_target: WinRateModelTargetParams::DEFAULT,
            ft_factorize: false,
            score_drop_abs: Some(32_000),
            teacher_shuffle_buffer_batches: 0,
            teacher_shuffle_seed: 0,
            profile_prepare: false,
        }
    }

    fn sfnn_config() -> SfnnTeacherBatchConfig<'static> {
        SfnnTeacherBatchConfig {
            skip_in_check: false,
            refill_score_drop_abs: None,
            teacher: "missing.hcpe",
            batch_size: 2,
            batch_index: 0,
            dataloader_resume_pos: None,
            layerstack_bucket: ShogiSfnnLayerStackBucketKind::KingRank9,
            buffer_mb: 1,
            loader_threads: 1,
            threads: 1,
            queue_depth: 2,
            lambda: 1.0,
            scale: 400.0,
            win_rate_model: false,
            wrm_target: WinRateModelTargetParams::DEFAULT,
            hard_progress_params: None,
            score_drop_abs: Some(32_000),
            teacher_shuffle_buffer_batches: 0,
            teacher_shuffle_seed: 0,
            profile_prepare: false, compact_sparse: false,
        }
    }

    fn write_tiny_psv(path: &std::path::Path, records: usize) {
        let mut bytes = Vec::new();
        for i in 0..records {
            let mut psv = PackedSfenValue::default();
            psv.as_bytes_mut()[32..34].copy_from_slice(&(i as i16).to_le_bytes());
            bytes.extend_from_slice(psv.as_bytes());
        }
        fs::write(path, bytes).unwrap();
    }

    #[test]
    fn halfkahm_teacher_batches_use_fixed_progress_and_preserve_features() {
        use crate::game::inputs::{ShogiHalfKaHm1, ShogiHalfKaHm2};
        use crate::game::outputs::{ShogiSfnnHandBucketKind, ShogiSfnnKingBucketKind, ShogiSfnnProgressBucketKind};

        fn check<I: SparseInputType<RequiredDataType = PackedSfenValue> + Send + Copy>(
            input: I, label: &'static str, data: &[PackedSfenValue], path: &std::path::Path,
        ) {
            for queue_depth in [1, 2] {
                for win_rate_model in [false, true] {
                    let mut cfg = sfnn_config();
                    cfg.teacher = path.to_str().unwrap();
                    cfg.batch_size = data.len();
                    cfg.threads = 2;
                    cfg.queue_depth = queue_depth;
                    cfg.lambda = 0.4;
                    cfg.win_rate_model = win_rate_model;
                    cfg.layerstack_bucket = ShogiSfnnLayerStackBucketKind::new(
                        ShogiSfnnHandBucketKind::None, ShogiSfnnKingBucketKind::KingRank9,
                        ShogiSfnnProgressBucketKind::Progress8,
                    );
                    let mut progress = ShogiSfnnProgressQ16Params::zero();
                    progress.weights_q16.fill(65536);
                    cfg.hard_progress_params = Some(progress.clone());
                    let loader = MemoryDataLoader::new(Arc::from(data.to_vec()), data.len(), "reference");
                    let generic = DefaultDataLoader::new(
                        input, ShogiSfnnLayerStackBucket::new(cfg.layerstack_bucket),
                        (|_, blend| blend) as fn(&PackedSfenValue, f32) -> f32,
                        None, false, cfg.scale, cfg.score_drop_abs, loader,
                    ).with_win_rate_model_target(cfg.win_rate_model, cfg.wrm_target);
                    let reference = FastBatchHost::from(generic.prepare(data, cfg.threads, 1.0 - cfg.lambda));
                    let mut got = None;
                    for_each_sfnn_teacher_fast_batch(input, label, &cfg, 1, |batch| {
                        got = Some(batch.batch);
                        Ok::<(), String>(())
                    }).unwrap();
                    let got = got.unwrap();
                    assert_eq!(got.stm, reference.stm);
                    assert_eq!(got.nstm, reference.nstm);
                    assert_eq!(got.weights, reference.weights);
                    for (&a, &b) in got.targets.iter().zip(&reference.targets) {
                        assert!((a-b).abs() < 1e-6, "target {a} vs {b}");
                    }
                    assert!(got.progress.is_none());
                    for (sample, &bucket) in got.buckets.iter().enumerate() {
                        let expected = cfg.layerstack_bucket.bucket_from_board_with_progress_params(
                            &data[sample].decode(), Some(&progress));
                        assert_eq!(bucket as usize, expected);
                        assert_eq!(bucket % 8, 7, "positive progress weights must not silently use bucket 4");
                    }
                    cfg.hard_progress_params = None;
                    let mut deferred = None;
                    for_each_sfnn_teacher_fast_batch(input, label, &cfg, 1, |batch| {
                        deferred = Some(batch.batch);
                        Ok::<(), String>(())
                    }).unwrap();
                    assert!(deferred.unwrap().progress.is_some());
                }
            }
        }
        let path = tmp_teacher_path("halfkahm_progress", "pack");
        write_tiny_pack(&path);
        let loader = ShogiPackLoader::new(path.to_str().unwrap(), 1, |_| true).with_buffer_records(4);
        let mut data = Vec::new();
        loader.map_chunks(0, |chunk| { data.extend_from_slice(chunk); true });
        assert_eq!(data.len(), 4);
        check(ShogiHalfKaHm1, "halfkahm1", &data, &path);
        check(ShogiHalfKaHm2, "halfkahm2", &data, &path);
        // The pack loader prefetches on background threads; do not remove its
        // tiny fixture while a reader may still hold it open.
    }

    #[test]
    fn fixed_progress_parallel_preparation_matches_feature_index_reference() {
        use crate::game::outputs::{
            ShogiSfnnHandBucketKind, ShogiSfnnKingBucketKind, ShogiSfnnProgressBucketKind,
            shogi_sfnn_progress_0_to_255_from_sum_q16,
        };

        fn fill_in_pool(board: &ShogiBoard, stm: &mut [i32], nstm: &mut [i32]) -> (usize, usize) {
            assert!(rayon::current_thread_index().is_some(), "fixed progress must prepare in the Rayon pool");
            fill_halfka2_feature_indices_from_board(board, stm, nstm)
        }

        let path = tmp_teacher_path("fixed_progress_parallel", "pack");
        write_tiny_pack(&path);
        let loader = ShogiPackLoader::new(path.to_str().unwrap(), 1, |_| true).with_buffer_records(4);
        let mut data = Vec::new();
        loader.map_chunks(0, |batch| {
            data.extend_from_slice(batch);
            true
        });
        assert_eq!(data.len(), 4);
        let data = data.repeat(5); // uneven chunks with three preparation threads
        let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
        let mut params = ShogiSfnnProgressQ16Params::zero();
        for (i, weight) in params.weights_q16.iter_mut().enumerate() {
            *weight = ((i * 97 % 1001) as i32 - 500) * 64;
        }
        let input = ShogiHalfKa2;
        for progress_kind in [
            ShogiSfnnProgressBucketKind::Progress4,
            ShogiSfnnProgressBucketKind::Progress8,
            ShogiSfnnProgressBucketKind::Progress16,
        ] {
            for hand_kind in [ShogiSfnnHandBucketKind::None, ShogiSfnnHandBucketKind::Hand256] {
                let mut config = sfnn_config();
                config.layerstack_bucket =
                    ShogiSfnnLayerStackBucketKind::new(hand_kind, ShogiSfnnKingBucketKind::KingRank9, progress_kind);
                let reference = prepare_sfnn_fast_batch_from_board_features(
                    "halfka2",
                    &data,
                    &config,
                    None,
                    fill_halfka2_feature_indices_from_board,
                    input.num_inputs(),
                    input.max_active(),
                );
                let progress = reference.progress.as_ref().unwrap();
                for bias in [-5 * 65536, 0, 5 * 65536] {
                    params.weights_q16.fill(bias);
                    config.hard_progress_params = Some(params.clone());
                    config.threads = 3;
                    let parallel = prepare_sfnn_fast_batch_from_board_features(
                        "halfka2",
                        &data,
                        &config,
                        Some(&pool),
                        fill_in_pool,
                        input.num_inputs(),
                        input.max_active(),
                    );
                    config.threads = 1;
                    let serial = prepare_sfnn_fast_batch_from_board_features(
                        "halfka2",
                        &data,
                        &config,
                        None,
                        fill_halfka2_feature_indices_from_board,
                        input.num_inputs(),
                        input.max_active(),
                    );
                    assert!(parallel.progress.is_none());
                    parallel.validate().unwrap();
                    assert_eq!(parallel.stm, reference.stm);
                    assert_eq!(parallel.nstm, reference.nstm);
                    assert_eq!(parallel.targets, reference.targets);
                    assert_eq!(parallel.weights, reference.weights);
                    assert_eq!(parallel.buckets, serial.buckets);
                    let count = config.layerstack_bucket.progress_bucket_count();
                    for (i, indices) in progress.active_indices.chunks_exact(progress.max_active).enumerate() {
                        let sum = indices
                            .iter()
                            .filter(|&&idx| idx >= 0)
                            .fold(0i64, |sum, &idx| sum + i64::from(params.weights_q16[idx as usize]));
                        let value = shogi_sfnn_progress_0_to_255_from_sum_q16(sum);
                        let expected = progress.base_buckets[i] as usize * count
                            + shogi_sfnn_progress_bucket_from_value(value, count);
                        assert_eq!(parallel.buckets[i] as usize, expected);
                    }
                }
            }
        }
        fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }

    fn check_filter_positions() -> (PackedSfenValue, PackedSfenValue) {
        let mut check = PackedSfenValue::default();
        // Black king 17, white king 76, white pawn 16. Rest in the piece box.
        check.as_bytes_mut()[0] = 34;
        check.as_bytes_mut()[1] = 76;
        for bit in [31, 34].into_iter().chain((98..256).step_by(3)) {
            check.as_bytes_mut()[bit / 8] |= 1 << (bit % 8);
        }
        let mut quiet = check;
        quiet.as_bytes_mut()[0] |= 1;
        assert!(check.decode().in_check());
        assert!(!quiet.decode().in_check());
        (check, quiet)
    }

    #[test]
    fn filter_preserves_order_and_cursor_across_batch_and_chunk_boundaries() {
        use crate::value::loader::MemoryDataLoader;
        let (check, quiet) = check_filter_positions();
        let rows: Arc<[PackedSfenValue]> = (0..2049).map(|i| {
            let mut p = if (60..200).contains(&i) || i % 5 == 0 { check } else { quiet };
            let score = if i % 13 == 0 { -4144 } else if i % 17 == 0 { 4144 } else { i as i16 };
            p.as_bytes_mut()[32..34].copy_from_slice(&score.to_le_bytes());
            p
        }).collect();
        let expected: Vec<_> = rows.iter().enumerate()
            .filter(|(_, p)| p.score().unsigned_abs() < 4144 && !p.decode().in_check())
            .map(|(i, p)| (i + 1, p.score())).collect();
        for (batch_size, chunk_size) in [(63, 137), (64, 64), (65, 61), (193, 512)] {
            let mut cfg = sfnn_config();
            cfg.batch_size = batch_size;
            cfg.skip_in_check = true;
            cfg.refill_score_drop_abs = Some(4144);
            cfg.compact_sparse = true;
            cfg.queue_depth = 2;
            cfg.threads = 2;
            let loader = check_filter(MemoryDataLoader::new(rows.clone(), chunk_size, "fixture"),
                &cfg, "halfkahm2_cyf_threat_symdedup", rows.len() as u64, false).unwrap();
            let mut batches = expected.chunks_exact(batch_size);
            loader.map_chunks(0, |batch| {
                let want = batches.next().unwrap();
                assert!(batch.iter().map(|p| p.score()).eq(want.iter().map(|r| r.1)));
                assert_eq!(loader.consumed.load(Ordering::Acquire), want.last().unwrap().0);
                if let Some(slot) = &loader.decoded {
                    let cache = slot.lock().unwrap();
                    assert!(cache.rows.iter().map(|&i| cache.storage[i].score).eq(want.iter().map(|r| r.1)));
                }
                false
            });
            assert_eq!(batches.len(), 0);
        }
    }

    #[test]
    fn parallel_single_pass_retains_tail_and_reports_raw_end() {
        let (check, quiet) = check_filter_positions();
        let a = tmp_teacher_path("parallel_tail_a", "bin");
        let b = tmp_teacher_path("parallel_tail_b", "psv");
        let rows = [quiet, check, quiet, quiet, check, quiet, quiet];
        for (path, slice) in [(&a, &rows[..3]), (&b, &rows[3..])] {
            fs::write(path, slice.iter().flat_map(|p| p.as_bytes().iter().copied()).collect::<Vec<_>>()).unwrap();
        }
        let name = serde_json::json!([a, b]).to_string();
        let mut cfg = sfnn_config();
        cfg.teacher = &name;
        let read = |cfg: &SfnnTeacherBatchConfig, count| {
            let mut got = Vec::new();
            for_each_sfnn_teacher_fast_batch_single_epoch(ShogiHalfKa2, "halfka2", cfg, count, |sample| {
                got.push((sample.batch.layout.batch_size, sample.dataloader_pos.unwrap().byte_offset));
                Ok::<(), String>(())
            }).unwrap();
            got
        };
        for depth in [1, 3] {
            cfg.queue_depth = depth;
            cfg.dataloader_resume_pos = None;
            cfg.skip_in_check = false;
            let unfiltered = read(&cfg, 10);
            cfg.skip_in_check = true;
            let filtered = read(&cfg, 10);
            assert_eq!((unfiltered, filtered), (
                vec![(2, 80), (2, 160), (2, 240), (1, 0)],
                vec![(2, 120), (2, 240), (1, 0)],
            ));
            assert_eq!(read(&cfg, 1), [(2, 120)]);
            cfg.dataloader_resume_pos = Some(TeacherDataloaderPos { byte_offset: 120, plies: 0 });
            assert_eq!(read(&cfg, 10), [(2, 240), (1, 0)]);
        }
        fs::remove_file(a).unwrap();
        fs::remove_file(b).unwrap();
    }

    #[test]
    fn parallel_compact_teacher_stop_resume_matches_continuous_batches() {
        let (check, quiet) = check_filter_positions();
        let paths = ["a", "b", "c"].map(|id| tmp_teacher_path(&format!("compact_{id}"), "psv"));
        let name = serde_json::json!(paths).to_string();
        let mut cfg = sfnn_config();
        cfg.teacher = &name;
        cfg.skip_in_check = true;
        cfg.refill_score_drop_abs = Some(4144);
        cfg.compact_sparse = true;
        cfg.batch_size = 3;
        cfg.threads = 2;
        cfg.queue_depth = 4;
        let input = crate::game::inputs::ShogiHalfKaHm2CyfOptions::full_threat(true);
        let label = "halfkahm2_cyf_threat_symdedup";
        let write = |path: &std::path::Path, rows: &[PackedSfenValue]| {
            fs::write(path, rows.iter().flat_map(|p| p.as_bytes().iter().copied()).collect::<Vec<_>>()).unwrap();
        };
        let mut dropped = quiet;
        dropped.as_bytes_mut()[32..34].copy_from_slice(&(-4144i16).to_le_bytes());
        let mut other = quiet;
        other.as_bytes_mut()[0] = 43;
        other.as_bytes_mut()[32] = 99;
        write(&paths[0], &[quiet, check, other]);
        write(&paths[1], &[dropped, check]);
        write(&paths[2], &[other, quiet, dropped, other, check]);
        let collect = |cfg: &SfnnTeacherBatchConfig, limit: usize, interrupt: bool| {
            let mut out = Vec::new();
            let result = for_each_sfnn_teacher_fast_batch(input, label, cfg, limit, |s| {
                out.push((s.batch.stm.clone(), s.batch.nstm.clone(), s.batch.targets.clone(),
                    s.batch.weights.clone(), s.dataloader_pos.unwrap().byte_offset));
                if interrupt && out.len() == 2 { return Err("stop test"); }
                Ok(())
            });
            if interrupt {
                assert!(result.unwrap_err().to_string().contains("stop test"));
            } else {
                assert_eq!(result.unwrap(), limit);
            }
            out
        };
        let full = collect(&cfg, 9, false);
        assert_eq!(full.iter().take(5).map(|b| b.4).collect::<Vec<_>>(), [240, 40, 280, 120, 360]);
        let first = collect(&cfg, 100, true);
        assert_eq!(first, full[..2]);
        cfg.dataloader_resume_pos = Some(TeacherDataloaderPos { byte_offset: first[1].4, plies: 0 });
        assert_eq!(collect(&cfg, 7, false), full[2..]);
        cfg.dataloader_resume_pos = None;
        let mut sizes = Vec::new();
        for_each_sfnn_teacher_fast_batch_single_epoch(input, label, &cfg, 10, |s| {
            sizes.push((s.batch.layout.batch_size, s.dataloader_pos.unwrap().byte_offset));
            Ok::<(), String>(())
        }).unwrap();
        assert_eq!(sizes, [(3, 240), (2, 0)]);
        for path in &paths { write(path, &[check, dropped]); }
        assert!(for_each_sfnn_teacher_fast_batch(input, label, &cfg, 1, |_| -> Result<(), String> {
            panic!("all records must be rejected")
        }).is_err());
        for path in paths { fs::remove_file(path).unwrap(); }
    }

    #[test]
    fn parallel_reader_failure_does_not_emit_an_incomplete_training_batch() {
        let (_, quiet) = check_filter_positions();
        for depth in [1, 4] {
            let a = tmp_teacher_path("parallel_active", "bin");
            let b = tmp_teacher_path("parallel_interrupted", "psv");
            for path in [&a, &b] { fs::write(path, quiet.as_bytes()).unwrap(); }
            let name = serde_json::json!([a, b]).to_string();
            let mut cfg = sfnn_config();
            cfg.teacher = &name;
            cfg.queue_depth = depth;
            cfg.batch_size = 3;
            let mut count = 0;
            let result = for_each_sfnn_halfka2_teacher_fast_batch(&cfg, 100, |sample| {
                assert_eq!(sample.batch.layout.batch_size, 3);
                if count == 0 { fs::remove_file(&b).unwrap(); }
                count += 1;
                Ok::<(), String>(())
            });
            assert!((1..100).contains(&count));
            let error = result.unwrap_err().to_string();
            assert!(error.contains("parallel_interrupted"), "{error}");
            fs::remove_file(a).unwrap();
        }
    }

    #[test]
    fn parallel_teacher_filter_resumes_at_consumed_record() {
        let (check, quiet) = check_filter_positions();
        let mut dropped = quiet;
        dropped.as_bytes_mut()[32..34].copy_from_slice(&4144i16.to_le_bytes());
        let a = tmp_teacher_path("parallel_a", "bin");
        let b = tmp_teacher_path("parallel_b", "psv");
        for (path, rows) in [(&a, [quiet, check, quiet]), (&b, [dropped, quiet, quiet])] {
            fs::write(path, rows.iter().flat_map(|p| p.as_bytes().iter().copied()).collect::<Vec<_>>()).unwrap();
        }
        let name = serde_json::json!([a,b]).to_string();
        let mut cfg = sfnn_config();
        cfg.teacher = &name;
        cfg.skip_in_check = true;
        cfg.refill_score_drop_abs = Some(4144);
        for (start, expected) in [(None,[120,0,120]),(Some(120),[0,120,0])] {
            cfg.dataloader_resume_pos = start.map(|byte_offset| TeacherDataloaderPos { byte_offset, plies:0 });
            let mut got=Vec::new();
            for_each_sfnn_halfka2_teacher_fast_batch(&cfg,3,|batch| {
                got.push(batch.dataloader_pos.unwrap().byte_offset);
                Ok::<(), String>(())
            }).unwrap();
            assert_eq!(got,expected);
        }
        fs::remove_file(a).unwrap();
        fs::remove_file(b).unwrap();
    }

    #[test]
    fn skip_in_check_refills_and_resumes_at_raw_record() {
        let (check, quiet) = check_filter_positions();
        let path = tmp_teacher_path("skip_check", "bin");
        let write = |rows: &[PackedSfenValue]| {
            let bytes: Vec<_> = rows.iter().flat_map(|p| p.as_bytes().iter().copied()).collect();
            fs::write(&path, bytes).unwrap();
        };
        write(&[check, quiet, quiet, check, quiet, check, quiet, quiet]);
        let mut cfg = sfnn_config();
        cfg.teacher = path.to_str().unwrap();
        let read = |cfg: &SfnnTeacherBatchConfig, n| {
            let mut offsets = Vec::new();
            for_each_sfnn_halfka2_teacher_fast_batch(cfg, n, |b| {
                offsets.push(b.dataloader_pos.unwrap().byte_offset);
                Ok::<(), String>(())
            }).map(|_| offsets)
        };
        assert_eq!(read(&cfg, 1).unwrap(), [80]);
        cfg.skip_in_check = true;
        for depth in [1, 2] {
            cfg.queue_depth = depth;
            cfg.dataloader_resume_pos = None;
            assert_eq!(read(&cfg, 3).unwrap(), [120, 280, 80]);
            cfg.dataloader_resume_pos = Some(TeacherDataloaderPos { byte_offset: 120, plies: 0 });
            assert_eq!(read(&cfg, 2).unwrap(), [280, 80]);
        }
        let scored = |score: i16| {
            let mut p = quiet;
            p.as_bytes_mut()[32..34].copy_from_slice(&score.to_le_bytes());
            p
        };
        write(&[scored(-4144), scored(-4143), check, scored(4144), scored(4143), scored(i16::MIN), quiet, quiet]);
        cfg.refill_score_drop_abs = Some(4144);
        cfg.dataloader_resume_pos = None;
        assert_eq!(read(&cfg, 2).unwrap(), [200, 0]);
        cfg.dataloader_resume_pos = Some(TeacherDataloaderPos { byte_offset: 200, plies: 0 });
        assert_eq!(read(&cfg, 2).unwrap(), [0, 200]);
        cfg.dataloader_resume_pos = None;
        cfg.skip_in_check = false;
        assert_eq!(read(&cfg, 2).unwrap(), [120, 280]);
        cfg.skip_in_check = true;
        cfg.refill_score_drop_abs = None;
        // Compare the compact producer against an unfiltered stream of exactly
        // the accepted rows. Distinct kings and scores expose stale board order.
        let mut other = quiet;
        other.as_bytes_mut()[0] = 43;
        other.as_bytes_mut()[32] = 99;
        assert!(!other.decode().in_check());
        let collect = |cfg: &SfnnTeacherBatchConfig, n| {
            let mut rows = Vec::new();
            let input = crate::game::inputs::ShogiHalfKaHm2CyfOptions::full_threat(true);
            for_each_sfnn_teacher_fast_batch(input, "halfkahm2_cyf_threat_symdedup", cfg, n, |b| {
                rows.push((b.batch.stm.clone(), b.batch.nstm.clone(), b.batch.buckets.clone(),
                    b.batch.targets.clone(), b.dataloader_pos.unwrap().byte_offset));
                Ok::<(), String>(())
            }).unwrap();
            rows
        };
        cfg.compact_sparse = true;
        cfg.threads = 2;
        cfg.queue_depth = 2;
        cfg.dataloader_resume_pos = None;
        write(&[check, quiet, other, check, other, check, quiet, other]);
        let filtered = collect(&cfg, 3);
        assert_eq!(filtered.iter().map(|x| x.4).collect::<Vec<_>>(), [120,280,80]);
        cfg.dataloader_resume_pos = Some(TeacherDataloaderPos { byte_offset: 120, plies: 0 });
        assert_eq!(collect(&cfg, 2), filtered[1..]);
        cfg.dataloader_resume_pos = None;
        cfg.skip_in_check = false;
        write(&[quiet, other, other, quiet, other]);
        let mut reference = collect(&cfg, 3);
        for (a, b) in reference.iter_mut().zip(&filtered) { a.4 = b.4; }
        assert_eq!(filtered, reference);
        cfg.skip_in_check = true;
        // The first accepted board must survive a full ring of rejected rows.
        write(&[quiet, check, check, check, check, check, check, other]);
        let mut sparse = collect(&cfg, 1);
        assert_eq!(sparse[0].4, 0);
        sparse[0].4 = reference[0].4;
        assert_eq!(sparse[0], reference[0]);
        let checked_path = tmp_teacher_path("only_check", "bin");
        fs::write(&checked_path, check.as_bytes()).unwrap();
        cfg.teacher = checked_path.to_str().unwrap();
        cfg.dataloader_resume_pos = None;
        assert!(read(&cfg, 1).is_err());
    }

    #[test]
    fn packed_sfen_memory_cache_loads_psv_from_resume_position() {
        let path = tmp_teacher_path("memory_cache_psv", "bin");
        write_tiny_psv(&path, 5);
        let mut config = sfnn_config();
        config.teacher = Box::leak(path.to_string_lossy().into_owned().into_boxed_str());
        config.batch_size = 2;
        config.dataloader_resume_pos =
            Some(TeacherDataloaderPos { byte_offset: 2 * std::mem::size_of::<PackedSfenValue>() as u64, plies: 0 });

        let cache = load_packed_sfen_memory_teacher_cache(&config, 4).unwrap();

        assert_eq!(cache.len(), 4);
        assert_eq!(
            cache.dataloader_pos_after_batch(2, 0),
            Some(TeacherDataloaderPos { byte_offset: 4 * std::mem::size_of::<PackedSfenValue>() as u64, plies: 0 })
        );
        assert_eq!(
            cache.dataloader_pos_after_batch(2, 1),
            Some(TeacherDataloaderPos { byte_offset: std::mem::size_of::<PackedSfenValue>() as u64, plies: 0 })
        );
    }

    fn score_bin_index(score: i16) -> usize {
        (i32::from(score) - i32::from(i16::MIN)) as usize
    }

    #[test]
    fn default_target_fit_uses_plain_sigmoid_params() {
        let expected_scale = 1800.0f32;
        let mut bins = vec![ScoreWinrateOutcomeBin::default(); usize::from(u16::MAX) + 1];
        for score in (-1200..=1200).step_by(25) {
            let p = sigmoid_score_probability(score as f32, expected_scale);
            let count = 2000u32;
            let wins = (p * count as f32).round() as u32;
            let losses = count - wins;
            bins[score_bin_index(score as i16)] = ScoreWinrateOutcomeBin { wins, losses, draws: 0 };
        }

        let (scale, _, fitted) = fit_sigmoid_target_scale(&bins).unwrap();

        assert!(fitted);
        assert!((scale - expected_scale).abs() <= 2.0, "scale={scale}");
    }

    #[test]
    fn target_fit_ignores_draws() {
        let expected_scale = 1000.0f32;
        let mut decisive_bins = vec![ScoreWinrateOutcomeBin::default(); usize::from(u16::MAX) + 1];
        let mut draw_heavy_bins = vec![ScoreWinrateOutcomeBin::default(); usize::from(u16::MAX) + 1];
        for score in (-2000..=2000).step_by(25) {
            let p = sigmoid_score_probability(score as f32, expected_scale);
            let count = 2000u32;
            let wins = (p * count as f32).round() as u32;
            let losses = count - wins;
            let idx = score_bin_index(score as i16);
            decisive_bins[idx] = ScoreWinrateOutcomeBin { wins, losses, draws: 0 };
            // These draws would flatten the fitted curve badly if they were
            // treated as 0.5 labels. They must not affect target fitting.
            draw_heavy_bins[idx] = ScoreWinrateOutcomeBin { wins, losses, draws: 20_000 };
        }

        let (decisive_scale, decisive_bce, _) = fit_sigmoid_target_scale(&decisive_bins).unwrap();
        let (draw_heavy_scale, draw_heavy_bce, _) = fit_sigmoid_target_scale(&draw_heavy_bins).unwrap();

        assert!((decisive_scale - expected_scale).abs() <= 2.0, "decisive_scale={decisive_scale}");
        assert_eq!(draw_heavy_scale, decisive_scale);
        assert_eq!(draw_heavy_bce, decisive_bce);
    }

    #[test]
    fn score_winrate_bin_lower_uses_mathematical_floor_for_negative_scores() {
        assert_eq!(score_bin_lower(-1, 50), -50);
        assert_eq!(score_bin_lower(-50, 50), -50);
        assert_eq!(score_bin_lower(-51, 50), -100);
        assert_eq!(score_bin_lower(0, 50), 0);
        assert_eq!(score_bin_lower(49, 50), 0);
        assert_eq!(score_bin_lower(50, 50), 50);
    }

    #[test]
    fn config_rejects_zero_batch_size() {
        let mut config = config();
        config.batch_size = 0;
        let err = validate_config(&config).unwrap_err();
        assert!(err.to_string().contains("batch-size"));
    }

    #[test]
    fn config_rejects_invalid_lambda() {
        let mut config = config();
        config.lambda = 1.5;
        let err = validate_config(&config).unwrap_err();
        assert!(err.to_string().contains("lambda"));
    }

    #[test]
    fn zero_batch_count_does_not_touch_missing_teacher() {
        let visited = for_each_halfkp_teacher_fast_batch(&config(), 0, |_| Ok::<(), TeacherBatchError>(())).unwrap();
        assert_eq!(visited, 0);
    }

    #[test]
    fn sfnn_config_rejects_zero_batch_size() {
        let mut config = sfnn_config();
        config.batch_size = 0;
        let err = validate_sfnn_config(&config).unwrap_err();
        assert!(err.to_string().contains("batch-size"));
    }

    #[test]
    fn sfnn_zero_batch_count_does_not_touch_missing_teacher() {
        let visited =
            for_each_sfnn_halfka2_teacher_fast_batch(&sfnn_config(), 0, |_| Ok::<(), TeacherBatchError>(())).unwrap();
        assert_eq!(visited, 0);
    }

    #[test]
    fn hcpe_resume_rejects_nonzero_plies() {
        let path = tmp_teacher_path("hcpe_resume_rejects_nonzero_plies", "hcpe");
        let teacher = path.to_string_lossy().into_owned();
        let mut config = config();
        config.teacher = Box::leak(teacher.into_boxed_str());
        config.dataloader_resume_pos = Some(TeacherDataloaderPos { byte_offset: 0, plies: 1 });

        let err = for_each_halfkp_teacher_fast_batch(&config, 1, |_| Ok::<(), TeacherBatchError>(())).unwrap_err();
        assert!(err.to_string().contains("plies=0"));

        fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }

    #[test]
    fn hcpe_dataloader_pos_wraps_at_teacher_end() {
        let total_bytes = 10 * crate::value::loader::hcpe::HCPE_RECORD_SIZE as u64;
        let pos =
            hcpe_dataloader_pos_after_batch(8 * crate::value::loader::hcpe::HCPE_RECORD_SIZE as u64, total_bytes, 4, 0)
                .unwrap();
        assert_eq!(
            pos,
            TeacherDataloaderPos { byte_offset: 2 * crate::value::loader::hcpe::HCPE_RECORD_SIZE as u64, plies: 0 }
        );
    }

    #[test]
    fn psv_resume_offset_maps_to_record_position() {
        let record_size = std::mem::size_of::<PackedSfenValue>();
        let pos = TeacherDataloaderPos { byte_offset: (6 * record_size) as u64, plies: 0 };
        assert_eq!(fixed_record_resume_start_position("PSV", pos, record_size).unwrap(), 6);

        let bad_plies = TeacherDataloaderPos { byte_offset: 0, plies: 1 };
        assert!(
            fixed_record_resume_start_position("PSV", bad_plies, record_size)
                .unwrap_err()
                .to_string()
                .contains("plies=0")
        );

        let bad_alignment = TeacherDataloaderPos { byte_offset: 1, plies: 0 };
        assert!(
            fixed_record_resume_start_position("PSV", bad_alignment, record_size)
                .unwrap_err()
                .to_string()
                .contains("aligned")
        );

        let wrapped = fixed_record_dataloader_pos_after_batch(8, 10, record_size, 4, 0).expect("wrapped PSV position");
        assert_eq!(wrapped, TeacherDataloaderPos { byte_offset: (2 * record_size) as u64, plies: 0 });
    }

    #[test]
    fn pack_resume_position_roundtrips() {
        let path = tmp_teacher_path("pack_resume_position_roundtrips", "pack");
        write_tiny_pack(&path);
        let teacher = path.to_string_lossy().into_owned();
        let mut config = config();
        config.teacher = Box::leak(teacher.into_boxed_str());
        config.batch_size = 2;

        let first = load_halfkp_teacher_fast_batch(&config).unwrap();
        assert!(first.source.starts_with("Pack teacher batch 0"));
        assert_eq!(first.dataloader_pos, Some(TeacherDataloaderPos { byte_offset: 0, plies: 2 }));

        config.batch_index = 1;
        config.dataloader_resume_pos = first.dataloader_pos;
        let second = load_halfkp_teacher_fast_batch(&config).unwrap();
        assert!(second.source.starts_with("Pack teacher batch 1"));
        assert_eq!(second.dataloader_pos, Some(TeacherDataloaderPos { byte_offset: 0, plies: 4 }));

        fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }
}
