//! Checkpoint validation and metadata parsing shared across trainers.

/// CSV header for per-save `0NNN/learn.log`. The top-level
/// `<output>/summary-learn.csv` uses `SUMMARY_LEARN_LOG_HEADER` because
/// it drops `curr_batch`. Column meanings (13 total):
///
/// - `eval`: mirror of the output-dir name (`<eval-type>[-<arch>]`)
///   plus a `/<component>` suffix for multi-component eval types. For
///   NNUE eval types (single-component) the column holds the eval-type
///   joined with the architecture, e.g.
///   `NNUE_HALFKP-NNUE_halfkp_256x2_32_32`. For
///   KPPT-family eval types (which ignore `--arch`, three components
///   trained sequentially) it holds `KPPT/kk`, `KPPT/kkp`, `KPPT/kpp`
///   (or `KPP_KKPT/kk`, etc.).
/// - `epoch`: 1-indexed epoch counter within this run (`--max-epochs`).
/// - `superbatch`: 1-indexed superbatch within the current epoch.
///   Increments every internal superbatch boundary
///   (= `--positions-per-superbatch` rounded down to whole batches).
/// - `curr_batch`: 1-indexed batch counter within the current superbatch
///   (= the `curr_batch` field bullet records every 32 batches: 32, 64,
///   96, ...). Combine with `superbatch` for
///   `(superbatch - 1) * effective_batches_per_superbatch + curr_batch` to get
///   the total batch count.
/// - `test_value_accuracy` / `test_value_loss`: floating-point validation.
/// - `quantized_value_accuracy` / `quantized_value_loss`: quantized validation,
///   immediately following the floating-point metrics. Unmeasured values use `-`.
/// - `lr_start`: learning rate at the start of the row's interval.
/// - `lr_end`: learning rate used by the last batch in the row's interval.
/// - `lambda`: `--lambda` value at that point (constant per run), formatted
///   to three decimal places (`1.000`, `0.500`, ...).
/// - `positions`: cumulative number of teacher positions consumed so far
///   for this component, including positions from prior runs detected
///   in the existing top-level `summary-learn.csv` (resume-aware).
/// - `teacher`: the user's `--teacher` CLI value verbatim, RFC-4180
///   escaped (quoted if it contains a comma / quote / newline) so a
///   directory or comma-separated list is preserved as one CSV field.
pub const LEARN_LOG_HEADER: &str = "eval,epoch,superbatch,curr_batch,test_value_accuracy,test_value_loss,quantized_value_accuracy,quantized_value_loss,lr_start,lr_end,lambda,positions,teacher";

pub fn is_complete_checkpoint_dir(dir: &std::path::Path) -> bool {
    if dir.join("nn-export-pending-or-invalid.txt").exists() { return false; }
    if !std::fs::metadata(dir.join("state.bin")).is_ok_and(|m| m.is_file() && m.len() > 0) { return false; }
    let Ok(pos) = std::fs::read_to_string(dir.join("dataloader_pos.txt")) else { return false };
    if parse_dataloader_pos_text(&pos).is_err() { return false; }
    let Ok(log) = std::fs::read_to_string(dir.join("learn.log")) else { return false };
    let mut lines = log.lines();
    let Some(header) = lines.next() else { return false };
    let columns = match header.trim_end_matches('\r') {
        LEARN_LOG_HEADER => 13,
        "eval,epoch,superbatch,curr_batch,test_value_accuracy,test_value_loss,train_value_loss,lr_start,lr_end,lambda,positions,teacher" => 12,
        "eval,epoch,superbatch,curr_batch,test_value_accuracy,test_value_loss,train_value_loss,lr_start,lr_end,lambda,positions,quantized_value_accuracy,quantized_value_loss,teacher" => 14,
        _ => return false,
    };
    let mut position: Option<(usize, usize)> = None;
    for line in lines {
        if line.trim().is_empty() { continue; }
        let fields = split_log_csv_row(line);
        if fields.len() != columns { return false; }
        let (Ok(epoch), Ok(sb)) = (fields[1].parse::<usize>(), fields[2].parse::<usize>()) else { return false };
        position = Some(position.map_or((epoch, sb), |p| p.max((epoch, sb))));
    }
    let Some(position) = position else { return false };
    match dir.file_name().and_then(|name| name.to_str()).and_then(parse_checkpoint_dir_name) {
        Some(named_position) => position == named_position,
        None => true,
    }
}

pub fn checkpoint_dir_name(epoch: usize, superbatch: usize) -> String {
    format!("{epoch:04}-{superbatch:04}sb")
}

pub fn parse_checkpoint_dir_name(name: &str) -> Option<(usize, usize)> {
    let (epoch, sb) = name.strip_suffix("sb")?.split_once('-')?;
    if epoch.len() < 4 || sb.len() < 4 || !epoch.bytes().all(|b| b.is_ascii_digit())
        || !sb.bytes().all(|b| b.is_ascii_digit()) { return None; }
    Some((epoch.parse().ok()?, sb.parse().ok()?))
}

/// Split a single log row, retaining CSV quoting so fields can be reordered
/// without changing paths containing commas or escaped double quotes.
pub fn split_log_csv_row(line: &str) -> Vec<&str> {
    let mut fields = Vec::new();
    let mut quoted = false;
    let mut start = 0;
    for (index, ch) in line.char_indices() {
        match ch {
            '"' => quoted = !quoted,
            ',' if !quoted => {
                fields.push(&line[start..index]);
                start = index + 1;
            }
            _ => {}
        }
    }
    fields.push(&line[start..]);
    fields
}

pub fn read_dataloader_pos_file(path: &std::path::Path) -> Result<bulletou_lib::value::TeacherDataloaderPos, String> {
    let content = std::fs::read_to_string(path)
        .map_err(|err| format!("failed to read --initial-dataloader-pos {}: {err}", path.display()))?;
    parse_dataloader_pos_text(&content)
        .map_err(|err| format!("invalid --initial-dataloader-pos {}: {err}", path.display()))
}

pub fn parse_dataloader_pos_text(content: &str) -> Result<bulletou_lib::value::TeacherDataloaderPos, String> {
    let line = content.trim();
    if line.is_empty() {
        return Err("empty dataloader position file".to_string());
    }
    let (byte_offset, plies) = if let Some((off, plies)) = line.split_once(',') {
        let off = off.trim().parse::<u64>().map_err(|err| format!("invalid byte_offset `{}`: {err}", off.trim()))?;
        let plies = plies.trim().parse::<usize>().map_err(|err| format!("invalid plies `{}`: {err}", plies.trim()))?;
        (off, plies)
    } else {
        let off = line.parse::<u64>().map_err(|err| format!("invalid byte_offset `{line}`: {err}"))?;
        (off, 0)
    };
    Ok(bulletou_lib::value::TeacherDataloaderPos { byte_offset, plies })
}

pub const CHECKPOINT_EPOCH_SUPERBATCHES_NAME: &str = "epoch_superbatches.txt";

pub fn saved_epoch_superbatches(dir: &std::path::Path, epoch: usize) -> Option<usize> {
    if let Ok(text) = std::fs::read_to_string(dir.join(CHECKPOINT_EPOCH_SUPERBATCHES_NAME)) {
        if let Ok(n) = text.trim().parse::<usize>() { return Some(n); }
    }
    // Older checkpoints already preserve the settings used at save time.
    let settings: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dir.join("bulletou-settings.json")).ok()?).ok()?;
    let value = if epoch == 0 {
        settings.get("warmup_sb").or_else(|| settings.get("warmup-sb"))?
    } else {
        settings.get("superbatches")?
    };
    let value = if value.is_object() { bulletou_config::epoch_setting_value(value, epoch.max(1)).ok()? } else { value };
    usize::try_from(value.as_u64()?).ok()
}
