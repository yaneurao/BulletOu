//! Checkpoint validation and metadata parsing shared across trainers.

mod resume_signature;
pub use resume_signature::{resume_signature_without_line, resume_signature_normalize_defaults, resume_signature_for_match};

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

/// Reject interrupted or incomplete checkpoint payloads before automatic resume.
pub fn ensure_no_unusable_checkpoint_payloads(output_dir: &std::path::Path) -> std::io::Result<()> {
    let entries = match std::fs::read_dir(output_dir) {
        Ok(entries) => entries,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(err) => return Err(err),
    };
    for entry in entries {
        let path = entry?.path();
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else { continue };
        // A process can stop after writing state into the staging directory but
        // before publishing its final checkpoint name. Do not silently ignore it.
        if let Some((base, suffix)) = name.split_once(".tmp-") {
            let mut parts = suffix.split('-');
            let pid = parts.next().unwrap_or("");
            let attempt = parts.next();
            let valid_suffix = !pid.is_empty() && pid.bytes().all(|b| b.is_ascii_digit())
                && attempt.is_none_or(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
                && parts.next().is_none();
            if parse_checkpoint_dir_name(base).is_some() && valid_suffix
                && ["state.bin", "state.bin.tmp", "dataloader_pos.txt", "learn.log"]
                    .iter().any(|name| path.join(name).exists()) {
                return Err(std::io::Error::other(format!(
                    "checkpoint staging directory {} contains an interrupted save; refusing automatic resume or log changes; inspect and preserve its contents before moving it aside", path.display())));
            }
        }
        let started = ["state.bin", "dataloader_pos.txt", "learn.log", "nn.bin"]
            .iter().any(|name| path.join(name).exists());
        if (parse_checkpoint_dir_name(name).is_some() || name.parse::<usize>().is_ok())
            && started && !is_complete_checkpoint_dir(&path) {
            return Err(std::io::Error::other(format!(
                "checkpoint {} is incomplete or has invalid or mismatched metadata; refusing automatic resume or log changes", path.display())));
        }
    }
    Ok(())
}

/// Find the latest complete numbered checkpoint under `output_dir`.
///
/// A failed checkpoint save can leave a partial directory behind (for example
/// `state.bin` truncated by `ERROR_DISK_FULL`). Such directories are not
/// resumable, so auto-resume requires the checkpoint payload plus the metadata
/// files written after a successful save.
pub fn latest_complete_checkpoint_dir_raw(output_dir: &std::path::Path) -> Option<std::path::PathBuf> {
    let mut named = Vec::new();
    let mut legacy = Vec::new();
    for entry in std::fs::read_dir(output_dir).ok()?.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else { continue };
        if !is_complete_checkpoint_dir(&path) { continue; }
        if let Some(position) = parse_checkpoint_dir_name(name) {
            named.push((position, path));
        } else if let Ok(number) = name.parse::<usize>() {
            legacy.push((number, path));
        }
    }
    let latest_named = named.into_iter().max_by_key(|(position, _)| *position);
    let latest_legacy = legacy.into_iter().max_by_key(|(number, _)| *number)
        .and_then(|(_, path)| read_checkpoint_epoch_superbatch(&path).map(|position| (position, path)));
    latest_named.into_iter().chain(latest_legacy).max_by_key(|(position, _)| *position).map(|(_, path)| path)
}

/// Find the latest complete numbered subdirectory under `output_dir` and return
/// its `state.bin`. Returns `None` if no resumable checkpoint is found.
pub fn find_latest_state_bin_raw(output_dir: &std::path::Path) -> Option<std::path::PathBuf> {
    latest_complete_checkpoint_dir_raw(output_dir).map(|dir| dir.join("state.bin"))
}

pub fn latest_checkpoint_dir(output_dir: &std::path::Path) -> Option<std::path::PathBuf> {
    latest_complete_checkpoint_dir_raw(output_dir)
}

pub fn read_checkpoint_epoch_superbatch(dir: &std::path::Path) -> Option<(usize, usize)> {
    let content = std::fs::read_to_string(dir.join("learn.log")).ok()?;
    let mut latest: Option<(usize, usize)> = None;
    for line in content.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with("eval,") {
            continue;
        }
        let parts = split_log_csv_row(line);
        if parts.len() < 3 {
            continue;
        }
        let Ok(epoch) = parts[1].parse::<usize>() else { continue };
        let Ok(superbatch) = parts[2].parse::<usize>() else { continue };
        latest = Some(latest.map_or((epoch, superbatch), |current| current.max((epoch, superbatch))));
    }
    latest
}

pub fn latest_checkpoint_epoch_superbatch(output_dir: &std::path::Path) -> Option<(usize, usize)> {
    latest_complete_checkpoint_dir_raw(output_dir).and_then(|dir| read_checkpoint_epoch_superbatch(&dir))
}

pub const SUMMARY_LEARN_LOG_NAME: &str = "summary-learn.csv";

use bulletou_io::atomic_replace_file;

pub fn truncate_summary_log_after_checkpoint(
    output_dir: &std::path::Path,
    checkpoint_epoch_superbatch: (usize, usize),
) -> std::io::Result<usize> {
    use std::io::Write as _;
    let top = output_dir.join(SUMMARY_LEARN_LOG_NAME);
    let content = match std::fs::read_to_string(&top) {
        Ok(content) => content,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(err) => return Err(err),
    };
    let mut kept = Vec::new();
    let mut removed = 0usize;
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with("eval,") {
            kept.push(line.to_string());
            continue;
        }
        let parts: Vec<&str> = line.splitn(4, ',').collect();
        let keep = if parts.len() >= 3 {
            match (parts[1].parse::<usize>(), parts[2].parse::<usize>()) {
                (Ok(epoch), Ok(superbatch)) => (epoch, superbatch) <= checkpoint_epoch_superbatch,
                _ => true,
            }
        } else {
            true
        };
        if keep {
            kept.push(line.to_string());
        } else {
            removed += 1;
        }
    }
    if removed > 0 {
        // Keep the original even when later state decoding or GPU setup fails.
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default().as_nanos();
        let backup = output_dir.join(format!("summary-learn.before-rollback-{stamp}-{}.csv", std::process::id()));
        let mut file = std::fs::OpenOptions::new().write(true).create_new(true).open(&backup)?;
        file.write_all(content.as_bytes())?;
        file.sync_all()?;
        eprintln!("  summary before rollback saved to {}", backup.display());
        let mut output = kept.join("\n");
        output.push('\n');
        atomic_replace_file(&top, output.as_bytes())?;
    }
    Ok(removed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interrupted_checkpoint_staging_blocks_automatic_resume() {
        let root = std::env::temp_dir().join(format!("bulletou-staged-checkpoint-{}-{}", std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        let stage = root.join("0002-0324sb.tmp-123-0");
        std::fs::create_dir_all(&stage).unwrap();
        assert!(ensure_no_unusable_checkpoint_payloads(&root).is_ok());
        for filename in ["state.bin.tmp", "state.bin", "dataloader_pos.txt", "learn.log"] {
            let path = stage.join(filename);
            std::fs::write(&path, b"partial").unwrap();
            let err = ensure_no_unusable_checkpoint_payloads(&root).unwrap_err().to_string();
            assert!(err.contains("interrupted save") && err.contains("0002-0324sb.tmp-123-0"), "{err}");
            std::fs::remove_file(path).unwrap();
        }
        let unrelated = root.join("0002-0324sb.tmp-not-a-pid");
        std::fs::create_dir(&unrelated).unwrap();
        std::fs::write(unrelated.join("state.bin"), b"unrelated").unwrap();
        assert!(ensure_no_unusable_checkpoint_payloads(&root).is_ok());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn checkpoint_legacy_headers_and_bad_metadata_do_not_cause_silent_rollback() {
        use super::*;
        let root = std::env::temp_dir().join(format!("bulletou-checkpoint-audit-{}-{}", std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        std::fs::create_dir_all(&root).unwrap();
        let formats = [
            ("eval,epoch,superbatch,curr_batch,test_value_accuracy,test_value_loss,train_value_loss,lr_start,lr_end,lambda,positions,teacher", "E,1,1,1,-,-,-,0,0,1,1,t"),
            ("eval,epoch,superbatch,curr_batch,test_value_accuracy,test_value_loss,train_value_loss,lr_start,lr_end,lambda,positions,quantized_value_accuracy,quantized_value_loss,teacher", "E,1,1,1,-,-,-,0,0,1,1,-,-,t"),
            (LEARN_LOG_HEADER, "E,1,1,1,-,-,-,-,0,0,1,1,t"),
        ];
        let checkpoint = root.join("0001-0001sb");
        std::fs::create_dir_all(&checkpoint).unwrap();
        std::fs::write(checkpoint.join("state.bin"), b"state").unwrap();
        std::fs::write(checkpoint.join("dataloader_pos.txt"), b"0,0").unwrap();
        for (header, row) in formats {
            std::fs::write(checkpoint.join("learn.log"), format!("{header}\n{row}\n")).unwrap();
            assert!(is_complete_checkpoint_dir(&checkpoint));
            assert!(ensure_no_unusable_checkpoint_payloads(&root).is_ok());
        }
        std::fs::write(checkpoint.join("dataloader_pos.txt"), b"broken").unwrap();
        assert!(!is_complete_checkpoint_dir(&checkpoint));
        assert!(ensure_no_unusable_checkpoint_payloads(&root).is_err());
        std::fs::write(checkpoint.join("dataloader_pos.txt"), b"0,0").unwrap();
        std::fs::write(checkpoint.join("learn.log"), format!("{LEARN_LOG_HEADER}\nE,1,1,1,-,-,-,-,0,0,1,1,t\nE,9,9\n")).unwrap();
        assert!(!is_complete_checkpoint_dir(&checkpoint));
        assert!(ensure_no_unusable_checkpoint_payloads(&root).is_err());
        std::fs::write(checkpoint.join("learn.log"), format!("{LEARN_LOG_HEADER}\nE,1,1,1,-,-,-,-,0,0,1,1,t\n")).unwrap();
        let later = root.join("0001-0002sb");
        std::fs::create_dir_all(&later).unwrap();
        std::fs::write(later.join("state.bin"), b"state").unwrap();
        std::fs::write(later.join("dataloader_pos.txt"), b"0,0").unwrap();
        std::fs::write(later.join("learn.log"), format!("{LEARN_LOG_HEADER}\nE,1,1,1,-,-,-,-,0,0,1,1,t\n")).unwrap();
        assert!(!is_complete_checkpoint_dir(&later));
        assert!(ensure_no_unusable_checkpoint_payloads(&root).is_err());
        std::fs::write(later.join("learn.log"), b"corrupt").unwrap();
        assert!(ensure_no_unusable_checkpoint_payloads(&root).is_err());
        std::fs::remove_file(later.join("state.bin")).unwrap();
        assert!(ensure_no_unusable_checkpoint_payloads(&root).is_err());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn atomic_log_replacement_and_checkpoint_validation() {
        use super::*;
        let dir=std::env::temp_dir().join(format!("bulletou-atomic-{}-{}",std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        std::fs::create_dir_all(&dir).unwrap();
        let log=dir.join("learn.log");
        std::fs::write(&log,b"old").unwrap();
        atomic_replace_file(&log,b"new").unwrap();
        assert_eq!(std::fs::read(&log).unwrap(),b"new");
        std::fs::write(dir.join("state.bin"),b"state").unwrap();
        std::fs::write(dir.join("dataloader_pos.txt"),b"0,0").unwrap();
        assert!(!is_complete_checkpoint_dir(&dir));
        atomic_replace_file(&log,format!("{LEARN_LOG_HEADER}\nSFNN,1,2,1,-,-,-,-,0.1,0.1,1,64,teacher\n").as_bytes()).unwrap();
        assert!(is_complete_checkpoint_dir(&dir));
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(),3);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
