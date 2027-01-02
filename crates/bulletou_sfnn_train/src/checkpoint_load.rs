//! Validate and load SFNNv20 numbered checkpoints.
use std::path::Path;
use bulletou_checkpoint::{is_complete_checkpoint_dir, parse_checkpoint_dir_name, read_dataloader_pos_file, split_log_csv_row};
use bulletou_cuda_cpp::{sfnn2_checkpoint, sfnn2_ft};
use bulletou_lib::{sfnn2_cursor, sfnn2_file};
use bulletou_sfnn_arch::ReferenceArch;
use crate::{ReferenceArgs, SavedCursor, input_identity, progress_fingerprint};
use crate::checkpoint_resume::CHECKPOINT_BATCHES_PER_SUPERBATCH;

pub fn load_numbered_checkpoint_impl(dir: &Path, args: &ReferenceArgs, packed_layout: Option<(usize, bool)>, saved_epoch_superbatches: impl Fn(&Path, usize) -> Option<usize>)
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
