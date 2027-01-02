//! Checkpoint schedule and superbatch resume validation.
use std::path::Path;
use bulletou_schedule::GlobalCycle;

pub const CHECKPOINT_BATCHES_PER_SUPERBATCH: &str = "sfnn2-batches-per-superbatch.txt";

pub const CHECKPOINT_COMPLETED_SB: &str = "sfnn2-completed-superbatches.txt";

// Epoch lengths may change on resume. A local SB and the new schedule do
// not tell us how many superbatches the optimizer has actually seen.
pub fn restored_superbatches(dir: &Path, steps: u64, local: u64, fallback: impl FnOnce() -> u64) -> Result<u64, String> {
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

pub fn check_cycle_metadata(path: &Path, requested: Option<GlobalCycle>) -> Result<(), String> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use bulletou_schedule::WsdPhases;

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
}
