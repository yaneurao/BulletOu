//! Settings-file option conversion.

mod cli_types;
pub use cli_types::{BackendKind, SfnnInitBiasMode, ValidationPositionCount, TestSampleMode, LrScheduleKind, OptimizerKind, QuantizedRoundMode, QuantizedTestMode, QuantizedCalibrateObjective};

pub fn bulletou_settings_json_value_to_args(
    path: &std::path::Path,
    key: &str,
    value: &serde_json::Value,
    out: &mut Vec<std::ffi::OsString>,
) -> Result<(), String> {
    if matches!(key, "ft_grad_keep_from_l1" | "ft-grad-keep-from-l1") && !value.is_boolean() {
        return Err("ft_grad_keep_from_l1 must be a boolean".into());
    }
    if matches!(key, "skip_in_check" | "skip-in-check") && !value.is_boolean() {
        return Err("skip_in_check must be a boolean".into());
    }
    if key == "settings_file" || key == "settings-file" {
        return Err("bulletou settings file cannot contain `settings_file`".to_string());
    }
    if key.is_empty()
        || !key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        || key.starts_with('-')
    {
        return Err(format!("{} has invalid option key `{key}`", path.display()));
    }
    let normalized = key.replace('_', "-");
    if normalized == "optimizer-weight-decay" { return Err("optimizer_weight_decay was removed; use ft_weight_decay, virtual_ft_weight_decay, dense_weight_decay and factorized_weight_decay".into()); }
    if matches!(normalized.as_str(), "sfnn-ft-lr-mult" | "sfnn-l1-lr-mult" | "sfnn-l2-lr-mult") {
        return Err(format!("{key} was removed; use ft_bucket_lr_mult and threat_lr_mult for FT feature groups"));
    }
    if matches!(normalized.as_str(), "sfnn-l1-revive-zero" | "sfnn-l2-revive-zero"
        | "sfnn-l1-revive-threshold" | "sfnn-l1-revive-zero-threshold"
        | "sfnn-l2-revive-threshold" | "sfnn-l2-revive-zero-threshold") {
        return Err(format!("{key} was removed; delete revive_zero and old saturation thresholds; use sfnn_l1_revive / sfnn_l2_revive with sfnn_l1_revive_contribution_threshold / sfnn_l2_revive_contribution_threshold = 0.01 (strictly below 1%); do not reuse 0.99"));
    }

    if normalized == "sfnn-init-l2-l3-glorot" {
        return Err("sfnn_init_l2_l3_glorot was removed; specify sfnn_init_l2_glorot and sfnn_init_l3_glorot separately".into());
    }
    let normalized = match normalized.as_str() {
        "ft-factorizer" => "sfnn-ft-factorizer",
        "sfnn-factorizer" => "sfnn-l1-factorizer",
        "sfnn-factorizer-alpha" => "sfnn-l1-factorizer-alpha",
        _ => &normalized,
    };
    let flag = format!("--{normalized}");
    let replacement = match flag.as_str() {
        "--no-ft-factorize" => Some("ft_factorizer"),
        "--no-save-epoch-end" => Some("save_epoch_end"),
        "--no-sfnn-factorized" => Some("sfnn_factorized"),
        "--no-resume" => Some("resume"),
        _ => None,
    };
    if let Some(replacement) = replacement {
        return Err(format!("{key} was removed; use {replacement} with the inverse boolean value"));
    }
    if matches!(flag.as_str(), "--sfnn-ft-factorizer" | "--sfnn-init-ft-shared-zero" | "--save-epoch-end" | "--sfnn-factorized" | "--resume" | "--sfnn-qat") {
        if let serde_json::Value::Bool(value) = value {
            out.push(flag.into());
            out.push(value.to_string().into());
            return Ok(());
        }
    }
    match value {
        serde_json::Value::Null => Ok(()),
        serde_json::Value::Bool(false) => Ok(()),
        serde_json::Value::Bool(true) => {
            out.push(std::ffi::OsString::from(flag));
            Ok(())
        }
        serde_json::Value::Number(number) => {
            out.push(std::ffi::OsString::from(flag));
            out.push(std::ffi::OsString::from(number.to_string()));
            Ok(())
        }
        serde_json::Value::String(text) => {
            out.push(std::ffi::OsString::from(flag));
            out.push(std::ffi::OsString::from(text));
            Ok(())
        }
        serde_json::Value::Array(_) | serde_json::Value::Object(_) => {
            Err(format!("{} option `{key}` must be null, bool, number, or string", path.display()))
        }
    }
}

/// Resolve an epoch-indexed settings value.
pub fn epoch_setting_value(value: &serde_json::Value, epoch: usize) -> Result<&serde_json::Value, String> {
    value.as_object().ok_or("epoch schedule must be an object")?.iter()
        .filter_map(|(key, value)| key.strip_prefix("epoch")?.parse::<usize>().ok().map(|e| (e, value)))
        .filter(|(e, _)| *e <= epoch).max_by_key(|(e, _)| *e).map(|(_, value)| value)
        .ok_or_else(|| format!("epoch schedule has no value at epoch {epoch}"))
}

pub fn bulletou_settings_json_args(path: &std::path::Path) -> Result<Vec<std::ffi::OsString>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|err| format!("failed to read --settings-file {}: {err}", path.display()))?;
    let root: serde_json::Value = serde_json::from_str(&text)
        .map_err(|err| format!("failed to parse --settings-file {} as JSON: {err}", path.display()))?;
    let root =
        root.as_object().ok_or_else(|| format!("--settings-file {} must contain a JSON object", path.display()))?;
    let mut out = Vec::new();
    let mut schedules = serde_json::Map::new();
    // Expand the scheduled shortcut to individual schedules. This keeps each
    // epoch self-contained even after startup resolves and applies epoch 1.
    let fp16_keys = ["sfnn_ft_fp16", "sfnn_ft_fp16_grad", "sfnn_ft_fp16_act", "sfnn_ft_fp16_moments"];
    let all_optim_schedule = root.iter().find(|(k, v)| k.replace('-', "_") == "all_optim" && v.is_object());
    if let Some((_, shortcut)) = all_optim_schedule {
        validate_epoch_setting("all_optim", shortcut)?;
        for key in fp16_keys {
            let individual = root.iter().find(|(k, _)| k.replace('-', "_") == key).map(|(_, v)| v);
            let mut epochs = std::collections::BTreeSet::new();
            for name in shortcut.as_object().unwrap().keys() { epochs.insert(name[5..].parse::<usize>().unwrap()); }
            if let Some(value) = individual {
                if value.is_object() {
                    validate_epoch_setting(key, value)?;
                    for name in value.as_object().unwrap().keys() { epochs.insert(name[5..].parse::<usize>().unwrap()); }
                } else if !value.is_boolean() {
                    return Err(format!("{key} must be true/false when all_optim is scheduled"));
                }
            }
            let mut combined = serde_json::Map::new();
            for epoch in epochs {
                let shortcut_enabled = epoch_setting_value(shortcut, epoch)?.as_bool().unwrap();
                let individual_enabled = match individual {
                    Some(v) if v.is_object() => epoch_setting_value(v, epoch)?.as_bool().unwrap(),
                    Some(v) => v.as_bool().unwrap(),
                    None => false,
                };
                combined.insert(format!("epoch{epoch}"), (shortcut_enabled || individual_enabled).into());
            }
            let combined = serde_json::Value::Object(combined);
            bulletou_settings_json_value_to_args(path, key, epoch_setting_value(&combined, 1)?, &mut out)?;
            schedules.insert(key.to_string(), combined);
        }
    }
    for (key, value) in root {
        // Preserve the array grouping in teacher.txt, epoch resolution and resume.
        let mut teacher_value;
        let value = if key == "teacher" {
            teacher_value = value.clone();
            let encode = |v: &mut serde_json::Value| -> Result<(), String> {
                if let Some(paths) = v.as_array() {
                    if paths.is_empty() || !paths.iter().all(|p| p.as_str().is_some_and(|p| !p.trim().is_empty())) {
                        return Err("teacher array requires nonempty paths".into());
                    }
                    *v = if paths.len() == 1 && !paths[0].as_str().unwrap().contains(',') {
                        paths[0].clone()
                    }
                        else { serde_json::Value::String(v.to_string()) };
                }
                Ok(())
            };
            if let Some(map) = teacher_value.as_object_mut() {
                for item in map.values_mut() { encode(item)?; }
            } else { encode(&mut teacher_value)?; }
            &teacher_value
        } else { value };
        let normalized_key = key.replace('-', "_");
        if all_optim_schedule.is_some() && (normalized_key == "all_optim" || fp16_keys.contains(&normalized_key.as_str())) {
            continue;
        }
        if value.is_object() {
            let key = key.replace('-', "_");
            let key = if key == "sfnn_ft_factorizer" { "ft_factorizer".to_string() } else { key };
            let key = if key == "sfnn_factorizer" { "sfnn_l1_factorizer".to_string() } else { key };
            validate_epoch_setting(&key, value)?;
            bulletou_settings_json_value_to_args(path, &key, epoch_setting_value_for(&key, value, 1)?, &mut out)?;
            schedules.insert(key, value.clone());
        } else {
            bulletou_settings_json_value_to_args(path, key, value, &mut out)?;
        }
    }
    if !schedules.is_empty() {
        out.push("--epoch-settings-json".into());
        out.push(serde_json::Value::Object(schedules).to_string().into());
    }
    Ok(out)
}

const EPOCH_SETTING_KEYS: &[&str] = &[
    "teacher",
    "superbatches", "save_rate", "warmup", "sfnn_qat", "sfnn_l1_revive_lr_suppress_sb",
    "sfnn_l1_revive_contribution_threshold", "sfnn_l2_revive_contribution_threshold",
    "sfnn_l1_revive", "sfnn_l2_revive", "sfnn_ft_revive", "sfnn_ft_revive_contribution_threshold", "sfnn_ft_revive_saturation_threshold", "sfnn_ft_revive_batches",
    "ft_factorizer", "all_optim",
    "sfnn_l1_factorizer",
    "ft_bucket_lr_mult", "threat_lr_mult", "ft_grad_keep", "ft_update_interval", "sfnn_l2_bias_lr_mult", "sfnn_l3_lr_mult",
    "sfnn_bn_affine_lr_multiplier",
    "sfnn_bn_qat", "sfnn_bn_qat_freeze_stats",
    "sfnn_ft_saturation_penalty", "sfnn_ft_saturation_rate", "sfnn_ft_saturation_patience",
    "lr", "lr_min", "batches_per_update", "sfnn_gptq", "sfnn_qat_l1", "sfnn_qat_ft", "sfnn_ft_fp16", "sfnn_ft_fp16_grad", "sfnn_ft_fp16_act", "sfnn_ft_fp16_moments", "sfnn_qat_l2", "sfnn_qat_l3", "sfnn_freeze_l1", "sfnn_l2_l3_center", "sfnn_l1_center", "sfnn_l1_effective_weight_clip",
    "sfnn_norm_loss_strength", "sfnn_saturation_penalty",
    "sfnn_saturation_threshold", "optimizer_weight_clip", "ft_weight_decay", "virtual_ft_weight_decay", "dense_weight_decay", "factorized_weight_decay",
    "bce_error_weight_k",
];

pub fn validate_epoch_setting(key: &str, value: &serde_json::Value) -> Result<(), String> {
    if matches!(key,"sfnn_l1_revive_zero" | "sfnn_l2_revive_zero" | "sfnn_l1_revive_threshold"
        | "sfnn_l1_revive_zero_threshold" | "sfnn_l2_revive_threshold" | "sfnn_l2_revive_zero_threshold") {
        return Err(format!("{key} was removed; use sfnn_l1_revive / sfnn_l2_revive and the corresponding revive_contribution_threshold = 0.01; do not reuse 0.99"));
    }
    if !EPOCH_SETTING_KEYS.contains(&key) {
        return Err(format!("epoch schedule is not supported for `{key}`; supported: {}", EPOCH_SETTING_KEYS.join(", ")));
    }
    let map = value.as_object().ok_or("epoch schedule must be an object")?;
    if !map.contains_key("epoch1") && !is_revival_setting(key) {
        return Err(format!("epoch schedule `{key}` requires epoch1"));
    }
    for (name, v) in map {
        let epoch = name.strip_prefix("epoch").and_then(|s| s.parse::<usize>().ok()).filter(|&e| e > 0);
        if epoch.is_none() || name != &format!("epoch{}", epoch.unwrap()) {
            return Err(format!("invalid epoch key `{name}` in `{key}`; use epoch1, epoch2, ..."));
        }
        if key == "teacher" {
            if !v.as_str().is_some_and(|path| !path.trim().is_empty()) {
                return Err(format!("teacher.{name} must be a nonempty path"));
            }
            continue;
        }
        if key == "ft_update_interval" && !matches!(v.as_u64(), Some(1 | 2 | 3 | 6)) {
            return Err(format!("ft_update_interval.{name} must be 1, 2, 3 or 6"));
        }
        if key == "ft_grad_keep" && !v.as_f64().is_some_and(|x| x.is_finite() && (0.05..=1.0).contains(&x)) {
            return Err(format!("ft_grad_keep.{name} must be in [0.05, 1.0]"));
        }
        if key == "sfnn_l1_factorizer" {
            if !matches!(v.as_str(), Some("axis" | "shared" | "pair")) {
                return Err("sfnn_l1_factorizer epoch schedule supports axis/shared/pair values".into());
            }
            continue;
        }
        if matches!(key, "save_rate" | "sfnn_l1_revive_lr_suppress_sb") && !v.as_u64().is_some_and(|n| usize::try_from(n).is_ok()) {
            return Err(format!("{key}.{name} must be a nonnegative integer"));
        }
        if matches!(key, "superbatches" | "sfnn_ft_revive_batches") && !v.as_u64().is_some_and(|n| n > 0 && usize::try_from(n).is_ok()) {
            return Err(format!("{key}.{name} must be a positive integer"));
        }
        let boolean = is_revival_setting(key) || matches!(key, "warmup" | "sfnn_qat" | "all_optim" | "ft_factorizer" | "sfnn_gptq" | "sfnn_bn_qat" | "sfnn_bn_qat_freeze_stats" | "sfnn_qat_l1" | "sfnn_qat_ft" | "sfnn_ft_fp16" | "sfnn_ft_fp16_grad" | "sfnn_ft_fp16_act" | "sfnn_ft_fp16_moments" | "sfnn_qat_l2" | "sfnn_qat_l3" | "sfnn_freeze_l1" | "sfnn_l2_l3_center" | "sfnn_l1_center" | "sfnn_l1_effective_weight_clip");
        if (boolean && !v.is_boolean()) || (!boolean && !v.is_number()) {
            return Err(format!("epoch schedule `{key}.{name}` requires {}", if boolean { "true/false" } else { "a number" }));
        }
    }
    if key == "ft_factorizer" {
        let mut entries: Vec<_> = map.iter().map(|(k,v)| (k[5..].parse::<usize>().unwrap(), v.as_bool().unwrap())).collect();
        entries.sort_by_key(|x| x.0);
        if entries.windows(2).any(|w| !w[0].1 && w[1].1) {
            return Err("ft_factorizer epoch schedule supports only true -> false (OFF -> ON is not supported)".into());
        }
    }
    Ok(())
}

fn is_revival_setting(key: &str) -> bool {
    matches!(key, "sfnn_l1_revive" | "sfnn_l2_revive" | "sfnn_ft_revive")
}

pub fn epoch_setting_value_for<'a>(key: &str, value: &'a serde_json::Value, epoch: usize) -> Result<&'a serde_json::Value, String> {
    match epoch_setting_value(value, epoch) {
        Err(_) if is_revival_setting(key) => Ok(&serde_json::Value::Bool(false)),
        result => result,
    }
}
