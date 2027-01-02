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
