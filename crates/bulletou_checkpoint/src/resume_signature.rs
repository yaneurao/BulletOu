//! Normalize legacy checkpoint signatures before compatibility checks.

pub fn resume_signature_without_line(signature: &str, prefix: &str) -> String {
    let mut out = signature.lines().filter(|line| !line.starts_with(prefix)).collect::<Vec<_>>().join("\n");
    out.push('\n');
    out
}

pub fn resume_signature_normalize_defaults(signature: &str) -> String {
    let mut out = Vec::new();
    for line in signature.lines() {
        out.push(line.to_string());
    }

    fn ensure_line_after(out: &mut Vec<String>, prefix: &str, after_prefix: &str, line: &str) {
        if out.iter().any(|existing| existing.starts_with(prefix)) {
            return;
        }
        if let Some(index) = out.iter().position(|existing| existing.starts_with(after_prefix)) {
            out.insert(index + 1, line.to_string());
        } else {
            out.push(line.to_string());
        }
    }
    fn line_value(out: &[String], prefix: &str, fallback: &str) -> String {
        out.iter().find_map(|line| line.strip_prefix(prefix)).unwrap_or(fallback).to_string()
    }

    // Checkpoints without this field were trained with the hard-coded 1.98 limit.
    // Do not mislabel that setting as the new default (disabled).
    ensure_line_after(
        &mut out,
        "optimizer_weight_clip=",
        "optimizer_weight_decay=",
        &format!("optimizer_weight_clip={:.9}", 1.98_f32),
    );

    let has_teacher_shuffle_buffer_batches = out.iter().any(|line| line.starts_with("teacher_shuffle_buffer_batches="));
    let has_teacher_shuffle_seed = out.iter().any(|line| line.starts_with("teacher_shuffle_seed="));
    if !has_teacher_shuffle_buffer_batches {
        if let Some(index) = out.iter().position(|line| line.starts_with("positions_per_superbatch=")) {
            out.insert(index + 1, "teacher_shuffle_buffer_batches=0".to_string());
        }
    }
    if !has_teacher_shuffle_seed {
        if let Some(index) = out.iter().position(|line| line.starts_with("teacher_shuffle_buffer_batches=")) {
            out.insert(index + 1, "teacher_shuffle_seed=0".to_string());
        }
    }

    for line in &mut out {
        if let Some(value) = line.strip_prefix("no_ft_factorize=") {
            *line = match value.trim() {
                "true" => "ft_factorizer=false".to_string(),
                "false" => "ft_factorizer=true".to_string(),
                _ => line.clone(),
            };
        }
        if let Some(value) = line.strip_prefix("grad_accum_batches=") {
            *line = format!("batches_per_update={value}");
        }
        if let Some(value) = line.strip_prefix("sfnn_freeze_l1_sbs=") {
            if value.trim() == "0" {
                *line = "sfnn_freeze_l1=false".to_string();
            }
        }
        if line.starts_with("sfnn_factorizer=") && !line.contains("king_hand_pair=") {
            line.push_str(",king_hand_pair=0,king_progress_pair=0,hand_progress_pair=0");
        }
        if line.starts_with("sfnn_factorizer=") && !line.contains("progress_axis=") {
            if let Some(index) = line.find(",king_hand_pair=") {
                line.insert_str(index, ",progress_axis=0");
            } else {
                line.push_str(",progress_axis=0");
            }
        }
        if line.starts_with("sfnn_factorizer_alpha=") && !line.contains("pair=") {
            line.push_str(",pair=1.000000000");
        }
        if line.starts_with("sfnn_factorizer_alpha=") && !line.contains("progress_axis=") {
            if let Some(index) = line.find(",pair=") {
                line.insert_str(index, ",progress_axis=1.000000000");
            } else {
                line.push_str(",progress_axis=1.000000000");
            }
        }
        if let Some(value) = line.strip_prefix("sfnn_count_confidence=") {
            let value = if value == "ignored" { "0.000000000" } else { value };
            *line = format!("sfnn_residual_count_confidence={value}");
        }
    }
    ensure_line_after(&mut out, "batches_per_update=", "batch_size=", "batches_per_update=1");
    ensure_line_after(&mut out, "sfnn_dirty_bucket_update=", "batches_per_update=", "sfnn_dirty_bucket_update=false");
    ensure_line_after(&mut out, "win_rate_model=", "fv_scale=", "win_rate_model=false");
    ensure_line_after(&mut out, "quantized_validation_rate=", "validation_rate=", "quantized_validation_rate=save");
    ensure_line_after(
        &mut out,
        "quantized_validation_exact=",
        "quantized_validation_rate=",
        "quantized_validation_exact=false",
    );
    ensure_line_after(&mut out, "loss_bce_with_logits=", "win_rate_model=", "loss_bce_with_logits=false");
    ensure_line_after(&mut out, "loss=", "loss_bce_with_logits=", "loss=none");
    ensure_line_after(&mut out, "bce_error_weight_k=", "loss=", "bce_error_weight_k=0.000000000");
    ensure_line_after(&mut out, "loss_pow_exp=", "bce_error_weight_k=", "loss_pow_exp=2.000000000");
    ensure_line_after(&mut out, "wrm_nnue2score=", "loss_pow_exp=", "wrm_nnue2score=600.000000000");
    ensure_line_after(&mut out, "wrm_in_offset=", "wrm_nnue2score=", "wrm_in_offset=270.000000000");
    ensure_line_after(&mut out, "wrm_in_scaling=", "wrm_in_offset=", "wrm_in_scaling=340.000000000");
    ensure_line_after(&mut out, "wrm_target_offset=", "wrm_in_scaling=", "wrm_target_offset=270.000000000");
    ensure_line_after(&mut out, "wrm_target_scaling=", "wrm_target_offset=", "wrm_target_scaling=380.000000000");
    ensure_line_after(&mut out, "wrm_target_epsilon=", "wrm_target_scaling=", "wrm_target_epsilon=0.000000000");
    ensure_line_after(&mut out, "ft_factorizer=", "nnue_pytorch_init_scale=", "ft_factorizer=true");
    ensure_line_after(&mut out, "ft_factorizer_alpha=", "ft_factorizer=", "ft_factorizer_alpha=1.000000000");
    ensure_line_after(&mut out, "sfnn_init_bias=", "ft_factorizer_alpha=", "sfnn_init_bias=zero");
    ensure_line_after(&mut out, "sfnn_init_ft_glorot=", "sfnn_init_bias=", "sfnn_init_ft_glorot=false");
    ensure_line_after(&mut out, "sfnn_init=", "sfnn_init_ft_glorot=", "sfnn_init=legacy");
    ensure_line_after(&mut out, "sfnn_init_ft_shared_zero=", "sfnn_init_ft_glorot=", "sfnn_init_ft_shared_zero=true");
    ensure_line_after(&mut out, "sfnn_init_l2_glorot=", "sfnn_init_ft_shared_zero=", "sfnn_init_l2_glorot=false");
    ensure_line_after(&mut out, "sfnn_init_l3_glorot=", "sfnn_init_l2_glorot=", "sfnn_init_l3_glorot=false");
    ensure_line_after(&mut out, "sfnn_init_l1_glorot=", "sfnn_init_l3_glorot=", "sfnn_init_l1_glorot=false");
    ensure_line_after(&mut out, "sfnn_init_l1_shared_zero=", "sfnn_init_l1_glorot=", "sfnn_init_l1_shared_zero=false");
    ensure_line_after(&mut out, "sfnn_init_l2_l3_scale=", "sfnn_init_l3_glorot=", "sfnn_init_l2_l3_scale=0.500000000");
    ensure_line_after(&mut out, "sfnn_init_l2_scale=", "sfnn_init_l2_l3_scale=", "sfnn_init_l2_scale=0.500000000");
    ensure_line_after(&mut out, "sfnn_init_l3_scale=", "sfnn_init_l2_scale=", "sfnn_init_l3_scale=0.500000000");
    ensure_line_after(
        &mut out,
        "sfnn_factorizer_alpha=",
        "sfnn_factorizer=",
        "sfnn_factorizer_alpha=shared=1.000000000,king_axis=1.000000000,hand_axis=1.000000000,progress_axis=1.000000000,pair=1.000000000",
    );
    ensure_line_after(
        &mut out,
        "sfnn_factorizer_residual_decay=",
        "sfnn_factorizer_alpha=",
        "sfnn_factorizer_residual_decay=0.000000000",
    );
    ensure_line_after(&mut out, "sfnn_bucket_counts=", "sfnn_factorizer_residual_decay=", "sfnn_bucket_counts=none");
    ensure_line_after(&mut out, "sfnn_progress_bin=", "sfnn_bucket_counts=", "sfnn_progress_bin=none");
    ensure_line_after(
        &mut out,
        "sfnn_residual_count_decay=",
        "sfnn_bucket_counts=",
        "sfnn_residual_count_decay=0.000000000",
    );
    ensure_line_after(
        &mut out,
        "sfnn_residual_count_confidence=",
        "sfnn_residual_count_decay=",
        "sfnn_residual_count_confidence=0.000000000",
    );
    ensure_line_after(
        &mut out,
        "sfnn_residual_count_gate_confidence=",
        "sfnn_residual_count_confidence=",
        "sfnn_residual_count_gate_confidence=0.000000000",
    );
    ensure_line_after(
        &mut out,
        "sfnn_axis_count_confidence=",
        "sfnn_residual_count_gate_confidence=",
        "sfnn_axis_count_confidence=0.000000000",
    );
    let axis_count_confidence_default = line_value(&out, "sfnn_axis_count_confidence=", "0.000000000");
    ensure_line_after(
        &mut out,
        "sfnn_king_axis_count_confidence=",
        "sfnn_axis_count_confidence=",
        &format!("sfnn_king_axis_count_confidence={axis_count_confidence_default}"),
    );
    ensure_line_after(
        &mut out,
        "sfnn_hand_axis_count_confidence=",
        "sfnn_king_axis_count_confidence=",
        &format!("sfnn_hand_axis_count_confidence={axis_count_confidence_default}"),
    );
    ensure_line_after(
        &mut out,
        "sfnn_progress_axis_count_confidence=",
        "sfnn_hand_axis_count_confidence=",
        &format!("sfnn_progress_axis_count_confidence={axis_count_confidence_default}"),
    );
    ensure_line_after(
        &mut out,
        "sfnn_pair_count_confidence=",
        "sfnn_progress_axis_count_confidence=",
        "sfnn_pair_count_confidence=0.000000000",
    );
    let pair_count_confidence_default = line_value(&out, "sfnn_pair_count_confidence=", "0.000000000");
    ensure_line_after(
        &mut out,
        "sfnn_king_hand_pair_count_confidence=",
        "sfnn_pair_count_confidence=",
        &format!("sfnn_king_hand_pair_count_confidence={pair_count_confidence_default}"),
    );
    ensure_line_after(
        &mut out,
        "sfnn_king_progress_pair_count_confidence=",
        "sfnn_king_hand_pair_count_confidence=",
        &format!("sfnn_king_progress_pair_count_confidence={pair_count_confidence_default}"),
    );
    ensure_line_after(
        &mut out,
        "sfnn_hand_progress_pair_count_confidence=",
        "sfnn_king_progress_pair_count_confidence=",
        &format!("sfnn_hand_progress_pair_count_confidence={pair_count_confidence_default}"),
    );
    ensure_line_after(
        &mut out,
        "sfnn_saturation_penalty=",
        "sfnn_hand_progress_pair_count_confidence=",
        "sfnn_saturation_penalty=0.000000000",
    );
    ensure_line_after(
        &mut out,
        "sfnn_saturation_threshold=",
        "sfnn_saturation_penalty=",
        "sfnn_saturation_threshold=127.000000000",
    );
    ensure_line_after(&mut out, "warmup_sb=", "lr_min=", "warmup_sb=0");
    ensure_line_after(&mut out, "sfnn_norm_loss_strength=", "sfnn_saturation_penalty=", "sfnn_norm_loss_strength=0.000000000");
    ensure_line_after(&mut out, "sfnn_qat_l1=", "sfnn_saturation_threshold=", "sfnn_qat_l1=false");
    ensure_line_after(&mut out, "sfnn_l1_lr_mult=", "sfnn_qat_l1=", "sfnn_l1_lr_mult=1.000000000");
    ensure_line_after(&mut out, "sfnn_l1_initial_lr_suppress_sb=", "sfnn_l1_lr_mult=", "sfnn_l1_initial_lr_suppress_sb=0");
    ensure_line_after(&mut out, "sfnn_freeze_l1=", "sfnn_l1_initial_lr_suppress_sb=", "sfnn_freeze_l1=false");
    ensure_line_after(&mut out, "sfnn_update_scope=", "sfnn_freeze_l1=", "sfnn_update_scope=all");

    let mut normalized = out.join("\n");
    normalized.push('\n');
    normalized
}

pub fn resume_signature_for_match(signature: &str) -> String {
    let signature = resume_signature_normalize_defaults(signature);
    // The EMA update rate affects future batches, not the saved inference model.
    // Keep all other BN fields in the compatibility check.
    let signature = signature.lines().map(|line| {
        if line.starts_with("sfnn_bn=") || line.starts_with("nnue_bn=") {
            line.split(';').filter(|part| !part.starts_with("momentum=")).collect::<Vec<_>>().join(";")
        } else { line.to_owned() }
    }).collect::<Vec<_>>().join("\n") + "\n";
    // Retired experimental option: retain resume access to existing checkpoints,
    // but never accept it as a current CLI/JSON training option.
    let signature = resume_signature_without_line(&signature, "sfnn_l1_saturation_backward_alpha=");
    let signature = resume_signature_without_line(&signature, "sfnn_qat_consistency=");
    // QAT can be explicitly enabled/disabled for fine-tuning existing FP32 states.
    let signature = resume_signature_without_line(&signature, "sfnn_qat_l1=");
    let signature = resume_signature_without_line(&signature, "sfnn_qat_ft=");
    let signature = resume_signature_without_line(&signature, "sfnn_ft_fp16=");
    let signature = resume_signature_without_line(&signature, "sfnn_ft_fp16_grad=");
    let signature = resume_signature_without_line(&signature, "sfnn_ft_fp16_act=");
    let signature = resume_signature_without_line(&signature, "sfnn_ft_fp16_moments=");
    let signature = resume_signature_without_line(&signature, "sfnn_qat_l2=");
    let signature = resume_signature_without_line(&signature, "sfnn_qat_l3=");
    let signature = resume_signature_without_line(&signature, "sfnn_bn_qat=");
    let signature = resume_signature_without_line(&signature, "sfnn_bn_affine_lr_multiplier=");
    // Decay controls future updates and can change when resuming an existing checkpoint.
    let signature = resume_signature_without_line(&signature, "optimizer_weight_decay=");
    let signature = resume_signature_without_line(&signature, "ft_weight_decay=");
    let signature = resume_signature_without_line(&signature, "virtual_ft_weight_decay=");
    let signature = resume_signature_without_line(&signature, "dense_weight_decay=");
    let signature = resume_signature_without_line(&signature, "factorized_weight_decay=");
    let signature = resume_signature_without_line(&signature, "sfnn_ft_lr_mult=");
    let signature = resume_signature_without_line(&signature, "ft_bucket_lr_mult=");
    let signature = resume_signature_without_line(&signature, "threat_lr_mult=");
    let signature = resume_signature_without_line(&signature, "sfnn_l2_lr_mult=");
    let signature = resume_signature_without_line(&signature, "sfnn_l2_bias_lr_mult=");
    let signature = resume_signature_without_line(&signature, "sfnn_l3_lr_mult=");
    let signature = resume_signature_without_line(&signature, "sfnn_bn_qat_freeze_stats=");
    let signature = resume_signature_without_line(&signature, "sfnn_bn_l2_effective_weight_clip=");
    // Centering can be explicitly changed on resume; tensors remain folded.
    let signature = resume_signature_without_line(&signature, "sfnn_l2_l3_center=");
    let signature = resume_signature_without_line(&signature, "sfnn_l1_center=");
    let signature = resume_signature_without_line(&signature, "sfnn_l1_effective_weight_clip=");
    let signature = resume_signature_without_line(&signature, "sfnn_ft_saturation_penalty=");
    let signature = resume_signature_without_line(&signature, "sfnn_ft_saturation_rate=");
    let signature = resume_signature_without_line(&signature, "sfnn_ft_saturation_patience=");
    let signature = resume_signature_without_line(&signature, "test_batch_size=");
    let signature = resume_signature_without_line(&signature, "quantized_validation_rate=");
    let signature = resume_signature_without_line(&signature, "quantized_validation_exact=");
    let signature = resume_signature_without_line(&signature, "sfnn_progress_bin=");
    // Progress is always fixed during evaluation-network training. Ignore the
    // retired switch stored by existing checkpoints, without rewriting them.
    let signature = resume_signature_without_line(&signature, "sfnn_freeze_progress=");
    let signature = resume_signature_without_line(&signature, "sfnn_residual_count_decay_k=");
    resume_signature_without_line(&signature, "sfnn_residual_count_decay_k_ratio=")
}
