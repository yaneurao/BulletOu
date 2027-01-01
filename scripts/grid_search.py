#!/usr/bin/env python3
"""Sequential, independent BulletOu parameter-grid runs and CSV aggregation.

See docs/ja/advanced/grid-search.md (English: docs/en/advanced/grid-search.md).
Only the Python standard library is required. This runner does not tune a
survivor, reset optimizers, prune trials, or delete checkpoints.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import itertools
import io
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from bulletou_csv import SUMMARY_CSV_NAME


METRICS = (
    "test_value_accuracy", "test_value_loss",
    "quantized_value_accuracy", "quantized_value_loss",
)
LAST8_METRICS = ("last8_acc", "last8_loss", "last8_qacc", "last8_qloss")
GPTQ_METRICS = ("gptq_qacc", "gptq_qloss", "gptq_mode", "gptq_positions")
PLURAL_OPTIONS = {
    "lrs": "lr", "lr_mins": "lr_min",
    "wrm_target_scalings": "wrm_target_scaling",
    "wrm_target_epsilons": "wrm_target_epsilon",
    "wrm_in_scalings": "wrm_in_scaling",
    "wrm_nnue2scores": "wrm_nnue2score",
    "batch_sizes": "batch_size", "batches_per_updates": "batches_per_update",
    "factorizers": "sfnn_l1_factorizer", "loss_pow_exps": "loss_pow_exp",
}
OUTPUT_KEYS = {"output", "output_folder", "tag", "resume", "no_resume"}
FORBIDDEN_GRID = OUTPUT_KEYS | {
    "settings_file", "initial_state", "initial_dataloader_pos",
    "cuda_cpp_train_steps",
}
COMMON_COLUMNS = (
    "sfnn_ft_factorizer",
    "all_optim", "sfnn_qat_ft", "sfnn_ft_fp16", "sfnn_ft_fp16_grad", "sfnn_ft_fp16_act", "sfnn_ft_fp16_moments", "sfnn_qat_l1", "sfnn_qat_l2", "sfnn_qat_l3",
    "sfnn_gptq", "sfnn_gptq_calibration_teacher", "sfnn_gptq_calibration_positions",
    "sfnn_init", "sfnn_init_l1_glorot", "sfnn_init_l1_shared_zero",
    "sfnn_init_ft_glorot", "sfnn_init_ft_shared_zero", "sfnn_init_l2_glorot", "sfnn_init_l3_glorot",
    "ft_weight_decay", "virtual_ft_weight_decay", "dense_weight_decay", "factorized_weight_decay",
    "ft_bucket_lr_mult", "threat_lr_mult", "sfnn_l2_bias_lr_mult", "sfnn_l3_lr_mult",
    "sfnn_threat_width", "sfnn_threat_factorizer", "threat_square_factorize",
    "threat_pair_virtual_lr_mult", "threat_square_virtual_lr_mult", "ft_grad_keep", "ft_grad_keep_from_l1", "ft_update_interval",
    "score_drop_abs", "validation_score_drop_abs", "skip_in_check",
    "sfnn_bn_affine_lr_multiplier",
    "sfnn_l2_revive",
    "sfnn_l1_revive", "sfnn_l1_revive_lr_suppress_sb", "sfnn_l1_initial_lr_suppress_sb",
    "sfnn_ft_revive", "sfnn_ft_revive_saturation_threshold", "sfnn_ft_revive_batches",
    "sfnn_bn_qat_freeze_stats",
    "sfnn_bn_l2_effective_weight_clip",
    "nnue_bn_ft", "nnue_bn_l1", "nnue_bn_l2", "nnue_bn_gamma", "nnue_bn_beta", "nnue_bn_momentum", "nnue_bn_epsilon",
    "sfnn_bn_ft", "sfnn_bn_l1", "sfnn_bn_l2", "sfnn_bn_qat", "sfnn_bn_gamma", "sfnn_bn_beta", "sfnn_bn_momentum", "sfnn_bn_epsilon",
    "arch", "optimizer", "optimizer_momentum", "lr", "lr_min", "lr_schedule", "lr_total_steps", "lr_warmup_pct", "lr_decay_pct", "lr_div_factor", "lr_final_div_factor", "sfnn_qat_after_warmup", "ft_weight_qat_start_sb", "ft_i8_clamp", "teacher_shuffle_seed",
    "warmup_sb", "warmup", "warmup_start_lr", "sfnn_qat", "batch_size", "batches_per_update",
    "positions_per_superbatch", "superbatches", "sfnn_l1_factorizer", "sfnn2_ft_clip_interval",
    "sfnn_ft_saturation_penalty", "sfnn_ft_saturation_rate", "sfnn_ft_saturation_patience",
    "sfnn_factorizer_alpha", "sfnn_norm_loss_strength", "sfnn_l2_l3_center", "sfnn_l1_center", "sfnn_l1_effective_weight_clip", "loss", "loss_bce_with_logits", "bce_error_weight_k", "wrm_nnue2score", "wrm_in_scaling",
    "wrm_target_scaling", "wrm_target_epsilon", "wrm_in_offset", "wrm_target_offset", "loss_pow_exp",
)
MANIFEST = "grid-manifest.json"


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8-sig") as f:
        obj = json.load(f)
    if not isinstance(obj, dict):
        raise ValueError(f"{path}: JSON object required")
    return canonical_factorizer_names(obj)


def canonical_factorizer_names(value):
    """Normalize legacy settings/manifests without renaming trial directories."""
    aliases = {"ft_factorizer": "sfnn_ft_factorizer", "sfnn_factorizer": "sfnn_l1_factorizer"}
    if isinstance(value, list):
        return [canonical_factorizer_names(item) for item in value]
    if not isinstance(value, dict):
        return value
    result = {}
    for key, item in value.items():
        name = aliases.get(key, key)
        if name in result:
            raise ValueError(f"duplicate normalized setting: {name}")
        result[name] = ([aliases.get(k, k) for k in item] if key == "changed_setting_columns"
                        else canonical_factorizer_names(item))
    return result


def atomic_json(path: Path, obj: dict) -> None:
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    temp.replace(path)


def key_name(key: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", key):
        raise ValueError(f"invalid BulletOu option name: {key!r}")
    normalized = key.replace("-", "_")
    if normalized == "sfnn_init_l2_l3_glorot":
        raise ValueError("sfnn_init_l2_l3_glorot was removed; specify sfnn_init_l2_glorot and sfnn_init_l3_glorot separately")
    # Layer-specific names are canonical; historical spellings remain aliases.
    return {"ft_factorizer": "sfnn_ft_factorizer",
            "sfnn_factorizer": "sfnn_l1_factorizer",
            "sfnn_l1_factorizer_alpha": "sfnn_factorizer_alpha"}.get(normalized, normalized)


def normalize_teacher(value):
    # Match the native settings parser before hashing the trial. A literal
    # comma would become a legacy list if flattened to a string.
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], str) and "," not in value[0]:
        return value[0]
    return value


def valid_teacher(value):
    paths = value if isinstance(value, list) else [value]
    return bool(paths) and all(isinstance(p, str) and p.strip() for p in paths)


def scalar(value):
    if isinstance(value, (list, dict)):
        raise ValueError("grid/settings values must be null, bool, number or string")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("non-finite grid/settings value")
    return value


def parse_value(text: str):
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        value = text
    return scalar(value)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    p.add_argument("--settings-file", type=Path, help="Common bulletou-settings.json; not tuning-settings.json")
    p.add_argument("--output-folder", type=Path, required=True, help="Dedicated grid root containing trial directories and grid_summary.csv")
    p.add_argument("--exe", type=Path, default=Path(__file__).resolve().parent.parent / "target/release/examples/bulletou.exe")
    p.add_argument("--checkpoint", type=Path, help="Common initial checkpoint DIRECTORY (state.bin + dataloader_pos.txt)")
    p.add_argument("--epochs", type=int, nargs="+", help="Epochs to report, e.g. 1 2 5; train each condition once through max=5")
    p.add_argument("--max-epochs", type=int, help="Override common max_epochs (total epochs, not additional epochs)")
    p.add_argument("--superbatches", type=int, help="Override common superbatches (SB per epoch)")
    for option in PLURAL_OPTIONS:
        p.add_argument("--" + option.replace("_", "-"), nargs="+", metavar="VALUE",
                       help=f"Grid values for BulletOu {PLURAL_OPTIONS[option]} (Cartesian product)")
    p.add_argument("--grid", action="append", nargs="+", default=[], metavar="KEY_OR_VALUE",
                   help="Omit all axes to run the JSON settings as one trial. Repeatable generic axis using underscore JSON keys: --grid sfnn_init_ft_glorot false true (hyphenated keys remain input aliases)")
    p.add_argument("--summary-csv", type=Path)
    p.add_argument("--summary-only", action="store_true", help="Rebuild CSV from the manifest and existing logs; no trainer needed")
    p.add_argument("--dry-run", action="store_true", help="Validate and display the plan without writing files or training")
    p.add_argument("--resume", action="store_true", help="Resume selected existing grid conditions; increase --epochs to extend their total epoch budget")
    p.add_argument("--continue-on-error", action="store_true")
    p.add_argument("--verbose", action="store_true", help="Pass --verbose to BulletOu to display qstats/qstats-unit; CSV measurements are unchanged")
    a = p.parse_args(argv)
    if a.epochs is not None and (not a.epochs or min(a.epochs) < 1):
        p.error("--epochs must contain positive integers")
    for key in ("max_epochs", "superbatches"):
        if getattr(a, key) is not None and getattr(a, key) < 1:
            p.error(f"--{key.replace('_', '-')} must be a positive integer")
    epoch_grid = any(entry and key_name(entry[0]) == "max_epochs" for entry in a.grid)
    if not epoch_grid and a.max_epochs is not None and a.epochs and max(a.epochs) > a.max_epochs:
        p.error("--epochs cannot exceed --max-epochs")
    if not a.summary_only and a.settings_file is None:
        p.error("--settings-file is required unless --summary-only is used")
    if a.summary_only and (a.dry_run or a.resume or a.checkpoint or a.grid
                           or a.max_epochs is not None or a.superbatches is not None
                           or any(getattr(a, key) for key in PLURAL_OPTIONS)):
        p.error("--summary-only cannot be combined with execution/grid options")
    return a


def collect_axes(args) -> dict:
    axes = {}
    entries = [(key, getattr(args, option)) for option, key in PLURAL_OPTIONS.items()
               if getattr(args, option) is not None]
    for entry in args.grid:
        if len(entry) < 2:
            if entry:
                option = entry[0]
                raise ValueError(
                    f"--grid {option}: missing value(s) after '{option}'. "
                    f"Use --grid {option} VALUE [VALUE ...]. "
                    f"For a boolean option, use --grid {option} true "
                    f"(enable only) or --grid {option} false true (A/B comparison)."
                )
            raise ValueError("--grid: missing option name and values; use --grid OPTION VALUE [VALUE ...]")
        entries.append((key_name(entry[0]), entry[1:]))
    for key, raw_values in entries:
        if key in FORBIDDEN_GRID:
            raise ValueError(f"--grid {key}: lifecycle/initial-state option cannot be varied")
        if key in axes:
            raise ValueError(f"grid axis specified twice: {key}")
        values = [parse_value(value) for value in raw_values]
        # Reject duplicates rather than silently run a condition twice.
        encoded = [json.dumps(v, sort_keys=True) for v in values]
        if len(set(encoded)) != len(encoded):
            raise ValueError(f"duplicate value in grid axis {key}")
        axes[key] = values
    return axes


def positive_int(settings: dict, key: str) -> int:
    value = settings.get(key)
    if type(value) is not int or value < 1:
        raise ValueError(f"{key} must be an explicit positive integer in the settings")
    return value


EPOCH_SETTING_KEYS = {
    "teacher",
    "superbatches", "save_rate", "sfnn_l1_revive_lr_suppress_sb",
    "sfnn_l1_factorizer",
    "sfnn_l1_revive", "sfnn_l2_revive", "sfnn_ft_revive", "sfnn_ft_revive_contribution_threshold", "sfnn_ft_revive_saturation_threshold", "sfnn_ft_revive_batches",
    "sfnn_l1_revive_contribution_threshold", "sfnn_l2_revive_contribution_threshold",
    "sfnn_ft_factorizer", "all_optim",
    "ft_bucket_lr_mult", "threat_lr_mult", "ft_grad_keep", "ft_update_interval", "sfnn_l2_bias_lr_mult", "sfnn_l3_lr_mult",
    "sfnn_bn_affine_lr_multiplier",
    "sfnn_bn_qat", "sfnn_bn_qat_freeze_stats",
    "sfnn_ft_saturation_penalty", "sfnn_ft_saturation_rate", "sfnn_ft_saturation_patience",
    "lr", "lr_min", "warmup", "sfnn_qat", "batches_per_update", "sfnn_gptq", "sfnn_qat_l1", "sfnn_qat_ft", "sfnn_ft_fp16", "sfnn_ft_fp16_grad", "sfnn_ft_fp16_act", "sfnn_ft_fp16_moments", "sfnn_qat_l2", "sfnn_qat_l3", "sfnn_freeze_l1", "sfnn_l2_l3_center", "sfnn_l1_center", "sfnn_l1_effective_weight_clip",
    "sfnn_norm_loss_strength", "sfnn_saturation_penalty",
    "sfnn_saturation_threshold", "optimizer_weight_clip", "ft_weight_decay", "virtual_ft_weight_decay", "dense_weight_decay", "factorized_weight_decay",
    "bce_error_weight_k",
}


def resolve_epoch_settings(settings: dict, epoch: int, *, historical: bool = False) -> dict:
    # Reporting old experiments must not revalidate their options against today's
    # launch schema. Keep this compatibility strictly out of training settings.
    legacy_revival = {
        "sfnn_l1_revive_zero", "sfnn_l2_revive_zero",
        "sfnn_l1_revive_threshold", "sfnn_l2_revive_threshold",
        "sfnn_l1_revive_zero_threshold", "sfnn_l2_revive_zero_threshold",
        "optimizer_weight_decay",
    }
    settings = canonical_factorizer_names(settings)
    epoch = max(1, epoch)  # Warmup epoch 0 inherits epoch 1 controls.
    resolved = dict(settings)
    for key, value in settings.items():
        if not isinstance(value, dict):
            continue
        if key not in EPOCH_SETTING_KEYS and not (historical and key in legacy_revival):
            raise ValueError(f"epoch schedule is not supported for {key}")
        revival = key in ("sfnn_l1_revive", "sfnn_l2_revive", "sfnn_ft_revive") or (
            historical and key in ("sfnn_l1_revive_zero", "sfnn_l2_revive_zero"))
        if "epoch1" not in value and not revival:
            raise ValueError(f"{key}: epoch schedule requires epoch1")
        for name, item in value.items():
            if not re.fullmatch(r"epoch[1-9][0-9]*", name):
                raise ValueError(f"{key}: invalid epoch key {name!r}")
            if key == "teacher":
                if not valid_teacher(item):
                    raise ValueError(f"{key}.{name} must be a nonempty path")
            elif key in ("superbatches", "sfnn_ft_revive_batches"):
                if type(item) is not int or item < 1:
                    raise ValueError(f"{key}.{name} must be a positive integer")
            elif key in ("save_rate", "sfnn_l1_revive_lr_suppress_sb"):
                if type(item) is not int or item < 0:
                    raise ValueError(f"{key}.{name} must be a nonnegative integer")
            elif key == "ft_update_interval":
                if type(item) is not int or item not in (1, 2, 3, 6):
                    raise ValueError(f"{key}.{name} must be 1, 2, 3 or 6")
            elif key == "ft_grad_keep":
                if type(item) not in (int, float) or not math.isfinite(item) or not 0.05 <= item <= 1.0:
                    raise ValueError(f"{key}.{name} must be in [0.05, 1.0]")
            elif key == "sfnn_l1_factorizer":
                if item not in ("axis", "shared", "pair"):
                    raise ValueError(f"{key}.{name} must be axis/shared/pair")
            elif revival or key in ("warmup", "sfnn_qat", "all_optim", "sfnn_ft_factorizer", "sfnn_gptq", "sfnn_bn_qat", "sfnn_bn_qat_freeze_stats", "sfnn_qat_l1", "sfnn_qat_ft", "sfnn_ft_fp16", "sfnn_ft_fp16_grad", "sfnn_ft_fp16_act", "sfnn_ft_fp16_moments", "sfnn_qat_l2", "sfnn_qat_l3", "sfnn_freeze_l1", "sfnn_l1_center", "sfnn_l2_l3_center", "sfnn_l1_effective_weight_clip"):
                if type(item) is not bool:
                    raise ValueError(f"{key}.{name} must be true/false")
            elif type(item) not in (int, float) or not math.isfinite(item):
                raise ValueError(f"{key}.{name} must be a finite number")
        if key == "sfnn_ft_factorizer":
            ordered = [value[n] for n in sorted(value, key=lambda n: int(n[5:]))]
            if any(not a and b for a, b in zip(ordered, ordered[1:])):
                raise ValueError("ft_factorizer epoch schedule supports only true -> false")
        name = max((n for n in value if int(n[5:]) <= epoch), key=lambda n: int(n[5:]), default=None)
        resolved[key] = value[name] if name is not None else False
        if key == "sfnn_ft_factorizer" and not resolved[key]:
            resolved["ft_factorizer_alpha"] = 1.0
    # The trainer ORs --all-optim with the individual settings after resolving
    # epoch schedules. Report the same effective values, including when a
    # setting was explicitly false in the input file.
    if resolved.get("all_optim") is True:
        for key in ("sfnn_ft_fp16", "sfnn_ft_fp16_grad", "sfnn_ft_fp16_act", "sfnn_ft_fp16_moments"):
            resolved[key] = True
    elif isinstance(settings.get("all_optim"), dict):
        for key in ("sfnn_ft_fp16", "sfnn_ft_fp16_grad", "sfnn_ft_fp16_act", "sfnn_ft_fp16_moments"):
            resolved.setdefault(key, False)
    return resolved


def uses_global_cycle(settings: dict) -> bool:
    return settings.get("lr_schedule") in ("one-cycle", "one_cycle", "wsd")


def check_cycle_options(settings: dict) -> None:
    # Validate the final trial, since --grid can supply the schedule itself.
    wsd = settings.get("lr_schedule") == "wsd"
    if "lr_decay_pct" in settings and not wsd:
        raise ValueError("lr_decay_pct requires lr_schedule=wsd")
    if not uses_global_cycle(settings):
        if any(settings.get(k) is not None for k in (
                "lr_total_steps", "lr_warmup_pct", "lr_div_factor", "lr_final_div_factor")):
            raise ValueError("cycle options require lr_schedule=one-cycle or wsd")
        return
    if not str(settings.get("arch", "")).upper().startswith(("SFNN2_", "SFNNV20_")):
        raise ValueError("one-cycle and wsd require SFNNv20")
    if (any(isinstance(settings.get(k), dict) for k in ("lr", "lr_min", "warmup"))
            or any(settings.get(k) for k in ("warmup", "warmup_sb", "warmup_start_lr"))
            or any(settings.get(k) is not None for k in ("lr_step_gamma", "lr_step_positions"))):
        raise ValueError("one-cycle or wsd requires a single peak lr and its own warmup and decay")
    if "lr_total_steps" in settings and positive_int(settings, "lr_total_steps") < 2:
        raise ValueError("lr_total_steps must be at least 2")
    for key in ("lr_warmup_pct", "lr_decay_pct", "lr_div_factor", "lr_final_div_factor"):
        if key in settings:
            value = settings[key]
            if (type(value) not in (int, float) or not math.isfinite(value)
                    or (not 0 <= value <= 1 if key.endswith("_pct") else value < 1)
                    or (wsd and key == "lr_warmup_pct" and struct.unpack("f", struct.pack("f", value))[0] >= 1)):
                raise ValueError(f"invalid cycle {key}")


def check_settings(settings: dict) -> None:
    if type(settings.get("sfnn_qat_after_warmup", False)) is not bool:
        raise ValueError("sfnn_qat_after_warmup must be true/false")
    if settings.get("sfnn_qat_after_warmup") and (
        not uses_global_cycle(settings)
        or not str(settings.get("arch", "")).upper().startswith(("SFNN2_", "SFNNV20_"))
    ):
        raise ValueError("sfnn_qat_after_warmup requires SFNNv20 with one-cycle or wsd")
    if "ft_weight_qat_start_sb" in settings:
        positive_int(settings, "ft_weight_qat_start_sb")
        if not str(settings.get("arch", "")).upper().startswith(("SFNN2_", "SFNNV20_")):
            raise ValueError("ft_weight_qat_start_sb requires SFNNv20")
    if type(settings.get("ft_grad_keep_from_l1", False)) is not bool:
        raise ValueError("ft_grad_keep_from_l1 must be true/false")
    if settings.get("ft_grad_keep_from_l1") and not (
        str(settings.get("arch", "")).upper().startswith(("SFNN2_", "SFNNV20_"))
        and (settings.get("sfnn_threat_width") or settings.get("sfnn_threat_factorizer"))
    ):
        raise ValueError("ft_grad_keep_from_l1 requires SFNNv20 with packed Threat")
    if type(settings.get("ft_i8_clamp", False)) is not bool:
        raise ValueError("ft_i8_clamp must be true/false")
    if settings.get("ft_i8_clamp") and not (
        str(settings.get("arch", "")).upper().startswith(("SFNN2_", "SFNNV20_"))
        and (settings.get("sfnn_threat_width") or settings.get("sfnn_threat_factorizer"))
    ):
        raise ValueError("ft_i8_clamp requires SFNNv20 with packed Threat")
    for key in ("score_drop_abs", "validation_score_drop_abs"):
        cap = settings.get(key, 0)
        if type(cap) is not int or not 0 <= cap <= 65535:
            raise ValueError(f"{key} must be an integer in [0, 65535]")
    if type(settings.get("skip_in_check", False)) is not bool:
        raise ValueError("skip_in_check must be true/false")
    if settings.get("skip_in_check"):
        if not str(settings.get("arch", "")).upper().startswith(("SFNN_", "SFNN2_", "SFNNV20_")):
            raise ValueError("skip_in_check requires SFNN or SFNNv20")
        if any(settings.get(k) for k in ("teacher_shuffle_buffer_sbs", "teacher_shuffle_buffer_batches", "teacher_memory_cache_sbs")):
            raise ValueError("skip_in_check requires streaming teachers and no teacher shuffle")
    if (isinstance(normalize_teacher(settings.get("teacher")), (dict, list))
            and not str(settings.get("arch", "")).upper().startswith(("SFNNV20_", "SFNN2_"))):
        raise ValueError("teacher epoch schedule and parallel paths require SFNNv20")
    for key in settings:
        if key.replace("-", "_") == "optimizer_weight_decay":
            raise ValueError("optimizer_weight_decay was removed; use group-specific weight decay settings")
        if key.replace("-", "_") in {"sfnn_ft_lr_mult", "sfnn_l1_lr_mult", "sfnn_l2_lr_mult"}:
            raise ValueError(f"{key} was removed; use ft_bucket_lr_mult and threat_lr_mult for FT feature groups")
        if key.replace("-", "_") in {"sfnn_l1_revive_zero", "sfnn_l2_revive_zero",
                "sfnn_l1_revive_threshold", "sfnn_l1_revive_zero_threshold",
                "sfnn_l2_revive_threshold", "sfnn_l2_revive_zero_threshold"}:
            raise ValueError(f"{key} was removed; delete revive_zero and old saturation thresholds; use sfnn_l1_revive / sfnn_l2_revive with sfnn_l1_revive_contribution_threshold / sfnn_l2_revive_contribution_threshold = 0.01 (strictly below 1%); do not reuse 0.99")
    if any(isinstance(v, dict) for v in settings.values()):
        resolve_epoch_settings(settings, 1)  # Validate keys/types before parsing boundaries.
        boundaries = {1} | {int(n[5:]) for v in settings.values() if isinstance(v, dict) for n in v}
        for epoch in sorted(boundaries):
            check_settings(resolve_epoch_settings(settings, epoch))
        return
    for key, value in settings.items():
        if key != "teacher":
            scalar(value)
        if key == "settings_file":
            raise ValueError("nested settings_file is not supported")
    threat_width = settings.get("sfnn_threat_width")
    threat_factorizer = settings.get("sfnn_threat_factorizer", False)
    if threat_width is not None and (type(threat_width) is not int or threat_width <= 0 or threat_width % 2):
        raise ValueError("sfnn_threat_width must be a positive even integer")
    if type(threat_factorizer) is not bool:
        raise ValueError("sfnn_threat_factorizer must be true/false")
    square = settings.get("threat_square_factorize", False)
    if type(square) is not bool or (square and not threat_factorizer):
        raise ValueError("threat_square_factorize must be boolean and requires sfnn_threat_factorizer when enabled")
    if square and threat_width is not None and threat_width % 8:
        raise ValueError("threat_square_factorize requires a Threat width divisible by 8")
    for key, default, enabled in (("threat_pair_virtual_lr_mult", 1.0, threat_factorizer),
                                  ("threat_square_virtual_lr_mult", 0.15, square)):
        value = settings.get(key, default)
        if type(value) not in (float, int) or not math.isfinite(value) or value < 0 or (value != default and not enabled):
            raise ValueError(f"invalid {key} or corresponding factorizer disabled")
    if threat_width is not None or threat_factorizer:
        arch = str(settings.get("arch", "")).upper()
        if not re.match(r"^(?:SFNNV20|SFNN2)_HALFKAHM2_(?:CYF_THREATFULL_NEE_CYF_EK|THREATFULL(?:SD)?)_[0-9]+_16_", arch):
            raise ValueError("Threat width/factorizer requires SFNNv20 ThreatFull, ThreatFullSD or CYF_ThreatFull_NEE_CYF_EK")
        match = re.search(r"_(\d+)_16_(?:32_PROGRESS8|64_K[0-9]+K[0-9]+Z?(?:_HAND(?:4|16|64Z?|256|1024))?)$", arch)
        if match and threat_width is not None and threat_width > int(match.group(1)):
            raise ValueError("sfnn_threat_width cannot exceed the FT width")
    if settings.get("backend", "cuda-cpp") != "cuda-cpp":
        raise ValueError("grid_search.py currently supports the cuda-cpp production schedule")
    if settings.get("cuda_cpp_train_steps") is not None:
        raise ValueError("use superbatches/max_epochs, not cuda_cpp_train_steps")
    if not valid_teacher(settings.get("teacher")):
        raise ValueError("teacher must be a nonempty path or array of paths")
    for key in ("test_teacher", "arch"):
        if not isinstance(settings.get(key), str) or not settings[key]:
            raise ValueError(f"{key} must be specified in common settings")
    for key in ("max_epochs", "superbatches"):
        positive_int(settings, key)
    initial_suppress_sb = settings.get("sfnn_l1_initial_lr_suppress_sb", 0)
    if type(initial_suppress_sb) is not int or initial_suppress_sb < 0:
        raise ValueError("sfnn_l1_initial_lr_suppress_sb must be a nonnegative integer")
    if initial_suppress_sb and settings.get("lr_schedule", "step") == "plateau":
        raise ValueError("sfnn_l1_initial_lr_suppress_sb does not support plateau LR")
    suppress_sb = settings.get("sfnn_l1_revive_lr_suppress_sb", 0)
    if type(suppress_sb) is not int or suppress_sb < 0:
        raise ValueError("sfnn_l1_revive_lr_suppress_sb must be a nonnegative integer")
    if suppress_sb and settings.get("lr_schedule", "step") == "plateau":
        raise ValueError("sfnn_l1_revive_lr_suppress_sb does not support plateau LR")
    warmup = settings.get("warmup_sb", 0)
    for key in ("sfnn_ft_revive_contribution_threshold", "sfnn_ft_revive_saturation_threshold", "sfnn_l1_revive_contribution_threshold", "sfnn_l2_revive_contribution_threshold"):
        value = settings.get(key, 0.01)
        if type(value) not in (float, int) or not math.isfinite(value) or not 0 < value <= 1:
            raise ValueError(f"{key} must be finite and in (0, 1]")
    if type(warmup) is not int or warmup < 0:
        raise ValueError("warmup_sb must be a nonnegative integer")
    if warmup and settings.get("lr_schedule", "step") == "plateau":
        raise ValueError("warmup_sb supports step/geometric/cos, not plateau")
    test_positions = settings.get("test_positions")
    if test_positions not in (None, "all") and (type(test_positions) is not int or test_positions < 1):
        raise ValueError("test_positions must be a positive integer or 'all'; omission/null also uses all validation positions")
    for key in ("batch_size", "batches_per_update", "positions_per_superbatch"):
        if key in settings:
            positive_int(settings, key)
    if "sfnn_ft_revive_batches" in settings:
        positive_int(settings, "sfnn_ft_revive_batches")
    for key in ("lr", "lr_min", "wrm_target_scaling", "wrm_in_scaling", "wrm_nnue2score"):
        if key in settings and (type(settings[key]) not in (float, int) or settings[key] <= 0):
            raise ValueError(f"{key} must be positive")
    for key in ("ft_weight_decay", "virtual_ft_weight_decay", "dense_weight_decay", "factorized_weight_decay"):
        if key in settings and (type(settings[key]) not in (float, int) or not math.isfinite(settings[key]) or settings[key] < 0):
            raise ValueError(f"{key} must be finite and nonnegative")
    for key in ("ft_bucket_lr_mult", "threat_lr_mult"):
        if key in settings and (type(settings[key]) not in (float, int) or not math.isfinite(settings[key]) or settings[key] < 0):
            raise ValueError(f"{key} must be finite and nonnegative")
    interval = settings.get("ft_update_interval", 1)
    if type(interval) is not int or interval not in (1, 2, 3, 6):
        raise ValueError("ft_update_interval must be 1, 2, 3 or 6")
    keep = settings.get("ft_grad_keep", 1.0)
    if type(keep) not in (int, float) or not math.isfinite(keep) or not 0.05 <= keep <= 1.0:
        raise ValueError("ft_grad_keep must be in [0.05, 1.0]")
    if interval > 1:
        if settings.get("optimizer", "ranger") != "ranger" or keep >= 1.0:
            raise ValueError("ft_update_interval > 1 requires Ranger and ft_grad_keep < 1")
        if not (threat_width or threat_factorizer) or (threat_width or 0) % 8:
            raise ValueError("ft_update_interval > 1 requires packed Threat with width divisible by 8")
    k = settings.get("bce_error_weight_k", 0)
    if isinstance(k, bool) or not isinstance(k, (int, float)) or not math.isfinite(k) or k < 0:
        raise ValueError("bce_error_weight_k must be finite and >= 0")
    if k != 0 and not settings.get("loss_bce_with_logits"):
        raise ValueError("bce_error_weight_k requires loss_bce_with_logits: true")
    if settings.get("loss") is not None:
        if settings["loss"] not in ("stockfish-2026", "wrm"):
            raise ValueError("unsupported named loss")
        if settings.get("loss_bce_with_logits"):
            raise ValueError("named loss conflicts with loss_bce_with_logits")
        if settings["loss"] == "wrm":
            power = settings.get("loss_pow_exp", 2)
            if type(power) not in (int, float) or not math.isfinite(power) or power < 1:
                raise ValueError("wrm requires finite loss_pow_exp >= 1")
    if settings.get("loss_bce_with_logits"):
        if settings.get("loss_sigmoid_mse") or settings.get("win_rate_model"):
            raise ValueError("loss_bce_with_logits conflicts with loss_sigmoid_mse / win_rate_model")
        if settings.get("wrm_in_offset", 270) != 0:
            raise ValueError("loss_bce_with_logits requires wrm_in_offset: 0")
        if settings.get("loss_pow_exp", 2) != 2:
            raise ValueError("loss_pow_exp does not apply to BCE; leave it at its default 2")
    if "wrm_target_epsilon" in settings:
        epsilon = settings["wrm_target_epsilon"]
        if type(epsilon) not in (int, float) or not math.isfinite(epsilon) or not 0 <= epsilon < 0.5:
            raise ValueError("wrm_target_epsilon must be finite and 0 <= epsilon < 0.5")
        if epsilon and settings.get("loss_sigmoid_mse"):
            raise ValueError("wrm_target_epsilon requires WRM loss")
    if not uses_global_cycle(settings) and "lr" in settings and "lr_min" in settings and settings["lr_min"] > settings["lr"]:
        raise ValueError("lr_min > lr in a grid combination; choose compatible lists (no combinations are silently skipped)")
    for key in ("validation_rate", "quantized_validation_rate"):
        if key in settings and (type(settings[key]) is not int or settings[key] < -1):
            raise ValueError(f"{key} must be -1, 0 or a positive integer")


def make_plan(args) -> dict:
    template = {}
    for raw_key, value in read_json(args.settings_file).items():
        key = key_name(raw_key)
        if key in template:
            raise ValueError(f"duplicate normalized setting: {key}")
        if key == "teacher":
            value = ({k: normalize_teacher(v) for k, v in value.items()} if isinstance(value, dict)
                     else normalize_teacher(value))
        template[key] = value if key == "teacher" or isinstance(value, dict) else scalar(value)
    for key in OUTPUT_KEYS:
        template.pop(key, None)
    if args.checkpoint:
        checkpoint = args.checkpoint.resolve()
        marker = checkpoint / "nn-export-pending-or-invalid.txt"
        if marker.exists():
            raise ValueError(f"common checkpoint export is pending or invalid: {marker}; inspect it before starting")
        for name in ("state.bin", "dataloader_pos.txt"):
            if not (checkpoint / name).is_file() or not (checkpoint / name).stat().st_size:
                raise ValueError(f"common checkpoint requires a nonempty {checkpoint / name}")
        template["initial_state"] = str(checkpoint / "state.bin")
        template["initial_dataloader_pos"] = str(checkpoint / "dataloader_pos.txt")
    if args.max_epochs is not None:
        template["max_epochs"] = args.max_epochs
    elif args.epochs:
        template["max_epochs"] = max(args.epochs)
    if args.superbatches is not None:
        template["superbatches"] = args.superbatches
    axes = collect_axes(args)
    if "max_epochs" in axes:
        for value in axes["max_epochs"]:
            positive_int({"max_epochs": value}, "max_epochs")
        template["max_epochs"] = max(axes["max_epochs"])
        if args.epochs and max(args.epochs) > template["max_epochs"]:
            raise ValueError("--epochs cannot exceed the largest --grid max_epochs value")
    # An explicit grid schedule overrides the JSON for every trial, including
    # the warmup QAT and LR floor checks. Validate each combination below.
    check_settings({**template, "lr_schedule": axes["lr_schedule"][0]} if "lr_schedule" in axes else template)
    epochs = sorted(set(args.epochs or range(1, template["max_epochs"] + 1)))
    root = args.output_folder.resolve()
    count = math.prod(len(values) for values in axes.values())
    if count > 10000:
        raise ValueError(f"grid has {count} conditions; split into grids of at most 10000")
    trials = []
    # With no axes, product yields one empty tuple and leaves the template intact.
    for index, values in enumerate(itertools.product(*axes.values()), 1):
        params = dict(zip(axes, values))
        settings = {**template, **params}
        check_settings(settings)
        check_cycle_options(settings)
        digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:12]
        label = "_".join(f"{k}={v}" for k, v in params.items()) or "default"
        label = re.sub(r"[^A-Za-z0-9_.=+-]", "-", label)[:64].rstrip(".")
        name = f"trial{index:04}-{label}-{digest}"
        settings["output"] = str(root / name)
        # Explicit --output preserves this exact folder; tag is metadata only.
        settings["tag"] = name
        trials.append({"id": index, "name": name, "parameters": params, "settings": settings})
    return {"version": 1, "exe": str(args.exe.resolve()), "cwd": str(Path.cwd()),
            "report_epochs": epochs, "axes": axes, "trials": trials}


def preflight_exe(plan: dict) -> None:
    exe = Path(plan["exe"])
    if not exe.is_file():
        raise ValueError(f"BulletOu executable not found: {exe}")
    result = subprocess.run([str(exe), "--help"], cwd=plan["cwd"], capture_output=True,
                            text=True, encoding="utf-8", errors="replace", timeout=30)
    if result.returncode:
        raise ValueError(f"bulletou --help failed: {result.stderr or result.stdout}")
    options = set(re.findall(r"(?m)^\s+(?:-[A-Za-z],\s+)?--([a-z][a-z0-9-]*)", result.stdout))
    # Clap lists visible aliases separately from the canonical option heading.
    # Do not scan prose: documentation can mention unsupported flags as well.
    for aliases in re.findall(r"\[aliases?:\s*([^\]]+)\]", result.stdout):
        options.update(re.findall(r"--([a-z][a-z0-9-]*)", aliases))
    needed = {key.replace("_", "-") for trial in plan["trials"] for key in trial["settings"]}
    missing = sorted((needed | {"settings-file", "resume"}) - options)
    if missing:
        raise ValueError("this bulletou executable does not support: " + ", ".join("--" + k for k in missing))


@contextmanager
def grid_lock(root: Path):
    """OS releases the lock even if this runner crashes; never touches other jobs."""
    root.mkdir(parents=True, exist_ok=True)
    with (root / "grid.lock").open("a+b") as f:
        f.seek(0, os.SEEK_END)
        if f.tell() == 0:
            f.write(b"0")
            f.flush()
        f.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError(f"another grid runner/summary writer is using {root}") from exc
        try:
            yield
        finally:
            if os.name == "nt":
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def trial_dir(root: Path, trial: dict) -> Path:
    name = trial["name"]
    if Path(name).name != name or name in (".", "..") or "/" in name or "\\" in name:
        raise ValueError("invalid trial directory in manifest")
    # Existing manifests retain their original nested location on resume.
    output = Path(trial["settings"]["output"]).resolve()
    if output not in ((root / name).resolve(), (root / "trials" / name).resolve()):
        raise ValueError("invalid trial output directory in manifest")
    return output


def validate_summary_path(root: Path, plan: dict, path: Path) -> None:
    if any(path.is_relative_to(trial_dir(root, trial)) for trial in plan["trials"]):
        raise ValueError("--summary-csv must be outside trials' directories (source logs are never overwritten)")


@contextmanager
def summary_read_lock(directory: Path):
    """Coordinate live reads with BulletOu's summary updates on Windows."""
    if os.name != "nt":
        yield
        return
    import msvcrt
    with (directory / "summary-learn.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def log_rows(directory: Path, *, live=False) -> list[dict]:
    path = directory / SUMMARY_CSV_NAME
    if not path.is_file():
        return []
    # Live readers must not accept a partially appended final record, even if
    # that prefix happens to be syntactically valid CSV.
    if live:
        with summary_read_lock(directory):
            text = path.read_text(encoding="utf-8-sig")
    else:
        text = path.read_text(encoding="utf-8-sig")
    if live and text and not text.endswith("\n"):
        raise ValueError(f"{path}: waiting for a complete CSV record")
    with io.StringIO(text, newline="") as f:
        reader = csv.DictReader(f, strict=True)
        if not {"epoch", "superbatch"}.issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: expected ordinary BulletOu epoch/superbatch CSV")
        points = {}
        for row in reader:
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"{path}: incomplete CSV row; original file was not modified")
            point = (int(row["epoch"]), int(row["superbatch"]))
            points[point] = row
        return [points[point] for point in sorted(points)]


def numeric(value) -> float | None:
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def checkpoint_path(directory: Path, row: dict) -> str:
    value = row.get("checkpoint", "")
    if not value or value == "-":
        return ""
    path = (directory / value).resolve()
    if not path.is_relative_to(directory.resolve()):
        raise ValueError("checkpoint in summary must be inside its trial directory")
    if path.parent != directory.resolve() or not re.fullmatch(r"[0-9]{4,}-[0-9]{4,}sb|[0-9]+", path.name):
        return ""
    target = (int(row["epoch"]), int(row["superbatch"]))
    return str(path) if checkpoint_metadata_position(path) == target else ""


def gptq_checkpoint_metrics(directory: Path, row: dict) -> dict:
    """Only accept complete metrics for this exact saved epoch/superbatch."""
    checkpoint = checkpoint_path(directory, row)
    if not checkpoint:
        return {}
    path = Path(checkpoint) / "gptq-validation.json"
    try:
        data = read_json(path)
        accuracy, loss = numeric(data.get("gptq_qacc")), numeric(data.get("gptq_qloss"))
        positions = data.get("positions")
        if (data.get("version") != 1 or data.get("epoch") != int(row["epoch"])
                or data.get("superbatch") != int(row["superbatch"])
                or data.get("mode") != "cpu-exact" or accuracy is None or loss is None
                or not 0 <= accuracy <= 1 or type(positions) is not int or positions < 1
                or not (Path(checkpoint) / "nn-gptq.bin").is_file()):
            return {}
        return {"gptq_qacc": data["gptq_qacc"], "gptq_qloss": data["gptq_qloss"],
                "gptq_mode": data["mode"], "gptq_positions": positions}
    except (OSError, ValueError, TypeError, AttributeError):
        return {}


def gptq_summary_signature(directory: Path, rows: list[dict]) -> tuple:
    """Detect metrics published after the completed summary-learn row."""
    values = []
    for row in rows:
        checkpoint = checkpoint_path(directory, row)
        if checkpoint:
            values.append(checkpoint)
            for name in ("gptq-validation.json", "nn-gptq.bin"):
                path = Path(checkpoint) / name
                try:
                    info = path.stat()
                    values.append((str(path), info.st_mtime_ns, info.st_size))
                except FileNotFoundError:
                    pass
    return tuple(values)


def is_complete(directory: Path, trial: dict, state: dict, rows=None) -> bool:
    if rows is None:
        rows = log_rows(directory)
    epoch = trial["settings"]["max_epochs"]
    group = [r for r in rows if int(r["epoch"]) == epoch]
    target = (epoch, resolve_epoch_settings(epoch_settings(trial, epoch, group), epoch, historical=True)["superbatches"])
    last = next((r for r in reversed(rows) if (int(r["epoch"]), int(r["superbatch"])) == target), None)
    # A saved final row can recover completion after a runner interruption just
    # after the child finished, before grid-state.json was updated.
    if last is None or state.get("status") == "failed":
        return False
    if state.get("status") == "done":
        return True  # Completed runs may intentionally omit a final save.
    return bool(checkpoint_path(directory, last))


def has_resume_checkpoint(directory: Path) -> bool:
    return latest_resume_checkpoint(directory) is not None


def checkpoint_metadata_position(path: Path) -> tuple[int, int] | None:
    """Return the native auto-resume position, or None for invalid metadata."""
    headers = {
        "eval,epoch,superbatch,curr_batch,test_value_accuracy,test_value_loss,quantized_value_accuracy,quantized_value_loss,lr_start,lr_end,lambda,positions,teacher",
        "eval,epoch,superbatch,curr_batch,test_value_accuracy,test_value_loss,train_value_loss,lr_start,lr_end,lambda,positions,teacher",
        "eval,epoch,superbatch,curr_batch,test_value_accuracy,test_value_loss,train_value_loss,lr_start,lr_end,lambda,positions,quantized_value_accuracy,quantized_value_loss,teacher",
    }
    try:
        if (path / "nn-export-pending-or-invalid.txt").exists():
            return None
        if not (path / "state.bin").is_file() or (path / "state.bin").stat().st_size == 0:
            return None
        pos = (path / "dataloader_pos.txt").read_text(encoding="utf-8").strip().split(",")
        if len(pos) not in (1, 2) or any(not re.fullmatch(r"[0-9]+", value.strip()) or int(value) > 2**64 - 1 for value in pos):
            return None
        with (path / "learn.log").open(encoding="utf-8", newline="") as f:
            lines = f.read().splitlines()
        if not lines or lines[0] not in headers:
            return None
        def split_native_row(line):
            fields, start, quoted = [], 0, False
            for index, char in enumerate(line):
                if char == '"':
                    quoted = not quoted
                elif char == "," and not quoted:
                    fields.append(line[start:index])
                    start = index + 1
            return [*fields, line[start:]]
        rows = [split_native_row(line) for line in lines[1:] if line.strip()]
        if not rows or any(len(row) != len(lines[0].split(",")) or
                           any(not re.fullmatch(r"[0-9]+", v) or int(v) > 2**64 - 1 for v in row[1:3])
                           for row in rows):
            return None
        position = max((int(row[1]), int(row[2])) for row in rows)
        match = re.fullmatch(r"([0-9]{4,})-([0-9]{4,})sb", path.name)
        return position if not match or position == (int(match[1]), int(match[2])) else None
    except (OSError, UnicodeError, ValueError, csv.Error):
        return None


def checkpoint_metadata_valid(path: Path) -> bool:
    return checkpoint_metadata_position(path) is not None


def reject_interrupted_checkpoint_export(directory: Path) -> None:
    """Protect staged/invalid checkpoints before any grid files are changed."""
    if not directory.is_dir():
        return
    for path in directory.iterdir():
        if not path.is_dir():
            continue
        numbered = re.fullmatch(r"(?:[0-9]{4,}-[0-9]{4,}sb|[0-9]+)", path.name)
        if numbered and path.name.isdigit() and int(path.name) > 2**64 - 1:
            raise ValueError(f"checkpoint number out of range: {path}")
        if numbered and (path / "nn-export-pending-or-invalid.txt").exists():
            raise ValueError(f"checkpoint export is pending or invalid: {path}; inspect and preserve it before resuming")
        if (numbered and any((path / name).exists() for name in
                             ("state.bin", "dataloader_pos.txt", "learn.log", "nn.bin"))
                and not checkpoint_metadata_valid(path)):
            raise ValueError(f"checkpoint is incomplete or has invalid metadata: {path}; inspect and preserve it before resuming")
        if (re.fullmatch(r"[0-9]{4,}-[0-9]{4,}sb\.tmp-[0-9]+(?:-[0-9]+)?", path.name)
                and any((path / name).exists() for name in
                        ("state.bin", "state.bin.tmp", "dataloader_pos.txt", "learn.log"))):
            raise ValueError(f"checkpoint staging directory contains an interrupted save: {path}; inspect and preserve it before resuming")


def restart_unsaved_trials(root: Path, plan: dict, selected: set[int]) -> None:
    """Under the grid lock, archive unsaved attempts before parsing their logs.

    A killed process can leave a partial CSV row or stale resume-config. Move
    the whole attempt intact so neither can contaminate a fresh native run.
    Completed conditions and all usable native checkpoints remain untouched.
    """
    for trial in plan["trials"]:
        if trial["id"] not in selected:
            continue
        directory = trial_dir(root, trial)
        reject_interrupted_checkpoint_export(directory)
        if not directory.exists() or not any(directory.iterdir()) or has_resume_checkpoint(directory):
            continue
        check_trial_settings_file(directory, trial)
        state_path = directory / "grid-state.json"
        state = read_json(state_path) if state_path.is_file() else {}
        try:
            if is_complete(directory, trial, state):
                continue
        except (ValueError, csv.Error):
            pass  # Preserve the truncated/malformed unsaved log in the archive.
        archive = root / "interrupted-runs" / f"{directory.name}-{time.strftime('%Y%m%d-%H%M%S')}-{time.time_ns()}"
        resolved_root = root.resolve()
        if (not directory.resolve().is_relative_to(resolved_root)
                or not archive.resolve().is_relative_to(resolved_root)):
            raise ValueError("unsafe unsaved-trial archive path; nothing was moved")
        archive.parent.mkdir(parents=True, exist_ok=True)
        directory.rename(archive)
        directory.mkdir()
        trial["initial_settings"] = copy.deepcopy(trial["settings"])
        trial.pop("epoch_settings", None)
        atomic_json(directory / "grid-state.json", {
            "status": "pending", "elapsed_seconds": state.get("elapsed_seconds", 0),
            "restarted_from_archive": str(archive),
        })
        print(f"[RESTART] trial={trial['id']} no resumable checkpoint; restarting from the original initial state (epoch 1), not the interrupted sb", flush=True)
        print(f"[ARCHIVE] previous attempt preserved: {archive}", flush=True)


def training_identity(settings: dict) -> dict:
    """Compare launch files while allowing the historical epoch budget."""
    return {k: v for k, v in settings.items() if k not in {"output", "tag", "max_epochs"}}


def settings_diff(saved: dict, requested: dict) -> str:
    """Show all changed, added and removed settings."""
    def value(settings, key):
        return json.dumps(settings[key], ensure_ascii=False) if key in settings else "<not specified>"
    return "\n".join(
        f"  {key}: saved={value(saved, key)}, requested={value(requested, key)}"
        for key in sorted(saved.keys() | requested.keys())
        if key not in saved or key not in requested or saved[key] != requested[key]
    )


def changed_setting_keys(saved: dict, requested: dict) -> list[str]:
    return sorted(key for key in saved.keys() | requested.keys()
                  if key not in saved or key not in requested or saved[key] != requested[key])


def changed_setting_columns(plan: dict) -> list[str]:
    columns = list(plan.get("changed_setting_columns", []))
    # Recover changes recorded by older manifests, including removed settings.
    for trial in plan["trials"]:
        for previous in [trial.get("initial_settings", trial["settings"]),
                         *[e["settings"] for e in trial.get("epoch_settings", {}).values()]]:
            columns.extend(changed_setting_keys(previous, trial["settings"]))
    return list(dict.fromkeys(columns))


def check_trial_settings_file(directory: Path, trial: dict) -> None:
    path = directory / "bulletou-settings.json"
    if not path.exists():
        return
    saved = read_json(path)
    expected = trial.get("initial_settings", trial["settings"])
    # Keep the original launch file immutable; extensions use resume-settings.
    if (training_identity(saved) != training_identity(expected)
            or saved.get("output") != expected.get("output") or saved.get("tag") != expected.get("tag")
            or type(saved.get("max_epochs")) is not int
            or not 1 <= saved["max_epochs"] <= expected["max_epochs"]):
        raise ValueError(f"trial settings were edited: {path}; refusing to overwrite")


def rows_digest(rows: list[dict]) -> str:
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def epoch_settings(trial: dict, epoch: int, rows: list[dict]) -> dict:
    saved = trial.get("epoch_settings", {}).get(str(epoch))
    # A rollback/retraining changes the log: never label new results with old settings.
    if saved is not None and saved["rows_digest"] == rows_digest(rows):
        return saved["settings"]
    return trial["settings"]


def remember_completed_epoch_settings(directory: Path, trial: dict) -> None:
    try:
        rows = log_rows(directory)
    except (ValueError, csv.Error):
        if has_resume_checkpoint(directory):
            raise
        return  # The unsaved attempt will be archived and restarted.
    for epoch in sorted({int(r["epoch"]) for r in rows}):
        group = [r for r in rows if int(r["epoch"]) == epoch]
        settings = epoch_settings(trial, epoch, group)
        resolved = resolve_epoch_settings(settings, epoch, historical=True)
        if int(group[-1]["superbatch"]) == (resolved.get("warmup_sb", 0) if epoch == 0 else resolved["superbatches"]):
            trial.setdefault("epoch_settings", {})[str(epoch)] = {
                "rows_digest": rows_digest(group), "settings": copy.deepcopy(settings),
            }


def latest_resume_checkpoint(directory: Path):
    """Follow the trainer's checkpoint ordering and read its actual position."""
    named = legacy = None
    if not directory.is_dir():
        return None
    for path in directory.iterdir():
        numbered = re.fullmatch(r"[0-9]+", path.name)
        if not numbered and not re.fullmatch(r"[0-9]{4,}-[0-9]{4,}sb", path.name):
            continue
        position = checkpoint_metadata_position(path)
        if position is None:
            continue
        # Rust max_by_key keeps the last equal item. It selects the highest
        # legacy sequence number first, then compares its log to named saves.
        if numbered:
            number = int(path.name)
            if number <= 2**64 - 1 and (legacy is None or number >= legacy[0]):
                legacy = number, path, position
        elif named is None or position >= named[1]:
            named = path, position
    if legacy is not None and (named is None or legacy[2] >= named[1]):
        return legacy[1], legacy[2]
    return named


def check_sfnnv20_resume(directory: Path, settings: dict) -> None:
    """Mirror the trainer's checkpoint checks before updating grid history."""
    if not str(settings.get("arch", "")).upper().startswith(("SFNN2_", "SFNNV20_")):
        return
    checkpoint = latest_resume_checkpoint(directory)
    if checkpoint is None:
        return
    path, (epoch, sb) = checkpoint
    if path.name.isdigit():
        raise ValueError(f"{path}: SFNNv20 requires an epoch-superbatch checkpoint directory")

    # Check f32 values, not the spelling of Rust's shortest decimal serialization.
    def f32(value):
        if type(value) not in (int, float) or not math.isfinite(value) or abs(value) > 3.4028235e38:
            raise ValueError(f"{path}: invalid float value {value!r}")
        return struct.unpack("f", struct.pack("f", value))[0]

    # The native checkpoint embeds these in ReferenceIdentity, even outside
    # one-cycle. Use the immutable copy in the selected checkpoint, never the
    # mutable grid manifest. Older saves may lack the settings copy.
    settings_path = path / "bulletou-settings.json"
    if settings_path.is_file():
        saved_settings = {k.replace("-", "_"): v for k, v in read_json(settings_path).items() if v is not None}
        for key, default in (("batch_size", 65536), ("score_drop_abs", 0), ("lr", 0.000875)):
            saved = saved_settings.get(key, default)
            requested = settings.get(key, default)
            if key == "lr":
                # The trainer builds the input identity from the initial LR.
                saved = f32(saved.get("epoch1") if isinstance(saved, dict) else saved)
                requested = f32(requested.get("epoch1") if isinstance(requested, dict) else requested)
            if saved != requested:
                raise ValueError(f"{path}: checkpoint {key} is {saved}, requested {requested}")
    else:
        saved_settings = {}
    try:
        length = (path / "epoch_superbatches.txt").read_text(encoding="utf-8").strip()
        if not re.fullmatch(r"[+]?[0-9]+", length) or int(length) > 2**64 - 1:
            raise ValueError("invalid saved epoch length")
        length = int(length)
    except (OSError, ValueError):
        length = saved_settings.get("superbatches") if epoch else saved_settings.get("warmup_sb")
        if isinstance(length, dict):
            length = resolve_epoch_settings({"superbatches": length}, epoch)["superbatches"]
    if type(length) is not int or not 0 < sb <= length:
        raise ValueError(f"{path}: invalid saved epoch length for sb {sb}")

    batches_path = path / "sfnn2-batches-per-superbatch.txt"
    try:
        batches = batches_path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        raise ValueError(f"{path}: missing {batches_path.name}") from None
    lines = (path / "learn.log").read_text(encoding="utf-8").splitlines()
    last = next((line for line in reversed(lines[1:]) if line.strip()), "")
    fields = last.split(",", 4)
    recorded = fields[3] if len(fields) > 3 else ""
    if (not re.fullmatch(r"[+]?[0-9]+", batches) or not 0 < int(batches) < 2**64
            or not re.fullmatch(r"[+]?[0-9]+", recorded) or int(recorded) != int(batches)):
        raise ValueError(f"{path}: invalid or inconsistent saved batches per superbatch")

    # New SFNNv20 checkpoints persist the actual number of completed SBs.
    # Older checkpoints reconstruct it in the trainer.
    try:
        completed = (path / "sfnn2-completed-superbatches.txt").read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        pass
    else:
        positions = last.split(",", 12)[11]
        batch_size = settings.get("batch_size", 65536)
        if (not re.fullmatch(r"[+]?[0-9]+", completed) or not re.fullmatch(r"[+]?[0-9]+", positions)
                or not sb <= int(completed) <= int(positions) // batch_size):
            raise ValueError(f"{path}: invalid SFNNv20 cumulative superbatch count")

    for key, legacy, default in (("optimizer", "radam", "ranger"), ("loss", "bce", "bce")):
        try:
            saved = (path / f"sfnn2-{key}.txt").read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            saved = legacy
        requested = settings.get(key, default)
        if saved != requested:
            raise ValueError(f"{path}: checkpoint {key} is {saved}, requested {requested}")

    files = [name for name in ("one-cycle", "wsd") if (path / f"{name}.json").exists()]
    if not files and uses_global_cycle(saved_settings):
        raise ValueError(f"{path}: checkpoint is missing LR cycle metadata")
    wsd = settings.get("lr_schedule") == "wsd"
    kind = "wsd" if wsd else "one-cycle"
    if files != ([kind] if uses_global_cycle(settings) else []):
        raise ValueError(f"{path}: cannot switch to or from one-cycle or wsd on resume")
    if not files:
        return
    cycle = read_json(path / f"{kind}.json")
    if wsd != isinstance(cycle.get("wsd"), dict):
        raise ValueError(f"{path}: invalid {kind} phase metadata")

    steps = settings.get("lr_total_steps")
    if steps is None:
        # SFNNv20 uses one update per batch and drops incomplete batches.
        batch = settings.get("batch_size", 65536)
        positions = settings.get("positions_per_superbatch", 100_000_000)
        if type(batch) is not int or batch <= 0 or type(positions) is not int or positions < batch:
            raise ValueError("invalid batch_size or positions_per_superbatch for cycle")
        total_sb = sum(resolve_epoch_settings(settings, epoch)["superbatches"]
                       for epoch in range(1, settings["max_epochs"] + 1))
        steps = total_sb * (positions // batch)
    if type(steps) is not int or type(cycle.get("steps")) is not int or steps != cycle["steps"]:
        raise ValueError(f"{path}: {kind} steps differ: saved={cycle.get('steps')}, requested={steps}. "
                         "Check lr_total_steps and the epoch lengths.")
    for field, key, default in (("peak", "lr", 0.000875), ("warmup", "lr_warmup_pct", 0.2),
                                ("div", "lr_div_factor", 25), ("final_div", "lr_final_div_factor", 10000)):
        requested = settings.get(key, default)
        if f32(cycle.get(field)) != f32(requested):
            raise ValueError(f"{path}: {kind} {key} differs: saved={cycle[field]}, requested={requested}")
    if wsd:
        # Rust serializes the f32 fraction using its shortest round-trip decimal.
        warmup = max(1, math.floor(steps * cycle["warmup"]))
        decay = max(1, math.floor(steps * settings.get("lr_decay_pct", 0.25)))
        if cycle["wsd"] != {"warmup_steps": warmup, "decay_start": max(warmup, steps - decay)}:
            raise ValueError(f"{path}: wsd phases differ; check lr_warmup_pct and lr_decay_pct")


def ft_factorizer_schedule_compatible(directory: Path, requested: dict) -> bool:
    """A retained ON checkpoint may stay ON or fold OFF; OFF cannot become ON."""
    checkpoint = latest_resume_checkpoint(directory)
    if checkpoint is None:
        return False
    path, (epoch, sb) = checkpoint
    try:
        saved = canonical_factorizer_names(read_json(path / "bulletou-settings.json"))
        saved_on = resolve_epoch_settings(saved, epoch, historical=True).get("sfnn_ft_factorizer", True)
        saved_sbs_path = path / "epoch_superbatches.txt"
        saved_sbs = int(saved_sbs_path.read_text().strip()) if saved_sbs_path.is_file() else resolve_epoch_settings(saved, epoch, historical=True)["superbatches"]
        requested_sbs = resolve_epoch_settings(requested, epoch)["superbatches"]
        start_epoch = epoch if sb < saved_sbs and sb < requested_sbs else epoch + 1
        requested_on = resolve_epoch_settings(requested, start_epoch).get("sfnn_ft_factorizer", True)
        return type(saved_on) is bool and type(requested_on) is bool and (saved_on or not requested_on)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return False


def backup_summary_before_rollback(directory: Path) -> Path | None:
    checkpoint = latest_resume_checkpoint(directory)
    summary = directory / SUMMARY_CSV_NAME
    if checkpoint is None or not summary.is_file():
        return None
    _, anchor = checkpoint
    if not any((int(row["epoch"]), int(row["superbatch"])) > anchor for row in log_rows(directory)):
        return None
    backup = directory / f"{summary.stem}.before-rollback-{time.time_ns()}{summary.suffix}"
    with summary.open("rb") as src, backup.open("xb") as dst:
        shutil.copyfileobj(src, dst)
        dst.flush()
        os.fsync(dst.fileno())
    return backup


def plan_resume(root: Path, stored: dict, requested: dict) -> tuple[dict, set[int]]:
    """Read-only reconciliation. Preserve IDs, folders and unselected conditions."""
    stored = canonical_factorizer_names(stored)
    requested = canonical_factorizer_names(requested)
    if (stored.get("version") != 1 or any(stored.get(k) != requested.get(k) for k in ("exe", "cwd"))
            or not set(requested["axes"]).issubset(stored.get("axes", {}))):
        raise ValueError("existing grid manifest differs: resume requires the same executable path and cwd; adding grid axis names is not supported")
    removed_axes = set(stored["axes"]) - set(requested["axes"])
    # Keep original parameters/axes as persistent identities. Removed axes
    # no longer override candidate settings; epoch history retains old values.
    merged = copy.deepcopy(stored)
    merged["changed_setting_columns"] = changed_setting_columns(stored)
    selected = set()
    ordered_ids = []
    report_epochs = set(stored["report_epochs"]) | set(requested["report_epochs"])
    for candidate in requested["trials"]:
        matches = [t for t in merged["trials"]
                   if {k: v for k, v in t["parameters"].items() if k not in removed_axes} == candidate["parameters"]]
        if removed_axes and len(matches) != 1:
            raise ValueError(
                f"cannot resume after removing grid axes {', '.join(sorted(removed_axes))}: "
                f"remaining condition {candidate['parameters']} matches {len(matches)} existing trials "
                f"(ids={[t['id'] for t in matches]}). Keep the removed --grid options to select one existing trial; "
                "nothing was overwritten.")
        if not matches:
            trial = copy.deepcopy(candidate)
            trial["id"] = max(t["id"] for t in merged["trials"]) + 1
            trial["name"] = f"trial{trial['id']:04}-" + candidate["name"].split("-", 1)[1]
            trial["settings"]["output"] = str(root / trial["name"])
            trial["settings"]["tag"] = trial["name"]
            if trial_dir(root, trial).exists():
                raise ValueError(f"new condition output already exists: {trial_dir(root, trial)}")
            merged["trials"].append(trial)
            for key, value in trial["parameters"].items():
                if value not in merged["axes"][key]:
                    merged["axes"][key].append(value)
            selected.add(trial["id"])
            ordered_ids.append(trial["id"])
            continue
        if len(matches) != 1:
            raise ValueError(f"existing grid manifest differs: no unique existing condition for {candidate['parameters']}")
        trial = matches[0]
        old, new = trial["settings"]["max_epochs"], candidate["settings"]["max_epochs"]
        defaults = {"backend": "cuda-cpp", "sfnn_ft_factorizer": True, "sfnn_threat_factorizer": False, "threat_square_factorize": False}
        layout_keys = ["arch", "backend", "sfnn_threat_width", "sfnn_threat_factorizer", "threat_square_factorize"]
        if not str(candidate["settings"].get("arch", "")).startswith("SFNN_halfka2_"):
            layout_keys.append("sfnn_ft_factorizer")
        directory = trial_dir(root, trial)
        incompatible = [k for k in layout_keys
                        if trial["settings"].get(k, defaults.get(k)) != candidate["settings"].get(k, defaults.get(k))
                        and not (k == "sfnn_ft_factorizer" and
                                 ft_factorizer_schedule_compatible(directory, candidate["settings"]))]
        if incompatible:
            raise ValueError(
                f"trial {trial['id']}: checkpoint-incompatible settings changed: {', '.join(incompatible)}\n"
                + settings_diff({k: trial["settings"].get(k, defaults.get(k)) for k in incompatible},
                                {k: candidate["settings"].get(k, defaults.get(k)) for k in incompatible})
                + "\nUse a new grid root for a different network layout. Nothing was overwritten.")
        check_trial_settings_file(directory, trial)
        check_sfnnv20_resume(directory, candidate["settings"])
        updated = {**candidate["settings"], "output": trial["settings"]["output"], "tag": trial["settings"]["tag"]}
        if trial["settings"] != updated:
            merged["changed_setting_columns"] = list(dict.fromkeys([
                *merged["changed_setting_columns"], *changed_setting_keys(trial["settings"], updated),
            ]))
            remember_completed_epoch_settings(directory, trial)
            trial.setdefault("initial_settings", copy.deepcopy(trial["settings"]))
            trial["settings"] = updated
        if new > old:
            report_epochs.update(range(old + 1, new + 1))
        selected.add(trial["id"])
        ordered_ids.append(trial["id"])
    merged["report_epochs"] = sorted(report_epochs)
    # IDs identify persistent outputs; list order follows this invocation's CLI.
    ordered = [next(t for t in merged["trials"] if t["id"] == trial_id) for trial_id in ordered_ids]
    merged["trials"] = ordered + [t for t in merged["trials"] if t["id"] not in selected]
    return merged, selected


def summarize(root: Path, plan: dict, epochs=None, *, trial_rows=None) -> tuple[list[str], list[dict]]:
    plan = canonical_factorizer_names(plan)
    parameter_columns = list(dict.fromkeys([*plan["axes"], *COMMON_COLUMNS]))
    all_settings = [settings for trial in plan["trials"]
                    for settings in [trial["settings"],
                                     *[e["settings"] for e in trial.get("epoch_settings", {}).values()]]]
    all_optim_keys = {"sfnn_ft_fp16", "sfnn_ft_fp16_grad", "sfnn_ft_fp16_act", "sfnn_ft_fp16_moments"}
    parameter_columns = [key for key in parameter_columns
                         if any(key in settings or (key in all_optim_keys and (settings.get("all_optim") is True
                                or isinstance(settings.get("all_optim"), dict)))
                                for settings in all_settings)]
    parameter_columns = list(dict.fromkeys([*parameter_columns, *changed_setting_columns(plan)]))
    parameter_columns = list(dict.fromkeys([*parameter_columns,
        *(key for settings in all_settings for key, value in settings.items() if isinstance(value, (dict, list)))]))
    fields = ["trial", "epoch", "superbatch", *METRICS, *LAST8_METRICS, *GPTQ_METRICS, "positions",
              *parameter_columns, "status", "trial_status", "output_dir", "checkpoint"]
    # Generic grid keys must not duplicate metric/status columns.
    fields = list(dict.fromkeys(fields))
    result = []
    for trial in plan["trials"]:
        directory = trial_dir(root, trial)
        state_path = directory / "grid-state.json"
        state = read_json(state_path) if state_path.is_file() else {}
        trial_status = state.get("status", "pending")
        rows = trial_rows[trial["id"]] if trial_rows is not None and trial["id"] in trial_rows else log_rows(directory)
        if is_complete(directory, trial, state, rows):
            trial_status = "done"
        elif trial_status == "done":
            trial_status = "incomplete"
        report_epochs = list(epochs or plan["report_epochs"])
        if trial["settings"].get("warmup_sb", 0) > 0 and 0 not in report_epochs:
            report_epochs = [0, *report_epochs]
        for epoch in report_epochs:
            if epoch > trial["settings"]["max_epochs"]:
                continue  # Unselected conditions were not extended.
            group = [row for row in rows if int(row["epoch"]) == epoch]
            last = group[-1] if group else {}
            settings = resolve_epoch_settings(epoch_settings(trial, epoch, group), epoch, historical=True)
            closed = last and int(last["superbatch"]) == (settings.get("warmup_sb", 0) if epoch == 0 else settings["superbatches"])
            row = {key: settings.get(key, "") for key in parameter_columns}
            if isinstance(row.get("teacher"), list):
                row["teacher"] = json.dumps(row["teacher"], ensure_ascii=False, separators=(",", ":"))
            if not closed:
                row.update(trial=trial["id"], epoch=epoch,
                           status="incomplete" if trial_status == "done" else trial_status,
                           trial_status=trial_status, output_dir=str(directory))
                result.append(row)
                continue
            status = "done"
            row.update(trial=trial["id"], epoch=epoch, superbatch=last.get("superbatch", ""),
                       status=status, trial_status=trial_status,
                       output_dir=str(directory),
                       checkpoint=checkpoint_path(directory, last))
            for key in (*METRICS, "positions"):
                value = last.get(key, "")
                row[key] = value if numeric(value) is not None else ""
            row.update(gptq_checkpoint_metrics(directory, last))
            # Last eight SB numbers, not the last eight validation events.
            window = [r for r in group
                      if int(last["superbatch"]) - 8 < int(r["superbatch"]) <= int(last["superbatch"])]
            for metric, name in zip(METRICS, LAST8_METRICS):
                measured = [v for r in window if (v := numeric(r.get(metric))) is not None]
                if measured:
                    row[name] = format(math.fsum(v / len(measured) for v in measured), ".10f")
            result.append(row)
    return fields, result


def write_summary(root: Path, plan: dict, path: Path, epochs=None, *, trial_rows=None) -> list[dict]:
    fields, rows = summarize(root, plan, epochs, trial_rows=trial_rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)
    return rows


def try_write_training_summary(root: Path, plan: dict, path: Path) -> list[dict] | None:
    """A derived report must never abort training or hide the child's exception.

    Keep write_summary strict for --summary-only and the live updater (which
    already retries). State/manifest writes deliberately remain fatal.
    """
    try:
        return write_summary(root, plan, path)
    except (OSError, ValueError, csv.Error) as exc:
        print(warning_console_line(
            f"[WARN] summary update deferred: {path}: {exc}. "
            "This report failure does not abort training; retry at the next summary update or regenerate with --summary-only."
        ), flush=True)
        return None


@contextmanager
def live_summary_updates(root: Path, plan: dict, path: Path, trial: dict, *, interval=30.0):
    """Publish completed epochs while the child is alive, even if stdout is quiet.

    Stop/join before the main thread updates state or writes its final summary.
    CSV read/write failures are retried, never used to terminate training.
    """
    stop = threading.Event()
    directory = trial_dir(root, trial)

    def closed_rows(rows):
        closed = []
        # log_rows sorts by epoch and SB. Match summarize's historical settings
        # and final-row check, even after the run changes its epoch lengths.
        for epoch, epoch_rows in itertools.groupby(rows, key=lambda r: int(r["epoch"])):
            group = list(epoch_rows)
            settings = resolve_epoch_settings(epoch_settings(trial, epoch, group), epoch, historical=True)
            end = settings.get("warmup_sb", 0) if epoch == 0 else settings["superbatches"]
            if int(group[-1]["superbatch"]) == end:
                closed.append(group[-1])
        return closed

    initial_closed = closed_rows(log_rows(directory))
    previous = (initial_closed, gptq_summary_signature(directory, initial_closed))

    def watch():
        nonlocal previous
        warned = None
        while not stop.wait(interval):
            try:
                rows = log_rows(directory, live=True)
                closed = closed_rows(rows)
                signature = (closed, gptq_summary_signature(directory, closed))
                if signature == previous:
                    continue
                # Use the same complete snapshot for detection and aggregation.
                write_summary(root, plan, path, trial_rows={trial["id"]: rows})
                previous = signature
                warned = None
                completed = closed[-1]["epoch"] if closed else "none"
                print(f"[SUMMARY] trial={trial['id']} completed_epoch={completed} updated: {path}", flush=True)
            except (OSError, ValueError, csv.Error) as exc:
                message = str(exc)
                if message != warned:
                    print(f"[WARN] live summary update deferred; will retry: {message}", flush=True)
                    warned = message

    thread = threading.Thread(target=watch, name="grid-epoch-summary", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


def print_leaders(rows: list[dict]) -> None:
    for epoch in sorted({r["epoch"] for r in rows}):
        complete = [r for r in rows if r["epoch"] == epoch and r["status"] == "done"]
        for metric in METRICS:
            measured = [r for r in complete if numeric(r[metric]) is not None]
            if measured:
                choose = min if "loss" in metric else max
                best = choose(measured, key=lambda r: numeric(r[metric]))
                print(f"[BEST] epoch={epoch} {metric}={best[metric]} trial={best['trial']} (epoch end)", flush=True)


def stop_child(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=15)


def trial_console_line(trial_id: int, line: str) -> str:
    text = f"[TRIAL {trial_id}] {line}"
    return warning_console_line(text) if re.match(r"\s*(?:WARN(?:ING)?:|\[WARN(?:ING)?\])", line) else text


def warning_console_line(text: str) -> str:
    color_mode = os.environ.get("BULLETOU_COLOR", "auto").lower()
    color = ("NO_COLOR" not in os.environ and color_mode != "never"
             and (color_mode == "always" or (sys.stdout.isatty() and os.environ.get("TERM") != "dumb")))
    if color:
        ending = "\n" if text.endswith("\n") else ""
        return "\x1b[1;33m" + text.rstrip("\n") + "\x1b[0m" + ending
    return text


def run_child(command: list[str], directory: Path, cwd: str, trial_id: int) -> tuple[int, float]:
    start = time.monotonic()
    # Append so interrupted attempts remain inspectable, including settings/build
    # banners. The child still writes its normal summary and checkpoints itself.
    with (directory / "stdout.log").open("a", encoding="utf-8", buffering=1) as log:
        log.write("\n[COMMAND] " + subprocess.list2cmdline(command) + "\n")
        with subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace", bufsize=1) as proc:
            try:
                for line in proc.stdout:
                    print(trial_console_line(trial_id, line), end="", flush=True)
                    log.write(line)
                code = proc.wait()
            except BaseException:
                stop_child(proc)
                raise
    return code, time.monotonic() - start


def command_for(plan: dict, directory: Path, resume: bool, verbose: bool = False) -> list[str]:
    filename = "bulletou-resume-settings.json" if resume else "bulletou-run-settings.json"
    command = [plan["exe"], "--settings-file", str(directory / filename)]
    if resume:
        command.append("--resume")
    if verbose:
        command.append("--verbose")
    return command


def resume_settings(settings: dict) -> dict:
    # BulletOu rejects explicit initial-state plus --resume. The trial's own
    # resume-config/checkpoints now own both weights and dataloader position.
    return {key: value for key, value in settings.items()
            if key not in {"initial_state", "initial_dataloader_pos", "transfer_radam_momentum"}}


def record_settings_launch(directory: Path, trial: dict, resume: bool) -> None:
    path = directory / "grid-settings-history.json"
    history = read_json(path) if path.exists() else {"launches": []}
    rows = log_rows(directory)
    history["launches"].append({
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "resume": resume,
        "log_last_point_before_launch": (
            {"epoch": int(rows[-1]["epoch"]), "superbatch": int(rows[-1]["superbatch"])} if rows else None),
        "settings": copy.deepcopy(trial["settings"]),
        "effective_settings": resume_settings(trial["settings"]) if resume else copy.deepcopy(trial["settings"]),
    })
    atomic_json(path, history)


def main(argv=None) -> int:
    args = parse_args(argv)
    root = args.output_folder.resolve()
    manifest_path = root / MANIFEST
    summary_path = (args.summary_csv or root / "grid_summary.csv").resolve()
    if summary_path.suffix.lower() != ".csv" or summary_path.is_relative_to(root / "trials"):
        raise ValueError("--summary-csv must be a .csv file outside trials/ (source logs are never overwritten)")
    if args.summary_only:
        plan = read_json(manifest_path)
        if plan.get("version") != 1:
            raise ValueError("unsupported grid manifest version")
        validate_summary_path(root, plan, summary_path)
        with grid_lock(root):
            rows = write_summary(root, plan, summary_path, sorted(set(args.epochs)) if args.epochs else None)
        print_leaders(rows)
        print(f"[SUMMARY] {summary_path}", flush=True)
        return 0

    plan = make_plan(args)
    stored = read_json(manifest_path) if manifest_path.is_file() else None
    selected = {t["id"] for t in plan["trials"]}
    if stored is not None and args.resume:
        plan, selected = plan_resume(root, stored, plan)
    elif stored is not None and stored != plan:
        raise ValueError("existing grid manifest differs from this plan; restore the original settings/grid or choose a different --output-folder (nothing was overwritten)")
    validate_summary_path(root, plan, summary_path)
    execution_plan = {**plan, "trials": [t for t in plan["trials"] if t["id"] in selected]}
    preflight_exe(execution_plan)
    print(f"[CONFIG] conditions={len(selected)} total_conditions={len(plan['trials'])} report_epochs={plan['report_epochs']} sequential=true", flush=True)
    if stored is not None and args.resume:
        for trial in execution_plan["trials"]:
            old = next((t for t in stored["trials"] if t["id"] == trial["id"]), None)
            if old is None:
                print(f"[ADD PLAN] trial={trial['id']} parameters={trial['parameters']} output={trial_dir(root, trial)}", flush=True)
                continue
            print(f"[RESUME PLAN] trial={trial['id']} parameters={trial['parameters']} max_epochs={old['settings']['max_epochs']}->{trial['settings']['max_epochs']} output={trial_dir(root, trial)}", flush=True)
            changes = settings_diff(old["settings"], trial["settings"])
            if changes:
                print(f"[SETTINGS CHANGED] trial={trial['id']} (applies on next launch)\n{changes}", flush=True)
    print("[CONFIG] output/output_folder/tag/resume are controlled per trial; all other common settings are preserved", flush=True)
    print(f"[CONFIG] relative teacher/input paths use cwd={plan['cwd']}", flush=True)
    objective_keys = {"wrm_target_scaling", "wrm_target_offset", "wrm_target_epsilon", "wrm_in_scaling", "wrm_in_offset",
                      "wrm_nnue2score", "scale", "fv_scale", "loss_pow_exp", "lambda",
                      "win_rate_model", "loss_sigmoid_mse", "loss_bce_with_logits", "loss"}
    if any(key in objective_keys and len(values) > 1 for key, values in plan["axes"].items()):
        print("[WARN] this grid varies loss/score conversion settings; raw loss/qloss rankings are not a common-objective comparison", flush=True)
    for trial in plan["trials"]:
        s = trial["settings"]
        if s.get("validation_rate") == -1 or s.get("quantized_validation_rate") == -1:
            print(f"[WARN] trial={trial['id']}: validation disabled; unmeasured CSV cells will be blank", flush=True)
    if args.dry_run:
        for trial in execution_plan["trials"]:
            print(f"[PLAN {trial['id']}] {json.dumps(trial['parameters'], ensure_ascii=False)}", flush=True)
            print(f"  output={trial_dir(root, trial)}", flush=True)
            print(f"  settings={json.dumps(trial['settings'], ensure_ascii=False)}", flush=True)
        print("[DRY RUN] no files written; no training started", flush=True)
        return 0

    failures = 0
    with grid_lock(root):
        if args.resume:
            for trial in plan["trials"]:
                if trial["id"] in selected:
                    reject_interrupted_checkpoint_export(trial_dir(root, trial))
                    check_sfnnv20_resume(trial_dir(root, trial), trial["settings"])
        if manifest_path.is_file():
            if read_json(manifest_path) != stored:
                raise ValueError("grid manifest changed before lock acquisition")
            if stored != plan:
                atomic_json(manifest_path, plan)
        else:
            if (root / "trials").exists() or any(root.glob("trial*")) or summary_path.exists():
                raise ValueError("output contains trial directories or a summary but no manifest; use an empty grid root")
            atomic_json(manifest_path, plan)
        if args.resume:
            restart_unsaved_trials(root, plan, selected)
            atomic_json(manifest_path, plan)
        if try_write_training_summary(root, plan, summary_path) is not None:
            print(f"[SUMMARY] initialized: {summary_path}", flush=True)
        for trial in plan["trials"]:
            if trial["id"] not in selected:
                print(f"[SKIP] trial={trial['id']} not selected; existing results retained", flush=True)
                continue
            directory = trial_dir(root, trial)
            state_path = directory / "grid-state.json"
            state = read_json(state_path) if state_path.is_file() else {}
            if is_complete(directory, trial, state):
                print(f"[SKIP] trial={trial['id']} completed: {directory}", flush=True)
                continue
            resume = has_resume_checkpoint(directory)
            if (resume or log_rows(directory)) and not args.resume:
                raise ValueError(f"trial {trial['id']} is incomplete; rerun the same command with --resume")
            directory.mkdir(parents=True, exist_ok=True)
            settings_path = directory / "bulletou-settings.json"
            check_trial_settings_file(directory, trial)
            if not settings_path.exists():
                atomic_json(settings_path, trial.get("initial_settings", trial["settings"]))
            if resume:
                backup = backup_summary_before_rollback(directory)
                if backup is not None:
                    print(f"[BACKUP] summary before checkpoint rollback: {backup}", flush=True)
                atomic_json(directory / "bulletou-resume-settings.json", resume_settings(trial["settings"]))
            else:
                atomic_json(directory / "bulletou-run-settings.json", trial["settings"])
            command = command_for(plan, directory, resume, args.verbose)
            record_settings_launch(directory, trial, resume)
            old_elapsed = state.get("elapsed_seconds", 0)
            atomic_json(state_path, {"status": "running", "elapsed_seconds": old_elapsed})
            try_write_training_summary(root, plan, summary_path)
            print(f"[TRIAL {trial['id']} START] {trial['parameters']} resume={resume}", flush=True)
            print("[COMMAND] " + subprocess.list2cmdline(command), flush=True)
            started = time.monotonic()
            try:
                with live_summary_updates(root, plan, summary_path, trial):
                    code, elapsed = run_child(command, directory, plan["cwd"], trial["id"])
                rows = log_rows(directory)
                last = rows[-1] if rows else {}
                reached_end = (last.get("epoch") == str(trial["settings"]["max_epochs"])
                               and last.get("superbatch") == str(resolve_epoch_settings(trial["settings"], trial["settings"]["max_epochs"])["superbatches"]))
                status = "done" if code == 0 and reached_end else "failed"
                atomic_json(state_path, {"status": status, "exit_code": code,
                                       "elapsed_seconds": round(old_elapsed + elapsed, 3)})
            except BaseException:
                atomic_json(state_path, {"status": "interrupted", "elapsed_seconds": round(old_elapsed + time.monotonic() - started, 3)})
                try_write_training_summary(root, plan, summary_path)
                raise
            summaries = try_write_training_summary(root, plan, summary_path)
            print(f"[TRIAL {trial['id']} END] status={status} exit={code} elapsed={elapsed:.1f}s", flush=True)
            if summaries is not None:
                print(f"[SUMMARY] updated: {summary_path}", flush=True)
            if status != "done":
                failures += 1
                if not args.continue_on_error:
                    print(f"[ERROR] see {directory / 'stdout.log'}", flush=True)
                    return 1
        summaries = try_write_training_summary(root, plan, summary_path)
        if summaries is not None:
            print_leaders(summaries)
    if summaries is not None:
        print(f"[SUMMARY] {summary_path}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n[INTERRUPTED] stopped this grid's child; saved checkpoints remain. Use --resume.", flush=True)
        raise SystemExit(130)
    except (OSError, ValueError, csv.Error, subprocess.SubprocessError) as error:
        print(f"error: {error}", file=sys.stderr, flush=True)
        raise SystemExit(2)
