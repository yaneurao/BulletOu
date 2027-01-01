import csv
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import grid_search as grid


class GridSearchTests(unittest.TestCase):
    def test_sfnnv20_named_loss_with_score_filter(self):
        settings = {**self.common, "arch": "SFNNv20_halfkahm2_1536_16_64_k4k4",
                    "score_drop_abs": 4144, "loss": "wrm"}
        grid.check_settings(settings)
        grid.check_settings({**settings, "loss": "stockfish-2026"})
        grid.check_settings({**settings, "loss_pow_exp": 1.5})
        for cap in (0, 32000):
            grid.check_settings({**settings, "validation_score_drop_abs": cap})
        for cap in (-1, 65536, True, 0.5):
            with self.assertRaises(ValueError):
                grid.check_settings({**settings, "validation_score_drop_abs": cap})
        for extra in ({"loss_bce_with_logits": True}, {"loss_pow_exp": 0.9}, {"loss_pow_exp": True}):
            with self.assertRaises(ValueError):
                grid.check_settings({**settings, **extra})

    def test_threat_square_factor_settings(self):
        settings = {**self.common, "arch": "SFNNv20_halfkahm2_ThreatFullSD_1536_16_64_k29k29",
                    "sfnn_threat_width": 512, "sfnn_threat_factorizer": True,
                    "threat_square_factorize": True, "threat_pair_virtual_lr_mult": 1.0,
                    "threat_square_virtual_lr_mult": 0.15}
        grid.check_settings(settings)
        for key, value in (("sfnn_threat_width", 510), ("sfnn_threat_factorizer", False),
                           ("threat_square_factorize", 1), ("threat_pair_virtual_lr_mult", -1),
                           ("threat_square_virtual_lr_mult", float("inf"))):
            with self.assertRaises(ValueError):
                grid.check_settings({**settings, key: value})

    def test_full_threat_king_pair_width_limits(self):
        for king in ("k3k3", "k5k5", "k8k8", "k9k9z", "k13k13z", "k21k21", "k29k29", "k29k29_hand4", "k8k8_hand64z"):
            settings = {**self.common, "arch": f"SFNNv20_halfkahm2_ThreatFullSD_1536_16_64_{king}",
                        "sfnn_threat_width": 512, "optimizer": "ranger", "ft_grad_keep": 0.5,
                        "ft_update_interval": 3, "ft_grad_keep_from_l1": True}
            grid.check_settings(settings)
            with self.assertRaisesRegex(ValueError, "cannot exceed"):
                grid.check_settings({**settings, "sfnn_threat_width": 1538})

    def test_ft_grad_keep_from_l1_requires_packed_threat(self):
        settings = {**self.common, "arch": "SFNNv20_halfkahm2_ThreatFullSD_2304_16_64_k4k4",
                    "ft_grad_keep_from_l1": True, "ft_grad_keep": {"epoch1": 1.0, "epoch3": 0.5}}
        with self.assertRaisesRegex(ValueError, "packed Threat"):
            grid.check_settings(settings)
        settings["sfnn_threat_width"] = 512
        grid.check_settings(settings)
        for bad in ("true", 1, None):
            with self.assertRaisesRegex(ValueError, "true/false"):
                grid.check_settings({**settings, "ft_grad_keep_from_l1": bad})

    def test_ft_update_interval_epoch_schedule(self):
        settings = {**self.common, "arch": "SFNNv20_halfkahm2_ThreatFullSD_2304_16_64_k4k4",
                    "sfnn_threat_width": 512, "optimizer": "ranger",
                    "ft_grad_keep": {"epoch1": 1.0, "epoch3": 0.5, "epoch14": 1.0},
                    "ft_update_interval": {"epoch1": 1, "epoch3": 3, "epoch14": 1}}
        grid.check_settings(settings)
        for epoch, expected in [(1, 1), (3, 3), (13, 3), (14, 1)]:
            self.assertEqual(grid.resolve_epoch_settings(settings, epoch)["ft_update_interval"], expected)
        for bad in [0, 4, 3.0, True, "2", 6, {"epoch1": 1, "epoch3": 3}]:
            with self.assertRaises(ValueError):
                grid.check_settings({**settings, "ft_update_interval": bad})
        with self.assertRaises(ValueError):
            grid.check_settings({**settings, "optimizer": "radam"})

    def test_ft_grad_keep_epoch_schedule(self):
        schedule = {"epoch1": 1.0, "epoch3": 0.5, "epoch5": 1.0}
        for epoch, expected in [(1, 1.0), (2, 1.0), (3, 0.5), (4, 0.5), (5, 1.0)]:
            self.assertEqual(grid.resolve_epoch_settings({"ft_grad_keep": schedule}, epoch)["ft_grad_keep"], expected)
        for bad in (0.049, 1.01, True, "0.5"):
            with self.assertRaises(ValueError):
                grid.resolve_epoch_settings({"ft_grad_keep": {"epoch1": 1.0, "epoch3": bad}}, 1)

    def test_sfnnv20_teacher_epoch_schedule(self):
        schedule = {"epoch1": "old", "epoch9": "new", "epoch11": "old"}
        settings = {**self.common, "arch": "SFNNv20_halfkahm2_1024_16_32_k3k3_progress8", "teacher": schedule}
        grid.check_settings(settings)
        for epoch, expected in [(1, "old"), (8, "old"), (9, "new"), (10, "new"), (11, "old")]:
            self.assertEqual(grid.resolve_epoch_settings(settings, epoch)["teacher"], expected)
        for bad in ("", " ", 123, True):
            with self.assertRaises(ValueError):
                grid.resolve_epoch_settings({"teacher": {"epoch1": bad}}, 1)
        with self.assertRaises(ValueError):
            grid.check_settings({**settings, "arch": "SFNN_halfkahm2_1024_15_64_k3k3_progress8"})

    def test_single_teacher_array_preserves_legacy_trial_name_and_settings(self):
        original = grid.make_plan(grid.parse_args(self.argv))
        grid.atomic_json(self.settings_path, {**self.common, "teacher": [self.common["teacher"]]})
        self.assertEqual(original["trials"], grid.make_plan(grid.parse_args(self.argv))["trials"])

    def test_parallel_teacher_summary_preserves_array_order_and_literal_paths(self):
        paths = ["D:/first,part.bin", r"C:\second.psv"]
        settings = {**self.common, "arch": "SFNNv20_halfkahm2_1024_16_32_k3k3_progress8"}
        for teacher in [paths, {"epoch1": paths, "epoch2": "next.bin"}]:
            grid.atomic_json(self.settings_path, {**settings, "teacher": teacher})
            path = self.output / "grid_summary.csv"
            grid.write_summary(self.output, self.plan(), path)
            rows = self.csv_rows(path)
            self.assertEqual(json.loads(rows[0]["teacher"]), paths)
            if isinstance(teacher, dict):
                self.assertEqual(rows[1]["teacher"], "next.bin")

    def test_parallel_teacher_arrays(self):
        settings = {**self.common, "arch": "SFNNv20_halfkahm2_1024_16_32_k3k3_progress8"}
        paths = ["D:/part 1", "C:/part2"]
        grid.check_settings({**settings, "teacher": paths})
        grid.check_settings({**settings, "arch": settings["arch"].replace("SFNNv20", "SFNN2"), "teacher": paths})
        schedule = {**settings, "teacher": {"epoch1": paths, "epoch13": "next"}}
        grid.check_settings(schedule)
        self.assertEqual(grid.resolve_epoch_settings(schedule, 12)["teacher"], paths)
        self.assertEqual(grid.resolve_epoch_settings(schedule, 13)["teacher"], "next")
        for bad in ([], [" "], ["ok", None], [["nested"]]):
            with self.assertRaises(ValueError):
                grid.check_settings({**settings, "teacher": bad})

    def test_gptq_epoch_schedule(self):
        settings = {"sfnn_gptq": {"epoch1": True, "epoch13": False}}
        self.assertTrue(grid.resolve_epoch_settings(settings, 12)["sfnn_gptq"])
        self.assertFalse(grid.resolve_epoch_settings(settings, 13)["sfnn_gptq"])
        with self.assertRaises(ValueError):
            grid.resolve_epoch_settings({"sfnn_gptq": {"epoch1": 1}}, 1)

    def test_l1_initial_lr_suppression_setting(self):
        key = "sfnn_l1_initial_lr_suppress_sb"
        grid.check_settings({**self.common, key: 32})
        for bad in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                grid.check_settings({**self.common, key: bad})
        with self.assertRaises(ValueError):
            grid.check_settings({**self.common, key: 32, "lr_schedule": "plateau"})
        with self.assertRaises(ValueError):
            grid.check_settings({**self.common, key: {"epoch1": 32}})

    def test_l1_revive_lr_suppression_setting(self):
        key = "sfnn_l1_revive_lr_suppress_sb"
        settings = {**self.common, key: {"epoch1": 0, "epoch2": 16}}
        grid.check_settings(settings)
        self.assertEqual(grid.resolve_epoch_settings(settings, 2)[key], 16)
        for bad in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                grid.check_settings({**self.common, key: bad})
            with self.assertRaises(ValueError):
                grid.resolve_epoch_settings({key: {"epoch1": bad}}, 1)
        with self.assertRaises(ValueError):
            grid.check_settings({**self.common, key: 16, "lr_schedule": "plateau"})

    def test_superbatches_epoch_schedule_and_completion(self):
        schedule = {"epoch1": 64, "epoch10": 324}
        self.assertEqual(grid.resolve_epoch_settings({"superbatches": schedule}, 9)["superbatches"], 64)
        self.assertEqual(grid.resolve_epoch_settings({"superbatches": schedule}, 10)["superbatches"], 324)
        for bad in [0, -1, 1.5, True]:
            with self.assertRaises(ValueError):
                grid.resolve_epoch_settings({"superbatches": {"epoch1": 64, "epoch10": bad}}, 1)
        settings = {**self.common, "superbatches": schedule, "max_epochs": 10}
        grid.check_settings(settings)
        trial = {"settings": settings}
        rows = [{"epoch": "10", "superbatch": "324"}]
        self.assertTrue(grid.is_complete(self.output, trial, {"status": "done"}, rows))
        self.assertFalse(grid.is_complete(self.output, trial, {"status": "done"}, [{"epoch": "10", "superbatch": "64"}]))
        grid.atomic_json(self.settings_path, settings)
        plan = self.plan([])
        self.assertEqual(plan["trials"][0]["settings"]["superbatches"], schedule)
        overridden = self.plan(["--superbatches", "32"])
        self.assertEqual(overridden["trials"][0]["settings"]["superbatches"], 32)

    def test_superbatches_schedule_report_and_saved_epoch_history(self):
        grid.atomic_json(self.settings_path, {**self.common, "superbatches": {"epoch1": 4, "epoch2": 8}})
        plan = self.plan([])
        trial = plan["trials"][0]
        directory = grid.trial_dir(self.output, trial)
        self.summary(directory, [self.metrics(epoch=1, sb=4), self.metrics(epoch=2, sb=8)])
        grid.remember_completed_epoch_settings(directory, trial)
        self.assertEqual(set(trial["epoch_settings"]), {"1", "2"})
        trial["settings"]["superbatches"] = 16
        _, report = grid.summarize(self.output, plan)
        old = [r for r in report if r["trial"] == trial["id"]]
        self.assertEqual([r["superbatches"] for r in old], [4, 8])
        self.assertTrue(all(r["status"] == "done" for r in old))

    def test_historical_removed_revival_schedules_remain_reportable(self):
        settings = {"sfnn_l1_revive_zero": {"epoch5": True, "epoch6": False},
                    "sfnn_l2_revive_zero": {"epoch9": True},
                    "sfnn_l1_revive_zero_threshold": {"epoch1": .99, "epoch9": .95}}
        self.assertFalse(grid.resolve_epoch_settings(settings, 1, historical=True)["sfnn_l1_revive_zero"])
        self.assertTrue(grid.resolve_epoch_settings(settings, 5, historical=True)["sfnn_l1_revive_zero"])
        resolved = grid.resolve_epoch_settings(settings, 9, historical=True)
        self.assertFalse(resolved["sfnn_l1_revive_zero"])
        self.assertTrue(resolved["sfnn_l2_revive_zero"])
        self.assertEqual(resolved["sfnn_l1_revive_zero_threshold"], .95)
        with self.assertRaises(ValueError):
            grid.resolve_epoch_settings(settings, 1)
        with self.assertRaises(ValueError):
            grid.resolve_epoch_settings({"unknown": {"epoch1": 1}}, 1, historical=True)

    def test_summary_preserves_removed_options_in_epoch_history(self):
        plan = self.plan()
        self.complete_plan(plan)
        trial = plan["trials"][0]
        directory = grid.trial_dir(self.output, trial)
        trial["settings"]["sfnn_l1_revive_zero"] = {"epoch2": True}
        trial["settings"]["sfnn_l1_revive_zero_threshold"] = {"epoch1": .99}
        grid.remember_completed_epoch_settings(directory, trial)
        del trial["settings"]["sfnn_l1_revive_zero"]
        del trial["settings"]["sfnn_l1_revive_zero_threshold"]
        fields, rows = grid.summarize(self.output, plan)
        old = [r for r in rows if r["trial"] == trial["id"]]
        self.assertEqual([r["sfnn_l1_revive_zero"] for r in old], [False, True])
        self.assertTrue(all(r["sfnn_l1_revive_zero_threshold"] == .99 for r in old))
        self.assertTrue(all(r["status"] == "done" for r in old))

    def test_revival_threshold_epoch_settings(self):
        keys = ["sfnn_ft_revive_contribution_threshold", "sfnn_l1_revive_contribution_threshold", "sfnn_l2_revive_contribution_threshold"]
        settings = {k: {"epoch1": 0.99, "epoch9": 1.0} for k in keys}
        self.assertEqual(grid.resolve_epoch_settings(settings, 8), dict.fromkeys(keys, 0.99))
        self.assertEqual(grid.resolve_epoch_settings(settings, 9), dict.fromkeys(keys, 1.0))
        for key in keys:
            plan = self.plan(["--grid", key, "0.99", "1.0"])
            fields, rows = grid.summarize(self.output, plan)
            self.assertIn(key, fields)
            self.assertEqual({r[key] for r in rows}, {0.99, 1.0})
            for bad in [0, -0.1, 1.01, True, float("nan")]:
                with self.assertRaises(ValueError):
                    grid.check_settings({**self.common, key: bad})

    def test_locked_summary_never_stops_training_and_can_be_regenerated(self):
        original_replace = Path.replace
        def locked(path, target):
            if Path(target).name == "grid_summary.csv":
                raise PermissionError(13, "locked")
            return original_replace(path, target)
        def child(command, directory, cwd, trial_id):
            settings = grid.read_json(Path(command[2]))
            self.summary(directory, [self.metrics(epoch=e) for e in range(1, settings["max_epochs"]+1)])
            return 0, 0.1
        with patch.object(Path, "replace", locked), patch.object(grid, "preflight_exe"), \
                patch.object(grid, "run_child", side_effect=child) as run, redirect_stdout(io.StringIO()) as out:
            self.assertEqual(grid.main(self.argv), 0)
        self.assertEqual(run.call_count, len(self.plan()["trials"]))
        self.assertIn("summary update deferred", out.getvalue())
        self.assertNotIn("[SUMMARY] updated:", out.getvalue())
        self.assertNotIn("[SUMMARY] initialized:", out.getvalue())
        plan = grid.read_json(self.output / grid.MANIFEST)
        for trial in plan["trials"]:
            self.assertEqual(grid.read_json(grid.trial_dir(self.output, trial) / "grid-state.json")["status"], "done")
        with redirect_stdout(io.StringIO()):
            self.assertEqual(grid.main(["--output-folder", str(self.output), "--summary-only"]), 0)
        self.assertTrue(self.csv_rows(self.output / "grid_summary.csv"))

    def test_summary_failure_does_not_mask_keyboard_interrupt(self):
        with patch.object(grid, "preflight_exe"), \
                patch.object(grid, "write_summary", side_effect=PermissionError("locked")), \
                patch.object(grid, "run_child", side_effect=KeyboardInterrupt), redirect_stdout(io.StringIO()):
            with self.assertRaises(KeyboardInterrupt):
                grid.main(self.argv)

    def test_summary_temp_open_failure_is_nonfatal_but_state_write_is_fatal(self):
        with patch.object(grid, "write_summary", side_effect=OSError("temp write failed")), redirect_stdout(io.StringIO()):
            self.assertIsNone(grid.try_write_training_summary(self.output, self.plan(), self.output/"grid_summary.csv"))
        with patch.object(grid, "preflight_exe"), \
                patch.object(grid, "atomic_json", side_effect=PermissionError("state locked")), redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(PermissionError, "state locked"):
                grid.main(self.argv)

    def test_legacy_factorizer_manifest_resume_and_csv_names(self):
        requested = self.plan(["--grid", "sfnn-ft-factorizer", "false", "true",
                               "--grid", "sfnn-l1-factorizer", "none", "shared"])
        legacy = json.loads(json.dumps(requested).replace('"sfnn_ft_factorizer":', '"ft_factorizer":')
                            .replace('"sfnn_l1_factorizer":', '"sfnn_factorizer":'))
        legacy["changed_setting_columns"] = ["ft_factorizer", "sfnn_factorizer"]
        for t in legacy["trials"]:
            t["initial_settings"] = dict(t["settings"])
            t["epoch_settings"] = {"1": {"settings": dict(t["settings"]), "rows_digest": "old"}}
        merged, selected = grid.plan_resume(self.output, legacy, requested)
        self.assertEqual(len(selected), len(requested["trials"]))
        self.assertEqual([t["name"] for t in merged["trials"]], [t["name"] for t in legacy["trials"]])
        fields, rows = grid.summarize(self.output, legacy)
        for key in ("sfnn_ft_factorizer", "sfnn_l1_factorizer"):
            self.assertIn(key, fields)
        for key in ("ft_factorizer", "sfnn_factorizer"):
            self.assertNotIn(key, fields)
        self.assertIs(rows[0]["sfnn_ft_factorizer"], False)
        self.assertEqual(rows[0]["sfnn_l1_factorizer"], "none")

    def test_duplicate_factorizer_aliases_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate normalized"):
            grid.canonical_factorizer_names({"ft_factorizer": True, "sfnn_ft_factorizer": False})

    def test_revival_epoch_settings(self):
        for key in ("sfnn_ft_revive", "sfnn_l1_revive", "sfnn_l2_revive"):
            settings = {key: {"epoch3": True, "epoch4": False}}
            for epoch in (1, 2, 3, 4, 5):
                self.assertEqual(grid.resolve_epoch_settings(settings, epoch)[key], epoch == 3)

    def test_ft_fp16_epoch_settings(self):
        for key in ("sfnn_ft_fp16", "sfnn_ft_fp16_grad", "sfnn_ft_fp16_act", "sfnn_ft_fp16_moments"):
            settings = {key: {"epoch1": False, "epoch10": True}}
            self.assertFalse(grid.resolve_epoch_settings(settings, 9)[key])
            self.assertTrue(grid.resolve_epoch_settings(settings, 10)[key])
        with self.assertRaises(ValueError):
            grid.resolve_epoch_settings({"sfnn_ft_fp16": {"epoch1": 1}}, 1)
            self.assertTrue(grid.resolve_epoch_settings({key: True}, 20)[key])
            self.assertTrue(grid.resolve_epoch_settings({key: {"epoch3": True}}, 20)[key])
            with self.assertRaisesRegex(ValueError, "true/false"):
                grid.resolve_epoch_settings({key: {"epoch3": 1}}, 1)

    def test_ft_saturation_revive_epoch_settings(self):
        settings = {"sfnn_ft_revive_saturation_threshold": {"epoch1": 0.99, "epoch3": 0.95},
                    "sfnn_ft_revive_batches": {"epoch1": 16, "epoch3": 256}}
        self.assertEqual(grid.resolve_epoch_settings(settings, 2)["sfnn_ft_revive_batches"], 16)
        self.assertEqual(grid.resolve_epoch_settings(settings, 3)["sfnn_ft_revive_batches"], 256)
        self.assertEqual(grid.resolve_epoch_settings(settings, 3)["sfnn_ft_revive_saturation_threshold"], 0.95)
        with self.assertRaises(ValueError):
            grid.resolve_epoch_settings({"sfnn_ft_revive_batches": {"epoch1": 0}}, 1)

    def test_all_optim_grid_setting(self):
        plan = self.plan(["--grid", "all-optim", "false", "true"])
        self.assertEqual({trial["settings"]["all_optim"] for trial in plan["trials"]}, {False, True})
        self.assertIn("all_optim", grid.COMMON_COLUMNS)

    def test_all_optim_epoch_schedule(self):
        keys = ("sfnn_ft_fp16", "sfnn_ft_fp16_grad", "sfnn_ft_fp16_act", "sfnn_ft_fp16_moments")
        settings = {"all_optim": {"epoch1": True, "epoch5": False, "epoch8": True}}
        for epoch, enabled in ((1, True), (4, True), (5, False), (7, False), (8, True)):
            resolved = grid.resolve_epoch_settings(settings, epoch)
            self.assertEqual(resolved["all_optim"], enabled)
            self.assertTrue(all(resolved.get(key, False) == enabled for key in keys))
        settings[keys[0]] = {"epoch1": False, "epoch6": True}
        self.assertTrue(grid.resolve_epoch_settings(settings, 6)[keys[0]])
        self.assertFalse(grid.resolve_epoch_settings(settings, 6).get(keys[1], False))
        for bad in ({"epoch1": 1}, {"epoch5": False}):
            with self.assertRaises(ValueError):
                grid.resolve_epoch_settings({"all_optim": bad}, 1)

    def test_all_optim_reports_effective_fp16_settings(self):
        keys = ("sfnn_ft_fp16", "sfnn_ft_fp16_grad", "sfnn_ft_fp16_act", "sfnn_ft_fp16_moments")
        settings = {"all_optim": True, **{key: {"epoch1": False, "epoch3": True} for key in keys}}
        for epoch in (1, 3):
            self.assertTrue(all(grid.resolve_epoch_settings(settings, epoch)[key] for key in keys))
        settings["all_optim"] = False
        self.assertFalse(any(grid.resolve_epoch_settings(settings, 1)[key] for key in keys))
        self.assertTrue(all(grid.resolve_epoch_settings(settings, 3)[key] for key in keys))
        plan = self.plan(["--grid", "all-optim", "true"])
        # Explicit false and omitted options must both appear as effective true.
        for trial in plan["trials"]:
            trial["settings"][keys[0]] = False
        fields, rows = grid.summarize(self.output, plan)
        self.assertTrue(all(key in fields for key in keys))
        self.assertTrue(all(row[key] is True for row in rows for key in keys))

    def test_ft_factorizer_epoch_switch(self):
        schedule={"epoch1": True, "epoch3": False}
        for alias in ("ft_factorizer", "sfnn_ft_factorizer"):
            grid.atomic_json(self.settings_path, {**self.common, alias:schedule})
            plan=self.plan()
            settings=plan["trials"][0]["settings"]
            self.assertTrue(grid.resolve_epoch_settings(settings,2)["sfnn_ft_factorizer"])
            self.assertFalse(grid.resolve_epoch_settings(settings,3)["sfnn_ft_factorizer"])
            self.assertFalse(grid.resolve_epoch_settings(settings,20)["sfnn_ft_factorizer"])
        with self.assertRaisesRegex(ValueError,"true -> false"):
            grid.resolve_epoch_settings({"sfnn_ft_factorizer":{"epoch1":False,"epoch2":True}},1)

    def test_l1_revival_grid_flags(self):
        for key in ("sfnn_ft_revive", "sfnn_l1_revive"):
            plan = self.plan(["--grid", key.replace("_", "-"), "false", "true"])
            self.assertEqual({t["settings"][key] for t in plan["trials"]}, {False, True})
            self.assertIn(key, grid.COMMON_COLUMNS)

    def test_selected_layer_qat_grid_and_schedule(self):
        for key in ("sfnn_qat_ft", "sfnn_qat_l2", "sfnn_qat_l3"):
            plan = self.plan(["--grid", key.replace("_", "-"), "false", "true"])
            self.assertEqual({t["settings"][key] for t in plan["trials"]}, {False, True})
            self.assertIn(key, grid.COMMON_COLUMNS)
            settings = {key: {"epoch1": False, "epoch2": True, "epoch4": False}}
            for epoch in (1, 2, 3, 4):
                self.assertEqual(grid.resolve_epoch_settings(settings, epoch)[key], 2 <= epoch < 4)

    def test_no_axes_runs_one_json_trial_and_resumes(self):
        multiple = self.plan()
        self.argv = self.argv[:-3]
        plan = self.plan()
        self.assertEqual(plan["axes"], {})
        trial, = plan["trials"]
        self.assertEqual(trial["parameters"], {})
        self.assertTrue(trial["name"].startswith("trial0001-default-"))
        self.assertEqual(trial["settings"]["lr"], self.common["lr"])
        with self.assertRaisesRegex(ValueError, "matches 2 existing trials"):
            grid.plan_resume(self.output, multiple, plan)
        self.complete_plan(plan)
        merged, selected = grid.plan_resume(self.output, plan, self.plan(["--resume"]))
        self.assertEqual(selected, {1})
        self.assertEqual(merged["trials"][0]["name"], trial["name"])
        _, rows = grid.summarize(self.output, merged)
        self.assertEqual(len(rows), self.common["max_epochs"])

    def test_resume_removed_lr_axis_preserves_epoch_history(self):
        self.argv = self.argv[:-3]
        self.argv += ["--grid", "loss_bce_with_logits", "true"]
        old = self.plan(["--grid", "lr", "0.0004"])
        self.complete_plan(old)
        grid.atomic_json(self.settings_path, {**self.common, "lr": {"epoch1": 0.0004, "epoch3": 0.0007}, "max_epochs": 3})
        requested = self.plan()
        merged, selected = grid.plan_resume(self.output, old, requested)
        self.assertEqual(selected, {1})
        self.assertEqual(merged["trials"][0]["name"], old["trials"][0]["name"])
        _, rows = grid.summarize(self.output, merged)
        self.assertEqual([r["lr"] for r in rows], [0.0004, 0.0004, 0.0007])
        again, _ = grid.plan_resume(self.output, merged, requested)
        self.assertEqual(len(again["trials"]), 1)

    def test_resume_removed_lr_axis_rejects_ambiguous_trials(self):
        old = self.plan(["--grid", "loss_bce_with_logits", "true"])
        self.argv = self.argv[:-3]
        self.argv += ["--grid", "loss_bce_with_logits", "true"]
        with self.assertRaisesRegex(ValueError, "matches 2 existing trials"):
            grid.plan_resume(self.output, old, self.plan())

    def test_l1_alpha_alias_preserves_grid_identity(self):
        old = self.plan(["--grid", "sfnn-factorizer-alpha", "shared=0.5", "shared=1"])
        new = self.plan(["--grid", "sfnn-l1-factorizer-alpha", "shared=0.5", "shared=1"])
        self.assertEqual(old, new)

    def test_independent_l1_initialization_grid(self):
        keys = ["sfnn_init_ft_glorot", "sfnn_init_ft_shared_zero", "sfnn_init_l1_glorot", "sfnn_init_l1_shared_zero", "sfnn_init_l2_glorot", "sfnn_init_l3_glorot"]
        args = []
        for key in keys:
            args.extend(["--grid", key, "false", "true"])
            self.assertIn(key, grid.COMMON_COLUMNS)
        plan = self.plan(args)
        combinations = {tuple(t["settings"][k] for k in keys) for t in plan["trials"]}
        self.assertEqual(len(combinations), 64)
        for key in keys:
            self.assertEqual(grid.key_name(key), key)
            self.assertEqual(grid.key_name(key.replace("_", "-")), key)
        with self.assertRaisesRegex(ValueError, "removed.*sfnn_init_l2_glorot"):
            self.plan(["--grid", "sfnn_init_l2_l3_glorot", "true"])

    def test_l1_factorizer_bidirectional_epoch_schedule(self):
        settings = {"sfnn_l1_factorizer": {"epoch1": "axis", "epoch5": "shared", "epoch8": "axis"}}
        for epoch, expected in [(0,"axis"),(1,"axis"),(4,"axis"),(5,"shared"),(7,"shared"),(8,"axis")]:
            self.assertEqual(grid.resolve_epoch_settings(settings,epoch)["sfnn_l1_factorizer"],expected)
        settings={"sfnn_l1_factorizer":{"epoch1":"pair","epoch5":"axis","epoch8":"shared","epoch9":"pair"}}
        for epoch,expected in [(1,"pair"),(5,"axis"),(8,"shared"),(9,"pair")]:
            self.assertEqual(grid.resolve_epoch_settings(settings,epoch)["sfnn_l1_factorizer"],expected)
        for bad in [True, "none", 1]:
            with self.assertRaisesRegex(ValueError,"axis/shared"):
                grid.resolve_epoch_settings({"sfnn_l1_factorizer":{"epoch1":bad}},1)

    def test_bn_affine_lr_multiplier_grid_and_epoch(self):
        key="sfnn_bn_affine_lr_multiplier"
        plan=self.plan(["--grid","sfnn-bn-affine-lr-multiplier","1","0.1","0"])
        self.assertEqual({t["settings"][key] for t in plan["trials"]},{1,0.1,0})
        self.assertIn(key,grid.COMMON_COLUMNS)
        settings={key:{"epoch1":1.0,"epoch3":0.1}}
        self.assertEqual(grid.resolve_epoch_settings(settings,2)[key],1.0)
        self.assertEqual(grid.resolve_epoch_settings(settings,3)[key],0.1)
    def test_l2_revive_grid(self):
        plan=self.plan(["--grid","sfnn-l2-revive","false","true"])
        self.assertEqual({t["settings"]["sfnn_l2_revive"] for t in plan["trials"]},{False,True})
        self.assertIn("sfnn_l2_revive",grid.COMMON_COLUMNS)
    def test_l2_revive_zero_grid(self):
        for key in ("sfnn_l1_revive_zero", "sfnn_l2_revive_zero", "sfnn_l1_revive_threshold",
                    "sfnn_l1_revive_zero_threshold", "sfnn_l2_revive_threshold", "sfnn_l2_revive_zero_threshold"):
            with self.assertRaisesRegex(ValueError, "was removed"):
                self.plan(["--grid",key,"false"])
            for value in (False, None, {"epoch9": True}):
                with self.assertRaisesRegex(ValueError, "was removed"):
                    grid.check_settings({**self.common,key:value})
    def test_bn_l2_effective_clip_grid(self):
        plan=self.plan(["--grid","sfnn-bn-l2-effective-weight-clip","false","true"])
        self.assertEqual({t["settings"]["sfnn_bn_l2_effective_weight_clip"] for t in plan["trials"]},{False,True})
        self.assertIn("sfnn_bn_l2_effective_weight_clip",grid.COMMON_COLUMNS)

    def test_bn_momentum_grid(self):
        plan=self.plan(["--grid","sfnn-bn-momentum","0.1","0.01","0.001"])
        self.assertEqual({t["settings"]["sfnn_bn_momentum"] for t in plan["trials"]},{0.1,0.01,0.001})
        self.assertIn("sfnn_bn_momentum",grid.COMMON_COLUMNS)

    def test_bn_qat_epoch_schedule(self):
        settings = {"sfnn_bn_qat": {"epoch1": False, "epoch6": True, "epoch8": False}}
        for epoch in (0, 1, 5, 6, 7, 8, 10):
            self.assertEqual(grid.resolve_epoch_settings(settings, epoch)["sfnn_bn_qat"], 6 <= epoch < 8)
        with self.assertRaisesRegex(ValueError, "true/false"):
            grid.resolve_epoch_settings({"sfnn_bn_qat": {"epoch1": False, "epoch6": 1}}, 1)
        self.common["sfnn_bn_qat"] = settings["sfnn_bn_qat"]
        grid.atomic_json(self.settings_path, self.common)
        plan = self.plan(["--lrs", "0.0001"])
        self.assertEqual(plan["trials"][0]["settings"]["sfnn_bn_qat"], settings["sfnn_bn_qat"])

    def test_bn_freeze_stats_epoch_schedule(self):
        schedule = {"epoch1": False, "epoch2": True, "epoch4": False}
        settings = {"sfnn_bn_qat": True, "sfnn_bn_qat_freeze_stats": schedule}
        for epoch in (0, 1, 2, 3, 4, 10):
            resolved = grid.resolve_epoch_settings(settings, epoch)
            self.assertEqual(resolved["sfnn_bn_qat_freeze_stats"], 2 <= epoch < 4)
            self.assertTrue(resolved["sfnn_bn_qat"])
        with self.assertRaisesRegex(ValueError, "true/false"):
            grid.resolve_epoch_settings({"sfnn_bn_qat_freeze_stats": {"epoch1": False, "epoch2": 1}}, 1)
        self.common.update(settings)
        grid.atomic_json(self.settings_path, self.common)
        plan = self.plan(["--lrs", "0.0001"])
        self.assertEqual(plan["trials"][0]["settings"]["sfnn_bn_qat_freeze_stats"], schedule)

    def test_nnue_bn_grid_conditions(self):
        self.common["arch"] = "NNUE_ka2_256x2_32_32"
        grid.atomic_json(self.settings_path, self.common)
        plan = self.plan(["--lrs", "0.0001", "--grid", "nnue-bn-ft", "false", "true",
                          "--grid", "nnue-bn-l1", "true", "--grid", "nnue-bn-l2", "true"])
        self.assertEqual(len(plan["trials"]), 2)
        self.assertEqual({t["settings"]["nnue_bn_ft"] for t in plan["trials"]}, {False, True})
        for trial in plan["trials"]:
            self.assertTrue(trial["settings"]["nnue_bn_l1"])
            self.assertTrue(trial["settings"]["nnue_bn_l2"])
        for name in ("ft", "l1", "l2", "gamma", "beta", "momentum", "epsilon"):
            self.assertIn("nnue_bn_" + name, grid.COMMON_COLUMNS)

    def test_ft_saturation_guard_grid_and_epoch(self):
        plan = self.plan(["--grid", "sfnn-ft-saturation-penalty", "0", "0.0001", "0.001"])
        self.assertEqual({t["settings"]["sfnn_ft_saturation_penalty"] for t in plan["trials"]}, {0, 0.0001, 0.001})
        for key in ("sfnn_ft_saturation_penalty", "sfnn_ft_saturation_rate", "sfnn_ft_saturation_patience"):
            self.assertIn(key, grid.EPOCH_SETTING_KEYS)
            self.assertEqual(grid.resolve_epoch_settings({key: {"epoch1": 1, "epoch2": 2}}, 2)[key], 2)

    def test_missing_grid_value_names_the_offending_axis(self):
        args = grid.parse_args(["--settings-file", "unused.json", "--output-folder", "unused",
                               "--grid", "sfnn-l1-effective-weight-clip", "--grid", "warmup_sb", "0"])
        with self.assertRaises(ValueError) as raised:
            grid.collect_axes(args)
        message = str(raised.exception)
        self.assertIn("--grid sfnn-l1-effective-weight-clip: missing value(s)", message)
        self.assertIn("--grid sfnn-l1-effective-weight-clip true", message)
        self.assertIn("--grid sfnn-l1-effective-weight-clip false true", message)
        self.assertNotIn("warmup_sb", message)

    def test_effective_weight_clip_grid(self):
        plan = self.plan(["--grid", "sfnn-l1-effective-weight-clip", "false", "true"])
        self.assertEqual({t["settings"]["sfnn_l1_effective_weight_clip"] for t in plan["trials"]}, {False, True})

    def test_verbose_is_forwarded_without_changing_trial_identity(self):
        normal = self.plan([])
        verbose = self.plan(["--verbose"])
        self.assertEqual(normal, verbose)
        for resume in (False, True):
            command = grid.command_for(normal, self.output, resume, True)
            self.assertEqual(command.count("--verbose"), 1)
            self.assertEqual("--resume" in command, resume)
            self.assertNotIn("--verbose", grid.command_for(normal, self.output, resume))

    def test_l1_center_grid_and_epoch_booleans(self):
        plan = self.plan(["--grid", "sfnn-l1-center", "false", "true"])
        self.assertEqual({t["settings"]["sfnn_l1_center"] for t in plan["trials"]}, {False, True})
        for key in ("sfnn_l1_center", "sfnn_l2_l3_center", "sfnn_l1_effective_weight_clip"):
            values = {key: {"epoch1": False, "epoch2": True}}
            self.assertFalse(grid.resolve_epoch_settings(values, 1)[key])
            self.assertTrue(grid.resolve_epoch_settings(values, 2)[key])
            with self.assertRaises(ValueError):
                grid.resolve_epoch_settings({key: {"epoch1": 1}}, 1)

    def test_trial_warning_color_is_console_only(self):
        line = "  WARN: clipping disabled\n"
        with patch.dict(os.environ, {"BULLETOU_COLOR": "always"}, clear=True):
            self.assertEqual(grid.trial_console_line(1, line),
                             "\x1b[1;33m[TRIAL 1]   WARN: clipping disabled\x1b[0m\n")
            self.assertEqual(grid.trial_console_line(1, "train\n"), "[TRIAL 1] train\n")
            with patch.dict(os.environ, {"NO_COLOR": "1"}):
                self.assertEqual(grid.trial_console_line(1, line), "[TRIAL 1] " + line)
        with patch.dict(os.environ, {}, clear=True), patch.object(sys.stdout, "isatty", return_value=False):
            self.assertEqual(grid.trial_console_line(1, line), "[TRIAL 1] " + line)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"BULLETOU_COLOR": "always"}, clear=True):
            output = io.StringIO()
            with redirect_stdout(output):
                code, _ = grid.run_child([sys.executable, "-c", "print('  WARN: clipping disabled')"], Path(tmp), tmp, 1)
            self.assertEqual(code, 0)
            self.assertIn("\x1b[1;33m", output.getvalue())
            self.assertNotIn("\x1b", (Path(tmp) / "stdout.log").read_text(encoding="utf-8"))

    def test_warmup_sb_grid(self):
        grid.check_settings({**self.common, "superbatches": 1, "max_epochs": 1, "warmup_sb": 1024})
        grid.check_settings({**self.common, "superbatches": 1, "max_epochs": 2, "warmup_sb": 1024})
        plan = self.plan(["--grid", "warmup_sb", "0", "1"])
        self.assertEqual({t["settings"]["warmup_sb"] for t in plan["trials"]}, {0, 1})
        self.complete_plan(plan)
        fields, rows = grid.summarize(self.output, plan)
        self.assertIn("warmup_sb", fields)
        self.assertEqual({r["warmup_sb"] for r in rows}, {0, 1})
        for invalid in [-1, 0.5, True]:
            with self.assertRaisesRegex(ValueError, "warmup_sb"):
                grid.check_settings({**self.common, "warmup_sb": invalid})

    def test_epoch_settings_numeric_boolean_inheritance_and_validation(self):
        settings = {**self.common,
                    "lr": {"epoch1": 0.0004, "epoch11": 0.0002},
                    "sfnn_qat_l1": {"epoch1": True, "epoch11": False},
                    "batches_per_update": {"epoch1": 1, "epoch11": 4}}
        grid.check_settings(settings)
        for epoch in (1, 2, 10, 11, 15):
            resolved = grid.resolve_epoch_settings(settings, epoch)
            self.assertEqual(resolved["lr"], 0.0004 if epoch < 11 else 0.0002)
            self.assertEqual(resolved["sfnn_qat_l1"], epoch < 11)
        for key, value in [("arch", {"epoch1": "foo"}), ("lr", {"epoch2": .001}),
                           ("lr", {"epoch1": .001, "epoch02": .001}),
                           ("sfnn_qat_l1", {"epoch1": 1}),
                           ("lr", {"epoch1": .001, "epoch2": -1})]:
            with self.assertRaises(ValueError):
                grid.check_settings({**self.common, key: value})

    def test_warmup_epoch_zero_summary(self):
        plan = self.plan(["--grid", "warmup_sb", "64"])
        for trial in plan["trials"]:
            directory = grid.trial_dir(self.output, trial)
            self.summary(directory, [self.metrics(epoch=0, sb=63)])
        _, rows = grid.summarize(self.output, plan)
        self.assertTrue(all(not r.get("test_value_accuracy") for r in rows if r["epoch"] == 0))
        for trial in plan["trials"]:
            self.summary(grid.trial_dir(self.output, trial), [self.metrics(epoch=0, sb=64), self.metrics(epoch=1)])
        _, rows = grid.summarize(self.output, plan)
        warmup = [r for r in rows if r["epoch"] == 0]
        self.assertEqual(len(warmup), len(plan["trials"]))
        self.assertTrue(all(r["status"] == "done" for r in warmup))
        self.assertEqual(grid.resolve_epoch_settings({"lr": {"epoch1": .001, "epoch2": .0001}}, 0)["lr"], .001)

    def test_epoch_settings_grid_override_and_summary(self):
        settings = {**self.common, "lr": {"epoch1": .0004, "epoch2": .0002},
                    "sfnn_qat_l1": {"epoch1": True, "epoch2": False}}
        grid.atomic_json(self.settings_path, settings)
        plan = self.plan()
        self.assertEqual(plan["trials"][0]["settings"]["lr"], .0001)  # explicit axis wins
        args = grid.parse_args(["--settings-file", str(self.settings_path), "--output-folder", str(self.output),
                               "--grid", "wrm_target_offset", "0"])
        plan = grid.make_plan(args)
        self.complete_plan(plan)
        _, rows = grid.summarize(self.output, plan)
        self.assertEqual([r["lr"] for r in rows], [.0004, .0002])
        self.assertEqual([r["sfnn_qat_l1"] for r in rows], [True, False])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output = self.root / "grid"
        self.settings_path = self.root / "common.json"
        self.common = {
            "backend": "cuda-cpp", "arch": "SFNN_halfka2_1024_7_64_k3k3",
            "teacher": "D:/teachers", "test_teacher": "C:/test.hcpe",
            "max_epochs": 2, "superbatches": 4, "lr": 0.001, "lr_min": 0.00001,
            "wrm_in_offset": 0, "wrm_target_offset": 0,
            "resume": True, "output_folder": "D:/must-not-use", "tag": "original",
        }
        grid.atomic_json(self.settings_path, self.common)
        self.argv = ["--settings-file", str(self.settings_path), "--output-folder", str(self.output),
                     "--lrs", "0.0001", "0.0002"]

    def plan(self, extra=()):
        return grid.make_plan(grid.parse_args([*self.argv, *extra]))

    def test_summary_keeps_target_scaling_without_elapsed_seconds(self):
        plan = self.plan(["--wrm-target-scalings", "600", "1200", "1800"])
        self.complete_plan(plan)
        fields, rows = grid.summarize(self.output, plan)
        self.assertEqual(fields.count("wrm_target_scaling"), 1)
        self.assertEqual({row["wrm_target_scaling"] for row in rows}, {600, 1200, 1800})
        self.assertNotIn("elapsed_seconds", fields)
        self.assertTrue(all("elapsed_seconds" not in row for row in rows))
        self.assertEqual(fields[-1], "checkpoint")

    def wait_until(self, predicate):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            try:
                if predicate():
                    return
            except PermissionError:
                pass  # Windows may briefly deny reads during atomic replacement.
            time.sleep(0.01)
        self.fail("timed out waiting for live epoch summary")

    def csv_rows(self, path):
        with path.open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    def test_grid_updates_finished_epoch_before_child_exits(self):
        def child(command, directory, cwd, trial_id):
            self.summary(directory, [self.metrics(epoch=1), self.metrics(epoch=2, sb=1)])
            path = self.output / "grid_summary.csv"
            def published():
                rows = [r for r in self.csv_rows(path) if r["trial"] == str(trial_id)]
                return rows[0]["test_value_accuracy"] == "0.63"
            self.wait_until(published)
            rows = [r for r in self.csv_rows(path) if r["trial"] == str(trial_id)]
            self.assertEqual(rows[0]["status"], "done")
            self.assertEqual(rows[0]["trial_status"], "running")
            for row in rows[1:]:
                for metric in grid.METRICS:
                    self.assertEqual(row[metric], "")
            self.summary(directory, [self.metrics(epoch=e) for e in range(1, 11)])
            return 0, 1.0
        original_updates = grid.live_summary_updates
        with patch.object(grid, "live_summary_updates",
                          side_effect=lambda *a, **kw: original_updates(*a, **kw, interval=0.01)):
            code, _ = self.run_grid(["--epochs", *map(str, range(1, 11))], child)
        self.assertEqual(code, 0)

    def test_live_summary_retries_partial_rows_and_locked_output(self):
        plan = self.plan()
        trial = plan["trials"][0]
        directory = grid.trial_dir(self.output, trial)
        self.summary(directory, [self.metrics(epoch=1)])
        log = directory / grid.SUMMARY_CSV_NAME
        complete = log.read_bytes()
        self.summary(directory, [])
        path = self.output / "grid_summary.csv"
        grid.write_summary(self.output, plan, path)
        original = path.read_bytes()
        with redirect_stdout(io.StringIO()):
            with grid.live_summary_updates(self.output, plan, path, trial, interval=0.01):
                # Valid CSV prefix, but not yet a completely appended record.
                log.write_bytes(complete.rstrip(b"\r\n"))
                with self.assertRaises(ValueError):
                    grid.log_rows(directory, live=True)
                time.sleep(0.05)
                self.assertEqual(path.read_bytes(), original)
                with patch.object(grid, "write_summary", side_effect=PermissionError("locked")) as blocked:
                    log.write_bytes(complete)
                    self.wait_until(lambda: blocked.call_count > 0)
                    self.assertEqual(path.read_bytes(), original)
                self.wait_until(lambda: self.csv_rows(path)[0]["status"] == "done")
                self.summary(directory, [self.metrics(epoch=1), self.metrics(epoch=2)])
                self.wait_until(lambda: self.csv_rows(path)[1]["status"] == "done")
        # No monitor remains to race the final writer after leaving the context.
        self.assertEqual(self.csv_rows(path)[0]["test_value_accuracy"], "0.63")

    def test_live_summary_clears_historical_epoch_after_rollback(self):
        plan = self.plan()
        trial = plan["trials"][0]
        directory = grid.trial_dir(self.output, trial)
        self.summary(directory, [self.metrics(epoch=1)])
        grid.remember_completed_epoch_settings(directory, trial)
        trial["settings"]["superbatches"] = 8
        path = self.output / "grid_summary.csv"
        grid.write_summary(self.output, plan, path)
        self.assertEqual(self.csv_rows(path)[0]["test_value_accuracy"], "0.63")
        with redirect_stdout(io.StringIO()):
            with grid.live_summary_updates(self.output, plan, path, trial, interval=.01):
                self.summary(directory, [self.metrics(epoch=1, sb=2)])
                self.wait_until(lambda: self.csv_rows(path)[0]["test_value_accuracy"] == "")
                self.summary(directory, [self.metrics(epoch=1, sb=8)])
                self.wait_until(lambda: self.csv_rows(path)[0]["status"] == "done")

    def test_gptq_metrics_follow_exact_checkpoint_and_update_live(self):
        plan = self.plan()
        trial = plan["trials"][0]
        directory = grid.trial_dir(self.output, trial)
        cp = self.checkpoint(directory)
        self.summary(directory, [self.metrics(epoch=1, sb=4, checkpoint="0001")])
        path = self.output / "grid_summary.csv"
        grid.write_summary(self.output, plan, path)
        self.assertEqual(self.csv_rows(path)[0]["gptq_qacc"], "")
        data = {"version": 1, "epoch": 1, "superbatch": 4, "gptq_qacc": .645,
                "gptq_qloss": .667, "mode": "cpu-exact", "positions": 1000}
        with redirect_stdout(io.StringIO()):
            with grid.live_summary_updates(self.output, plan, path, trial, interval=.01):
                (cp / "nn-gptq.bin").write_bytes(b"network")
                grid.atomic_json(cp / "gptq-validation.json", data)
                self.wait_until(lambda: self.csv_rows(path)[0]["gptq_qacc"] == "0.645")
                row = self.csv_rows(path)[0]
                self.assertEqual((row["gptq_qloss"], row["gptq_mode"], row["gptq_positions"]),
                                 ("0.667", "cpu-exact", "1000"))
                (cp / "nn-gptq.bin").unlink()
                self.wait_until(lambda: self.csv_rows(path)[0]["gptq_qacc"] == "")
                (cp / "nn-gptq.bin").write_bytes(b"network")
                self.wait_until(lambda: self.csv_rows(path)[0]["gptq_qacc"] == "0.645")
                grid.atomic_json(cp / "gptq-validation.json", {**data, "superbatch": 3})
                self.wait_until(lambda: self.csv_rows(path)[0]["gptq_qacc"] == "")
                grid.atomic_json(cp / "gptq-validation.json", {**data, "gptq_qacc": "nan"})
                self.assertEqual(grid.gptq_checkpoint_metrics(directory, {"epoch":1,"superbatch":4,"checkpoint":"0001"}), {})

    def test_gptq_metrics_do_not_leak_from_earlier_checkpoint(self):
        plan = self.plan()
        directory = grid.trial_dir(self.output, plan["trials"][0])
        old = self.checkpoint(directory, "0001")
        self.checkpoint(directory, "0002")
        (old / "nn-gptq.bin").write_bytes(b"network")
        grid.atomic_json(old / "gptq-validation.json", {"version":1,"epoch":1,"superbatch":3,
                         "gptq_qacc":.9,"gptq_qloss":.1,"mode":"cpu-exact","positions":100})
        self.summary(directory, [self.metrics(epoch=1,sb=4,checkpoint="0002")])
        row=grid.summarize(self.output,plan)[1][0]
        self.assertEqual(row.get("gptq_qacc", ""), "")

    def test_bce_grid_settings_and_columns(self):
        plan = self.plan(["--grid", "loss_bce_with_logits", "false", "true"])
        self.assertEqual(len(plan["trials"]), 4)
        fields, rows = grid.summarize(self.output, plan)
        self.assertIn("loss_bce_with_logits", fields)
        self.assertEqual({r["loss_bce_with_logits"] for r in rows}, {False, True})
        for bad in ({"wrm_in_offset": 270}, {"win_rate_model": True},
                    {"loss_sigmoid_mse": True}, {"loss_pow_exp": 3}):
            with self.assertRaises(ValueError):
                grid.check_settings({**self.common, "loss_bce_with_logits": True, **bad})

    def test_bce_error_weight_grid(self):
        grid.atomic_json(self.settings_path, {**self.common, "loss_bce_with_logits": True})
        plan = self.plan(["--grid", "bce_error_weight_k", "0", "1", "2"])
        self.assertEqual(len(plan["trials"]), 6)
        fields, rows = grid.summarize(self.output, plan)
        self.assertEqual(fields.count("bce_error_weight_k"), 1)
        self.assertEqual({r["bce_error_weight_k"] for r in rows}, {0, 1, 2})
        for k in [-1, float("nan"), float("inf"), True]:
            with self.assertRaises(ValueError):
                grid.check_settings({**self.common, "loss_bce_with_logits": True, "bce_error_weight_k": k})
        with self.assertRaisesRegex(ValueError, "requires loss_bce"):
            grid.check_settings({**self.common, "bce_error_weight_k": 1})

    def test_target_epsilon_grid_and_summary(self):
        plan = self.plan(["--wrm-target-epsilons", "0", "0.005", "0.01"])
        self.complete_plan(plan)
        fields, rows = grid.summarize(self.output, plan)
        self.assertEqual(fields.count("wrm_target_epsilon"), 1)
        self.assertEqual({row["wrm_target_epsilon"] for row in rows}, {0, 0.005, 0.01})
        for value in [-0.01, 0.5, float("nan"), float("inf"), True, "0.01"]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                grid.check_settings({**self.common, "wrm_target_epsilon": value})
        with self.assertRaises(ValueError):
            grid.check_settings({**self.common, "wrm_target_epsilon": 0.01, "loss_sigmoid_mse": True})

    def test_norm_loss_grid_keeps_common_settings_and_reports_strength(self):
        plan = self.plan(["--grid", "sfnn_norm_loss_strength", "0", "0.00001", "0.0001"])
        self.assertEqual(len(plan["trials"]), 6)
        fields, rows = grid.summarize(self.output, plan)
        self.assertEqual(fields.count("sfnn_norm_loss_strength"), 1)
        self.assertEqual({r["sfnn_norm_loss_strength"] for r in rows}, {0, 1e-5, 1e-4})
        for trial in plan["trials"]:
            self.assertEqual(trial["settings"]["wrm_target_offset"], self.common["wrm_target_offset"])

    def test_l2_l3_center_grid_boolean_and_summary(self):
        plan = self.plan(["--grid", "sfnn-l2-l3-center", "false", "true"])
        fields, rows = grid.summarize(self.output, plan)
        self.assertEqual(fields.count("sfnn_l2_l3_center"), 1)
        self.assertEqual({row["sfnn_l2_l3_center"] for row in rows}, {False, True})
        single = self.plan(["--grid", "sfnn-l2-l3-center", "true"])
        self.assertTrue(all(t["settings"]["sfnn_l2_l3_center"] is True for t in single["trials"]))

    def test_glorot_and_centering_cartesian_grid(self):
        plan=self.plan(["--grid","sfnn-init-l2-glorot","false","true",
                        "--grid","sfnn-l2-l3-center","false","true"])
        fields,rows=grid.summarize(self.output,plan)
        self.assertEqual(fields.count("sfnn_init_l2_glorot"),1)
        self.assertEqual({(r["sfnn_init_l2_glorot"],r["sfnn_l2_l3_center"]) for r in rows},
                         {(False,False),(False,True),(True,False),(True,True)})

    def test_batch_norm_axes_and_summary(self):
        plan=self.plan(["--grid","sfnn-bn-ft","false","true",
                        "--grid","sfnn-bn-l1","false","true",
                        "--grid","sfnn-bn-l2","false","true",
                        "--grid","sfnn-bn-gamma","0.25"])
        self.assertEqual(len(plan["trials"]),16)  # fixture also varies lr over two values
        fields,rows=grid.summarize(self.output,plan)
        for key in ("sfnn_bn_ft","sfnn_bn_l1","sfnn_bn_l2","sfnn_bn_gamma"):
            self.assertEqual(fields.count(key),1)
        self.assertEqual(len({(r["sfnn_bn_ft"],r["sfnn_bn_l1"],r["sfnn_bn_l2"]) for r in rows}),8)

    def complete_plan(self, plan):
        for trial in plan["trials"]:
            directory = grid.trial_dir(self.output, trial)
            self.summary(directory, [self.metrics(epoch=e) for e in range(1, trial["settings"]["max_epochs"] + 1)])
            grid.atomic_json(directory / "grid-state.json", {"status": "done"})

    def summary(self, directory, rows):
        directory.mkdir(parents=True, exist_ok=True)
        fields = ["epoch", "superbatch", *grid.METRICS, "positions", "lr_start", "lr_end", "checkpoint"]
        with (directory / grid.SUMMARY_CSV_NAME).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)

    def checkpoint(self, directory, number="0001"):
        cp = directory / number
        cp.mkdir(parents=True)
        (cp / "state.bin").write_bytes(b"test-state")
        (cp / "dataloader_pos.txt").write_text("12345,0", encoding="utf-8")
        (cp / "nn.bin").write_bytes(b"test-nn")
        epoch, sb = ((int(number[:4]), int(number[5:-2])) if "sb" in number else (int(number), 4))
        (cp / "learn.log").write_text(
            "eval,epoch,superbatch,curr_batch,test_value_accuracy,test_value_loss,quantized_value_accuracy,quantized_value_loss,lr_start,lr_end,lambda,positions,teacher\n"
            f"SFNN,{epoch},{sb},1,-,-,-,-,0,0,1,1,teacher\n", encoding="utf-8")
        return cp

    def sfnnv20_checkpoint(self, directory, number):
        cp = self.checkpoint(directory, number)
        (cp / "sfnn2-batches-per-superbatch.txt").write_text("1")
        (cp / "epoch_superbatches.txt").write_text("4")
        return cp

    def metrics(self, epoch=1, sb=4, checkpoint="-"):
        return dict(epoch=epoch, superbatch=sb, test_value_accuracy="0.63", test_value_loss="0.12",
                    quantized_value_accuracy="0.62", quantized_value_loss="0.13", checkpoint=checkpoint)

    def fake_run(self, command, directory, cwd, trial_id):
        settings = grid.read_json(Path(command[2]))
        self.assertEqual(settings["wrm_in_offset"], 0)
        self.assertEqual(settings["wrm_target_offset"], 0)
        self.assertEqual(settings["output"], str(directory))
        # The CSV exists before the first child starts, even with no data yet.
        self.assertTrue((self.output / "grid_summary.csv").is_file())
        self.summary(directory, [self.metrics(epoch=epoch) for epoch in range(1, settings["max_epochs"] + 1)])
        return 0, 1.25

    def run_grid(self, extra=(), child=None):
        with patch.object(grid, "preflight_exe"), patch.object(grid, "run_child", side_effect=child or self.fake_run) as run:
            with redirect_stdout(io.StringIO()):
                code = grid.main([*self.argv, *extra])
        return code, run

    def test_product_order_and_no_settings_writeback(self):
        before = self.settings_path.read_bytes()
        plan = self.plan(["--wrm-target-scalings", "600", "1200"])
        self.assertEqual([t["parameters"] for t in plan["trials"]], [
            {"lr": 0.0001, "wrm_target_scaling": 600}, {"lr": 0.0001, "wrm_target_scaling": 1200},
            {"lr": 0.0002, "wrm_target_scaling": 600}, {"lr": 0.0002, "wrm_target_scaling": 1200}])
        self.assertEqual(plan["report_epochs"], [1, 2])
        self.assertEqual(self.settings_path.read_bytes(), before)
        for trial in plan["trials"]:
            self.assertNotIn("resume", trial["settings"])
            self.assertNotIn("output_folder", trial["settings"])
            self.assertEqual(trial["settings"]["wrm_in_offset"], 0)
        self.assertFalse(self.output.exists())

    def test_epochs_train_once_to_max(self):
        plan = self.plan(["--epochs", "5", "1", "2", "1"])
        self.assertEqual(plan["report_epochs"], [1, 2, 5])
        self.assertEqual(plan["trials"][0]["settings"]["max_epochs"], 5)

    def test_common_schedule_cli_overrides_without_writeback(self):
        before = self.settings_path.read_bytes()
        plan = self.plan(["--max-epochs", "3", "--superbatches", "32"])
        self.assertEqual(plan["report_epochs"], [1, 2, 3])
        for trial in plan["trials"]:
            self.assertEqual(trial["settings"]["max_epochs"], 3)
            self.assertEqual(trial["settings"]["superbatches"], 32)
            self.assertNotIn("superbatches", trial["parameters"])
        self.assertEqual(self.settings_path.read_bytes(), before)
        selected = self.plan(["--max-epochs", "5", "--epochs", "1", "3"])
        self.assertEqual(selected["report_epochs"], [1, 3])
        self.assertEqual(selected["trials"][0]["settings"]["max_epochs"], 5)

    def test_explicit_sb_grid_overrides_common_sb_override(self):
        plan = self.plan(["--superbatches", "32", "--grid", "superbatches", "8", "16"])
        self.assertEqual({t["settings"]["superbatches"] for t in plan["trials"]}, {8, 16})

    def test_max_epochs_grid_has_independent_budgets_and_report_rows(self):
        before = self.settings_path.read_bytes()
        plan = self.plan(["--max-epochs", "10", "--grid", "max-epochs", "1", "3"])
        self.assertEqual(plan["report_epochs"], [1, 2, 3])
        self.assertEqual(len(plan["trials"]), 4)
        fields, rows = grid.summarize(self.output, plan)
        self.assertIn("max_epochs", fields)
        for trial in plan["trials"]:
            budget = trial["parameters"]["max_epochs"]
            self.assertEqual(trial["settings"]["max_epochs"], budget)
            self.assertEqual([r["epoch"] for r in rows if r["trial"] == trial["id"]],
                             list(range(1, budget + 1)))
        merged, selected = grid.plan_resume(self.output, plan, self.plan(
            ["--grid", "max_epochs", "1", "3"]))
        self.assertEqual(len(selected), 4)
        self.assertEqual([t["settings"]["output"] for t in merged["trials"]],
                         [t["settings"]["output"] for t in plan["trials"]])
        self.assertEqual(self.settings_path.read_bytes(), before)

    def test_max_epochs_grid_rejects_invalid_budgets(self):
        for value in ("0", "-1", "1.5", "true"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.plan(["--grid", "max_epochs", value])

    def test_resume_accepts_common_schedule_cli_overrides(self):
        old = self.plan()
        requested = self.plan(["--max-epochs", "3", "--superbatches", "32"])
        merged, _ = grid.plan_resume(self.output, old, requested)
        for previous, trial in zip(old["trials"], merged["trials"]):
            self.assertEqual(trial["settings"]["max_epochs"], 3)
            self.assertEqual(trial["settings"]["superbatches"], 32)
            self.assertEqual(trial["settings"]["output"], previous["settings"]["output"])

    def test_schedule_overrides_reject_invalid_values(self):
        for options in (["--max-epochs", "0"], ["--superbatches", "-1"],
                        ["--max-epochs", "2", "--epochs", "3"],
                        ["--summary-only", "--max-epochs", "2"],
                        ["--summary-only", "--superbatches", "8"]):
            with self.subTest(options=options), self.assertRaises(SystemExit):
                grid.parse_args([*self.argv, *options])

    def test_generic_grid_string_boolean_and_zero(self):
        plan = self.plan(["--grid", "sfnn-factorizer-alpha", "shared=0.5", "shared=1.0",
                          "--grid", "ft-factorizer", "false", "true",
                          "--grid", "validation_rate", "0"])
        self.assertEqual(len(plan["trials"]), 8)
        self.assertEqual(plan["trials"][0]["settings"]["sfnn_factorizer_alpha"], "shared=0.5")
        self.assertIs(plan["trials"][0]["settings"]["sfnn_ft_factorizer"], False)
        self.assertEqual(plan["trials"][0]["settings"]["validation_rate"], 0)

    def test_ft_factorizer_alias(self):
        for name in ("sfnn-ft-factorizer", "sfnn_ft_factorizer"):
            plan = self.plan(["--grid", name, "false", "true"])
            self.assertIs(plan["trials"][0]["settings"]["sfnn_ft_factorizer"], False)
            self.assertIs(plan["trials"][1]["settings"]["sfnn_ft_factorizer"], True)
            self.assertNotIn("ft_factorizer", plan["trials"][0]["settings"])

    def test_l1_factorizer_layer_name_matches_existing_grid_identity(self):
        values = ["none", "shared", "axis", "pair"]
        old = self.plan(["--grid", "sfnn_factorizer", *values])
        for name in ("sfnn_l1_factorizer", "sfnn-l1-factorizer"):
            new = self.plan(["--grid", name, *values])
            self.assertEqual(new["trials"], old["trials"])

    def test_duplicate_axes_or_values_rejected(self):
        for extra in (["--grid", "lr", "0.001"], ["--grid", "wrm_target_scaling", "600", "600"],
                      ["--grid", "lr"], ["--grid", "initial-state", "abc"]):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                self.plan(extra)

    def test_zero_and_none_save_rates_pass_through_without_affecting_validation(self):
        for value in (0, "none"):
            with self.subTest(value=value):
                grid.atomic_json(self.settings_path, {**self.common, "save_rate": value,
                                 "validation_rate": 1, "quantized_validation_rate": 1})
                for trial in self.plan()["trials"]:
                    self.assertEqual(trial["settings"]["save_rate"], value)
                    self.assertEqual(trial["settings"]["validation_rate"], 1)
                    self.assertEqual(trial["settings"]["quantized_validation_rate"], 1)

    def test_invalid_values_rejected(self):
        for extra in (["--grid", "wrm_target_scaling", "NaN"],
                      ["--grid", "superbatches", "0"], ["--grid", "batch_size", "1.5"],
                      ["--grid", "wrm_target_scaling", "-1"], ["--grid", "lr_min", "0.5"],
                      ["--grid", "sfnn_factorizer_alpha", "{}"]):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                self.plan(extra)

    def test_normalized_duplicate_settings_rejected(self):
        grid.atomic_json(self.settings_path, {**self.common, "lr-min": 0.00001})
        with self.assertRaisesRegex(ValueError, "duplicate normalized"):
            self.plan()

    def test_validation_count_all_and_numeric_values(self):
        for value in ("invalid", "300000", 0, -1, 1.5, True):
            with self.subTest(value=value):
                grid.atomic_json(self.settings_path, {**self.common, "test_positions": value})
                with self.assertRaisesRegex(ValueError, "positive integer or 'all'"):
                    self.plan()
                self.assertFalse(self.output.exists())
        for value in (None, "all", 300000):
            grid.atomic_json(self.settings_path, {**self.common, "test_positions": value})
            self.assertEqual(self.plan()["trials"][0]["settings"]["test_positions"], value)
        grid.atomic_json(self.settings_path, self.common)
        self.assertNotIn("test_positions", self.plan()["trials"][0]["settings"])

    def test_bundled_settings_use_explicit_all_positions(self):
        example = Path(grid.__file__).resolve().parent.parent / "docs/examples/grid-search-bulletou-settings.json"
        settings = grid.read_json(example)
        grid.check_settings(settings)
        self.assertEqual(settings["test_positions"], "all")

    def test_common_checkpoint_both_files_and_independent_starts(self):
        cp = self.checkpoint(self.root / "base")
        plan = self.plan(["--checkpoint", str(cp)])
        self.assertEqual({t["settings"]["initial_state"] for t in plan["trials"]}, {str(cp / "state.bin")})
        self.assertEqual({t["settings"]["initial_dataloader_pos"] for t in plan["trials"]}, {str(cp / "dataloader_pos.txt")})
        marker = cp / "nn-export-pending-or-invalid.txt"
        marker.write_text("pending", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "export is pending or invalid"):
            self.plan(["--checkpoint", str(cp)])
        marker.unlink()
        (cp / "dataloader_pos.txt").unlink()
        with self.assertRaisesRegex(ValueError, "dataloader_pos"):
            self.plan(["--checkpoint", str(cp)])

    def test_dry_run_no_writes_no_training(self):
        code, run = self.run_grid(["--dry-run"])
        self.assertEqual(code, 0)
        self.assertEqual(run.call_count, 0)
        self.assertFalse(self.output.exists())

    def test_preflight_accepts_visible_alias_but_not_prose(self):
        plan = {"exe": sys.executable, "cwd": str(Path.cwd()),
                "trials": [{"settings": {"sfnn_l1_factorizer": "none"}}]}
        help_text = ('  --settings-file <PATH>\n  --resume\n'
                     '  --sfnn-l1-factorizer <MODE>\n'
                     '      [aliases: --sfnn-factorizer]\n'
                     '      Do not use --made-up-option\n')
        result = subprocess.CompletedProcess([], 0, help_text, '')
        with patch.object(grid.subprocess, "run", return_value=result):
            grid.preflight_exe(plan)
            plan["trials"][0]["settings"]["made_up_option"] = True
            with self.assertRaisesRegex(ValueError, "made-up-option"):
                grid.preflight_exe(plan)

    def test_preflight_rejects_unknown_flag_before_training(self):
        plan = self.plan()
        plan["exe"] = sys.executable
        help_text = "  --settings-file <FILE>\n  --resume\n description --lr is not an option definition\n"
        with patch.object(grid.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, help_text, "")):
            with self.assertRaisesRegex(ValueError, "--lr"):
                grid.preflight_exe(plan)

    def test_csv_metric_order_last8_and_missing_final_not_carried(self):
        plan = self.plan()
        trial = plan["trials"][0]
        directory = grid.trial_dir(self.output, trial)
        self.checkpoint(directory)
        rows = [self.metrics(sb=1), {**self.metrics(sb=2), "quantized_value_accuracy": "0.70"},
                {**self.metrics(sb=4, checkpoint="0001"), "quantized_value_accuracy": "-", "test_value_loss": "nan"}]
        self.summary(directory, [*rows, self.metrics(epoch=2)])
        grid.atomic_json(directory / "grid-state.json", {"status": "done"})
        fields, result = grid.summarize(self.output, plan)
        row = result[0]
        self.assertEqual(fields[3:7], list(grid.METRICS))
        self.assertEqual(fields[-1], "checkpoint")
        self.assertEqual(row["quantized_value_accuracy"], "")
        self.assertEqual(row["test_value_loss"], "")
        self.assertEqual(fields[7:11], list(grid.LAST8_METRICS))
        self.assertFalse(any(k.startswith(("max_", "min_")) for k in fields))
        self.assertEqual(row["last8_qacc"], "0.6600000000")
        self.assertEqual(row["last8_loss"], "0.1200000000")
        self.assertEqual(row["checkpoint"], str(directory / "0001"))
        self.assertEqual(result[1]["status"], "done")
        self.assertEqual(len(result), 4)
        self.assertEqual(rows[-1]["quantized_value_accuracy"], "-")

    def test_last8_uses_sb_window_not_validation_count(self):
        plan = self.plan()
        trial = plan["trials"][0]
        trial["settings"]["superbatches"] = 16
        directory = grid.trial_dir(self.output, trial)
        rows = [{**self.metrics(sb=sb), "test_value_accuracy": str(sb / 100)}
                for sb in (1, 4, 8, 9, 12, 16)]
        # Missing/nonfinite values are excluded independently for each metric.
        for r in rows[-3:]:
            r["quantized_value_accuracy"] = "-"
        rows[-3]["test_value_loss"] = "inf"
        rows[-2]["test_value_loss"] = "nan"
        rows[-1]["test_value_loss"] = "0"
        self.summary(directory, [self.metrics(epoch=0, sb=16), *rows,
                                 self.metrics(epoch=2, sb=4)])
        result = grid.summarize(self.output, plan)[1]
        self.assertAlmostEqual(float(result[0]["last8_acc"]), (0.09 + 0.12 + 0.16) / 3)
        self.assertEqual(result[0]["last8_loss"], "0.0000000000")
        self.assertEqual(result[0].get("last8_qacc", ""), "")
        self.assertTrue(all(result[1].get(k, "") == "" for k in grid.LAST8_METRICS))

    def test_last8_warmup_epoch_is_independent(self):
        plan = self.plan()
        trial = plan["trials"][0]
        trial["settings"]["warmup_sb"] = 12
        directory = grid.trial_dir(self.output, trial)
        self.summary(directory, [
            {**self.metrics(epoch=0, sb=4), "test_value_accuracy": "0.99"},
            {**self.metrics(epoch=0, sb=5), "test_value_accuracy": "0.2"},
            {**self.metrics(epoch=0, sb=12), "test_value_accuracy": "0.4"},
            self.metrics(epoch=1, sb=4)])
        rows = grid.summarize(self.output, plan)[1]
        self.assertEqual(rows[0]["last8_acc"], "0.3000000000")
        self.assertEqual(rows[1]["last8_acc"], "0.6300000000")

    def test_last8_csv_fixed_ten_decimal_places(self):
        plan = self.plan()
        directory = grid.trial_dir(self.output, plan["trials"][0])
        values = ("0.6349", "0.000000123456", "0", "1.23456789016")
        self.summary(directory, [{**self.metrics(), **dict(zip(grid.METRICS, values))}])
        path = self.output / "grid_summary.csv"
        grid.write_summary(self.output, plan, path)
        row = self.csv_rows(path)[0]
        self.assertEqual([row[k] for k in grid.LAST8_METRICS],
                         ["0.6349000000", "0.0000001235", "0.0000000000", "1.2345678902"])
        for key in grid.LAST8_METRICS:
            self.assertRegex(row[key], r"^\d+\.\d{10}$")

    def test_summary_omits_final_sb_lr_but_keeps_configured_lr(self):
        plan = self.plan()
        trial = plan["trials"][0]
        directory = grid.trial_dir(self.output, trial)
        self.summary(directory, [{**self.metrics(), "lr_start": "0.000015", "lr_end": "0.000014"}])
        source = (directory / grid.SUMMARY_CSV_NAME).read_bytes()
        path = self.output / "grid_summary.csv"
        grid.write_summary(self.output, plan, path)
        rows = self.csv_rows(path)
        for row in rows:
            self.assertNotIn("lr_start", row)
            self.assertNotIn("lr_end", row)
        self.assertEqual(float(rows[0]["lr"]), trial["settings"]["lr"])
        self.assertEqual(float(rows[0]["lr_min"]), trial["settings"]["lr_min"])
        self.assertEqual((directory / grid.SUMMARY_CSV_NAME).read_bytes(), source)

    def test_unsaved_peak_no_invented_checkpoint(self):
        plan = self.plan()
        directory = grid.trial_dir(self.output, plan["trials"][0])
        self.summary(directory, [self.metrics(), self.metrics(epoch=2)])
        grid.atomic_json(directory / "grid-state.json", {"status": "done"})
        row = grid.summarize(self.output, plan)[1][0]
        self.assertEqual(row["checkpoint"], "")
        self.assertEqual(row["last8_qacc"], "0.6200000000")

    def test_empty_and_zero_metrics(self):
        plan = self.plan()
        directory = grid.trial_dir(self.output, plan["trials"][0])
        row = self.metrics()
        row.update({key: "0" for key in grid.METRICS})
        self.summary(directory, [row, self.metrics(epoch=2)])
        grid.atomic_json(directory / "grid-state.json", {"status": "done"})
        result = grid.summarize(self.output, plan)[1]
        self.assertEqual(result[0]["last8_qloss"], "0.0000000000")
        self.assertEqual(result[0]["test_value_accuracy"], "0")
        self.assertEqual(len(result), 4)

    def test_duplicate_points_use_latest_row_not_file_time(self):
        directory = self.root / "trial"
        self.summary(directory, [{**self.metrics(), "test_value_accuracy": "0.9"}, self.metrics()])
        self.assertEqual(len(grid.log_rows(directory)), 1)
        self.assertEqual(grid.log_rows(directory)[0]["test_value_accuracy"], "0.63")

    def test_summary_keeps_completed_epochs_and_blanks_partial_epochs(self):
        plan = self.plan()
        directory = grid.trial_dir(self.output, plan["trials"][0])
        self.summary(directory, [self.metrics(epoch=1), self.metrics(epoch=2, sb=2)])
        source = (directory / grid.SUMMARY_CSV_NAME).read_bytes()
        for status in ("pending", "running", "interrupted", "failed", "done"):
            with self.subTest(status=status):
                grid.atomic_json(directory / "grid-state.json", {"status": status})
                path = self.output / "grid_summary.csv"
                result = grid.write_summary(self.output, plan, path)
                self.assertEqual(len(result), 4)
                self.assertEqual(result[0]["lr"], 0.0001)
                self.assertEqual(result[0]["status"], "done")
                self.assertEqual(result[0]["test_value_accuracy"], "0.63")
                self.assertEqual(result[0]["trial_status"], "incomplete" if status == "done" else status)
                with path.open(encoding="utf-8-sig", newline="") as f:
                    reader = csv.DictReader(f)
                    self.assertIn("test_value_accuracy", reader.fieldnames)
                    for row in reader:
                        if row["trial"] == "1" and row["epoch"] == "1":
                            continue
                    for key in (*grid.METRICS, *grid.LAST8_METRICS, "checkpoint", "superbatch", "positions"):
                            self.assertEqual(row[key], "")
        self.assertEqual((directory / grid.SUMMARY_CSV_NAME).read_bytes(), source)

    def test_summary_recovers_saved_final_but_excludes_failed_trial(self):
        plan = self.plan()
        directory = grid.trial_dir(self.output, plan["trials"][0])
        self.checkpoint(directory, "0002")
        self.summary(directory, [self.metrics(epoch=1, sb=2), self.metrics(epoch=2, checkpoint="0002")])
        grid.atomic_json(directory / "grid-state.json", {"status": "interrupted"})
        rows = grid.summarize(self.output, plan)[1]
        self.assertEqual([r["epoch"] for r in rows if r["status"] == "done"], [2])
        self.assertEqual(rows[0]["trial_status"], "done")
        grid.atomic_json(directory / "grid-state.json", {"status": "failed"})
        rows = grid.summarize(self.output, plan)[1]
        self.assertEqual(rows[1]["status"], "done")
        self.assertEqual(rows[1]["trial_status"], "failed")
        self.assertEqual(rows[1]["test_value_accuracy"], "0.63")

    def test_truncated_row_rejected_without_touching_source(self):
        directory = self.root / "trial"
        directory.mkdir()
        path = directory / grid.SUMMARY_CSV_NAME
        path.write_text("epoch,superbatch,test_value_accuracy\n1,", encoding="utf-8")
        before = path.read_bytes()
        with self.assertRaises(ValueError):
            grid.log_rows(directory)
        self.assertEqual(path.read_bytes(), before)

    def test_checkpoint_path_cannot_escape_trial(self):
        with self.assertRaises(ValueError):
            grid.checkpoint_path(self.root / "trial", {"checkpoint": "../other"})

    def test_complete_conditions_skip_and_summary_only_needs_no_exe(self):
        code, first = self.run_grid()
        self.assertEqual((code, first.call_count), (0, 2))
        code, second = self.run_grid()
        self.assertEqual((code, second.call_count), (0, 0))
        with patch.object(grid, "preflight_exe", side_effect=AssertionError("must not run exe")):
            with redirect_stdout(io.StringIO()):
                self.assertEqual(grid.main(["--output-folder", str(self.output), "--summary-only"]), 0)
        with (self.output / "grid_summary.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(row["status"] == "done" for row in rows))

    def test_changed_plan_refused_without_overwriting(self):
        self.run_grid()
        before = (self.output / grid.MANIFEST).read_bytes()
        grid.atomic_json(self.settings_path, {**self.common, "wrm_in_offset": 10})
        with self.assertRaisesRegex(ValueError, "manifest differs"):
            self.run_grid()
        self.assertEqual((self.output / grid.MANIFEST).read_bytes(), before)

    def test_interrupt_resume_uses_own_state_not_common_initial(self):
        cp = self.checkpoint(self.root / "base")
        extra = ["--checkpoint", str(cp)]

        def interrupted(command, directory, cwd, trial_id):
            self.checkpoint(directory)
            self.summary(directory, [self.metrics(epoch=1, checkpoint="0001")])
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            self.run_grid(extra, interrupted)
        with self.assertRaisesRegex(ValueError, "--resume"):
            self.run_grid(extra)

        def resumed(command, directory, cwd, trial_id):
            settings = grid.read_json(Path(command[2]))
            if trial_id == 1:
                self.assertIn("--resume", command)
                self.assertNotIn("initial_state", settings)
                self.assertNotIn("initial_dataloader_pos", settings)
            else:
                self.assertNotIn("--resume", command)
                self.assertEqual(settings["initial_state"], str(cp / "state.bin"))
            return self.fake_run(command, directory, cwd, trial_id)

        code, calls = self.run_grid([*extra, "--resume"], resumed)
        self.assertEqual((code, calls.call_count), (0, 2))

    def test_wsd_grid_schedule_overrides_unused_lr_floor_and_supports_delayed_qat(self):
        settings = {**self.common, "arch": "SFNNv20_halfkahm2_1024_16_32_k3k3_progress8",
                    "lr": 0.000005, "lr_min": 0.00001, "sfnn_qat_after_warmup": True}
        grid.atomic_json(self.settings_path, settings)
        args = grid.parse_args([*self.argv[:-3], "--grid", "lr_schedule", "wsd", "one-cycle"])
        trials = grid.make_plan(args)["trials"]
        self.assertEqual([t["settings"]["lr_schedule"] for t in trials], ["wsd", "one-cycle"])
        with self.assertRaisesRegex(ValueError, "lr_min"):
            grid.check_settings({**settings, "sfnn_qat_after_warmup": False, "lr_schedule": "step"})

    def test_lost_wsd_metadata_cannot_turn_resume_into_step(self):
        settings = {**self.common, "arch": "SFNNv20_halfkahm2_1024_16_32_k3k3_progress8",
                    "optimizer": "radam", "lr_schedule": "wsd"}
        cp = self.sfnnv20_checkpoint(self.output, "0001-0004sb")
        grid.atomic_json(cp / "bulletou-settings.json", settings)
        with self.assertRaisesRegex(ValueError, "missing LR cycle"):
            grid.check_sfnnv20_resume(self.output, {**settings, "lr_schedule": "step"})

    def test_wsd_trial_and_resume_phase_checks(self):
        settings = {**self.common, "arch": "SFNNv20_halfkahm2_1024_16_32_k3k3_progress8",
                    "optimizer": "radam", "lr_schedule": "wsd", "lr_warmup_pct": 0.2,
                    "sfnn_qat_after_warmup": True, "lr_total_steps": 100, "lr_decay_pct": 0.25}
        grid.atomic_json(self.settings_path, settings)
        trial = self.plan()["trials"][0]
        cp = self.sfnnv20_checkpoint(self.output, "0001-0004sb")
        grid.atomic_json(cp / "wsd.json", {"steps": 100, "peak": trial["settings"]["lr"],
                         "warmup": 0.2, "div": 25, "final_div": 10000,
                         "wsd": {"warmup_steps": 20, "decay_start": 75}})
        grid.check_sfnnv20_resume(self.output, trial["settings"])
        for change in ({"lr_schedule": "one-cycle"}, {"lr_decay_pct": 0.4}, {"lr_total_steps": 99}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                grid.check_sfnnv20_resume(self.output, {**trial["settings"], **change})
        for change in ({"lr_schedule": "one-cycle"}, {"lr_decay_pct": -0.1}, {"lr_decay_pct": 1.1},
                       {"lr_warmup_pct": 1}, {"warmup": True}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                grid.check_cycle_options({**settings, **change})

    def test_sfnnv20_resume_checks_actual_cycle_before_grid_writes(self):
        settings = {**self.common, "arch": "SFNNv20_halfkahm2_1024_16_32_k3k3_progress8",
                    "loss": "wrm", "lr_schedule": "one-cycle", "lr_warmup_pct": 1 / 30,
                    "batch_size": 8, "positions_per_superbatch": 17,
                    "superbatches": {"epoch1": 4, "epoch2": 2}}
        grid.atomic_json(self.settings_path, settings)
        plan = self.plan()
        trial = plan["trials"][0]
        directory = grid.trial_dir(self.output, trial)
        cp = self.sfnnv20_checkpoint(directory, "0001-0004sb")
        (cp / "sfnn2-optimizer.txt").write_text("ranger\n")
        (cp / "sfnn2-loss.txt").write_text("wrm")
        grid.atomic_json(cp / "one-cycle.json", {"steps": 12, "peak": 0.0001, "warmup": 0.033333335,
                                                 "div": 25, "final_div": 10000})
        self.summary(directory, [self.metrics()])
        manifest = self.output / "grid-manifest.json"
        grid.atomic_json(manifest, plan)
        before = {p: p.read_bytes() for p in self.output.rglob("*") if p.is_file()}
        grid.atomic_json(self.settings_path, {**settings, "max_epochs": 3})
        with self.assertRaisesRegex(ValueError, "saved=12, requested=16"):
            self.run_grid(["--resume"])
        self.assertEqual(before, {p: p.read_bytes() for p in self.output.rglob("*") if p.is_file()})
        explicit = {**trial["settings"], "max_epochs": 3, "lr_total_steps": 12}
        grid.check_sfnnv20_resume(directory, explicit)
        alias = {**explicit, "lr_schedule": "one_cycle", "sfnn_qat_after_warmup": True}
        grid.check_settings(alias)
        grid.check_sfnnv20_resume(directory, alias)
        grid.check_cycle_options(alias)
        for invalid in ({"lr_total_steps": 1}, {"lr_div_factor": 0}, {"lr_warmup_pct": 1.1},
                        {"lr_schedule": "step"}, {"warmup_sb": 1}, {"lr": {"epoch1": 0.01}}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                grid.check_cycle_options({**explicit, **invalid})
        for key, value in (("lr", 0.0002), ("lr_warmup_pct", 0.05), ("lr_div_factor", 20),
                           ("lr_final_div_factor", 40), ("loss", "stockfish-2026"), ("optimizer", "adamw"),
                           ("lr_schedule", "step")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                grid.check_sfnnv20_resume(directory, {**explicit, key: value})

    def test_sfnnv20_resume_uses_saved_input_identity_and_optional_epoch_fallback(self):
        settings = {**self.common, "arch": "SFNNv20_halfkahm2_1024_16_32_k3k3_progress8",
                    "optimizer": "radam", "score_drop_abs": 4144, "lr": {"epoch1": .001, "epoch2": .0005}}
        cp = self.sfnnv20_checkpoint(self.output, "0001-0004sb")
        saved = {**settings, "superbatches": {"epoch1": 4}}
        saved["score-drop-abs"] = saved.pop("score_drop_abs")
        grid.atomic_json(cp / "bulletou-settings.json", saved)
        (cp / "epoch_superbatches.txt").unlink()
        changed = {**settings, "teacher": {"epoch1": settings["teacher"], "epoch2": ["A", "B"]},
                   "validation_score_drop_abs": 500, "lr": {"epoch1": .00100000001, "epoch2": .0003}}
        grid.check_sfnnv20_resume(self.output, changed)
        for key, value in (("batch_size", 8192), ("lr", .002), ("score_drop_abs", 0)):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                grid.check_sfnnv20_resume(self.output, {**changed, key: value})
        (cp / "epoch_superbatches.txt").write_text("3")
        with self.assertRaisesRegex(ValueError, "epoch length"):
            grid.check_sfnnv20_resume(self.output, settings)
        (cp / "epoch_superbatches.txt").write_text("4")
        (cp / "sfnn2-batches-per-superbatch.txt").write_text("2")
        with self.assertRaisesRegex(ValueError, "batches per superbatch"):
            grid.check_sfnnv20_resume(self.output, settings)
        (cp / "sfnn2-batches-per-superbatch.txt").unlink()
        with self.assertRaisesRegex(ValueError, "missing"):
            grid.check_sfnnv20_resume(self.output, settings)

    def test_sfnnv20_resume_checks_saved_global_count_independent_of_epoch_schedule(self):
        settings = {**self.common, "arch": "SFNNv20_halfkahm2_1024_16_32_k3k3_progress8",
                    "optimizer": "radam", "batch_size": 8, "superbatches": 12}
        cp = self.sfnnv20_checkpoint(self.output, "0002-0002sb")
        log = cp / "learn.log"
        log.write_text(log.read_text().replace(",1,1,teacher", ",1,48,teacher"))
        count = cp / "sfnn2-completed-superbatches.txt"
        count.write_text("6")
        grid.check_sfnnv20_resume(self.output, settings)
        for value in ("1", "7", "truncated"):
            count.write_text(value)
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "cumulative"):
                grid.check_sfnnv20_resume(self.output, settings)

    def test_grid_reports_qat_gates_and_sampling_seed(self):
        plan = self.plan()
        keys = {"sfnn_qat_after_warmup": True, "ft_weight_qat_start_sb": 21,
                "ft_i8_clamp": False, "teacher_shuffle_seed": 42}
        plan["trials"][0]["settings"].update(keys)
        fields, rows = grid.summarize(self.output, plan)
        for key, value in keys.items():
            self.assertIn(key, fields)
            self.assertEqual(rows[0][key], value)

    def test_sfnnv20_resume_without_cycle_or_identity_files(self):
        settings = {**self.common, "arch": "SFNN2_halfkahm2_1024_16_32_k3k3_progress8",
                    "optimizer": "radam"}
        self.sfnnv20_checkpoint(self.output, "0001-0004sb")
        grid.check_sfnnv20_resume(self.output, settings)
        with self.assertRaisesRegex(ValueError, "one-cycle"):
            grid.check_sfnnv20_resume(self.output, {**settings, "lr_schedule": "one-cycle"})

    def test_resume_refuses_interrupted_checkpoint_before_archive_or_launch(self):
        def interrupted(command, directory, cwd, trial_id):
            self.summary(directory, [self.metrics(sb=2)])
            stage = directory / "0001-0002sb.tmp-123-0"
            stage.mkdir()
            (stage / "state.bin.tmp").write_bytes(b"partial state")
            raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            self.run_grid(child=interrupted)
        directory = grid.trial_dir(self.output, self.plan()["trials"][0])
        stage = directory / "0001-0002sb.tmp-123-0"
        manifest = (self.output / "grid-manifest.json").read_bytes()
        summary = (directory / grid.SUMMARY_CSV_NAME).read_bytes()
        with patch.object(grid, "preflight_exe"), patch.object(grid, "run_child") as child:
            with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "interrupted save"):
                grid.main([*self.argv, "--resume"])
        child.assert_not_called()
        self.assertEqual((self.output / "grid-manifest.json").read_bytes(), manifest)
        self.assertEqual((directory / grid.SUMMARY_CSV_NAME).read_bytes(), summary)
        self.assertEqual((stage / "state.bin.tmp").read_bytes(), b"partial state")
        self.assertFalse((self.output / "interrupted-runs").exists())

    def test_resume_refuses_checkpoint_with_pending_export(self):
        directory = self.root / "trial"
        checkpoint = self.checkpoint(directory, "0001-0002sb")
        (checkpoint / "nn-export-pending-or-invalid.txt").write_text("invalid")
        with self.assertRaisesRegex(ValueError, "pending or invalid"):
            grid.reject_interrupted_checkpoint_export(directory)

    def test_resume_rejects_corrupt_or_mismatched_checkpoint_metadata(self):
        directory = self.root / "trial"
        checkpoint = self.checkpoint(directory, "0001-0002sb")
        self.assertTrue(grid.checkpoint_metadata_valid(checkpoint))
        original_log = (checkpoint / "learn.log").read_text(encoding="utf-8")
        for contents in ("bad", original_log.replace("SFNN,1,2,", "SFNN,1,3,"),
                         original_log + "SFNN,2,3\n"):
            (checkpoint / "learn.log").write_text(contents, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid metadata"):
                grid.reject_interrupted_checkpoint_export(directory)
        (checkpoint / "learn.log").write_text(original_log, encoding="utf-8")
        (checkpoint / "dataloader_pos.txt").write_text("broken", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "invalid metadata"):
            grid.reject_interrupted_checkpoint_export(directory)

    def test_resume_archives_unsaved_progress_and_restarts_initial_state(self):
        def interrupted(command, directory, cwd, trial_id):
            self.summary(directory, [self.metrics(sb=2)])
            raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            self.run_grid(child=interrupted)
        old = grid.trial_dir(self.output, self.plan()["trials"][0])
        original_log = (old / grid.SUMMARY_CSV_NAME).read_bytes()
        (old / "resume-config.txt").write_text("stale-pointer", encoding="utf-8")
        def restarted(command, directory, cwd, trial_id):
            self.assertNotIn("--resume", command)
            self.assertFalse((directory / "resume-config.txt").exists())
            self.assertEqual(grid.log_rows(directory), [])
            return self.fake_run(command, directory, cwd, trial_id)
        code, run = self.run_grid(["--resume"], restarted)
        self.assertEqual((code, run.call_count), (0,2))
        archives = list((self.output / "interrupted-runs").iterdir())
        self.assertEqual(len(archives),1)
        self.assertEqual((archives[0] / grid.SUMMARY_CSV_NAME).read_bytes(), original_log)
        self.assertEqual((archives[0] / "resume-config.txt").read_text(), "stale-pointer")

    def test_unsaved_restart_retains_common_initial_checkpoint(self):
        cp = self.checkpoint(self.root / "base")
        extra = ["--checkpoint", str(cp)]
        def interrupted(command,directory,cwd,trial_id):
            self.summary(directory,[self.metrics(sb=2)])
            raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            self.run_grid(extra,interrupted)
        def restarted(command,directory,cwd,trial_id):
            self.assertNotIn("--resume",command)
            s=grid.read_json(Path(command[2]))
            self.assertEqual(s["initial_state"],str(cp / "state.bin"))
            self.assertEqual(s["initial_dataloader_pos"],str(cp / "dataloader_pos.txt"))
            return self.fake_run(command,directory,cwd,trial_id)
        self.assertEqual(self.run_grid([*extra,"--resume"],restarted)[0],0)

    def test_unsaved_restart_handles_truncated_csv_and_dry_run_is_read_only(self):
        def interrupted(command,directory,cwd,trial_id):
            self.summary(directory,[self.metrics(sb=2)])
            raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            self.run_grid(child=interrupted)
        directory=grid.trial_dir(self.output,self.plan()["trials"][0])
        path=directory / grid.SUMMARY_CSV_NAME
        path.write_text("epoch,superbatch,test_value_accuracy\n1,",encoding="utf-8")
        with patch.object(grid,"preflight_exe"),redirect_stdout(io.StringIO()):
            self.assertEqual(grid.main([*self.argv,"--resume","--dry-run"]),0)
        self.assertFalse((self.output / "interrupted-runs").exists())
        self.assertEqual(self.run_grid(["--resume"])[0],0)
        archive=next((self.output / "interrupted-runs").iterdir())
        self.assertEqual((archive / grid.SUMMARY_CSV_NAME).read_text(),"epoch,superbatch,test_value_accuracy\n1,")

    def test_interrupted_trial_needs_the_final_checkpoint_at_the_right_position(self):
        trial = self.plan()["trials"][0]
        directory = grid.trial_dir(self.output, trial)
        state = {"status": "interrupted"}
        for name in ["0001", "0002-0003sb", "0002-0004sb"]:
            cp = self.checkpoint(directory, name)
            self.summary(directory, [self.metrics(epoch=2, checkpoint=name)])
            with self.subTest(checkpoint=name):
                self.assertEqual(grid.is_complete(directory, trial, state), name == "0002-0004sb")
                self.assertEqual(bool(grid.checkpoint_path(directory, grid.log_rows(directory)[0])),
                                 name == "0002-0004sb")
        marker = cp / "nn-export-pending-or-invalid.txt"
        marker.write_text("pending")
        self.assertFalse(grid.is_complete(directory, trial, state))
        marker.unlink()
        (cp / "dataloader_pos.txt").write_text("invalid")
        self.assertFalse(grid.is_complete(directory, trial, state))

    def test_named_checkpoint_requires_matching_teacher_cursor_and_log(self):
        cp = self.checkpoint(self.output, "0002-0004sb")
        row = self.metrics(epoch=2, checkpoint=cp.name)
        for name, bad in (("dataloader_pos.txt", "123,bad"), ("learn.log", "truncated")):
            with self.subTest(file=name):
                original = (cp / name).read_bytes()
                (cp / name).write_text(bad)
                self.assertFalse(grid.checkpoint_path(self.output, row))
                self.assertFalse(grid.has_resume_checkpoint(self.output))
                with self.assertRaisesRegex(ValueError, "invalid metadata"):
                    grid.reject_interrupted_checkpoint_export(self.output)
                (cp / name).write_bytes(original)
        self.assertTrue(grid.has_resume_checkpoint(self.output))

    def test_native_checkpoint_tie_prefers_last_legacy_candidate(self):
        self.checkpoint(self.output, "0002-0004sb")
        legacy = self.checkpoint(self.output, "0002")
        self.assertEqual(grid.latest_resume_checkpoint(self.output), (legacy, (2, 4)))
        with self.assertRaisesRegex(ValueError, "epoch-superbatch"):
            grid.check_sfnnv20_resume(self.output, {"arch": "SFNNv20_halfkahm2_1024_16_32_k3k3_progress8"})
        later = self.checkpoint(self.output, "0003-0001sb")
        self.assertEqual(grid.latest_resume_checkpoint(self.output), (later, (3, 1)))

    def test_failed_run_even_with_final_save_not_skipped(self):
        plan = self.plan()
        trial = plan["trials"][0]
        directory = grid.trial_dir(self.output, trial)
        self.checkpoint(directory, "0002")
        self.summary(directory, [self.metrics(epoch=2, checkpoint="0002")])
        self.assertTrue(grid.is_complete(directory, trial, {"status": "running"}))
        self.assertFalse(grid.is_complete(directory, trial, {"status": "failed"}))

    def test_failure_stops_or_continues_and_returns_nonzero(self):
        def fail(command, directory, cwd, trial_id):
            return 2, 0.1
        code, calls = self.run_grid(child=fail)
        self.assertEqual((code, calls.call_count), (1, 1))
        code, calls = self.run_grid(["--continue-on-error"], child=fail)
        self.assertEqual((code, calls.call_count), (1, 2))

    def test_exit_zero_without_final_row_is_failure(self):
        code, calls = self.run_grid(child=lambda *args: (0, 0.1))
        self.assertEqual((code, calls.call_count), (1, 1))

    def test_nested_lock_refused(self):
        with grid.grid_lock(self.output):
            with self.assertRaises(ValueError):
                with grid.grid_lock(self.output):
                    self.fail("nested lock succeeded")
        with grid.grid_lock(self.output):
            pass

    def test_real_child_streams_stdout_and_stderr_and_preserves_exit(self):
        with redirect_stdout(io.StringIO()) as output:
            code, elapsed = grid.run_child([sys.executable, "-u", "-c",
                "import sys; print('train'); print('qvalid',file=sys.stderr); sys.exit(3)"],
                self.root, str(self.root), 7)
        self.assertEqual(code, 3)
        self.assertGreater(elapsed, 0)
        self.assertIn("[TRIAL 7] train", output.getvalue())
        self.assertIn("qvalid", (self.root / "stdout.log").read_text(encoding="utf-8"))

    def test_summary_cannot_overwrite_trial_log(self):
        with self.assertRaisesRegex(ValueError, "outside trials"):
            self.run_grid(["--summary-csv", str(self.output / "trials" / "a" / "summary-learn.csv")])

    def test_flat_trial_layout_and_summary_protection(self):
        plan = self.plan()
        trial = plan["trials"][0]
        directory = grid.trial_dir(self.output, trial)
        self.assertEqual(directory, self.output / trial["name"])
        with self.assertRaisesRegex(ValueError, "outside trials"):
            self.run_grid(["--summary-csv", str(directory / "summary-learn.csv")])

    def test_legacy_nested_manifest_retains_location_on_resume(self):
        old = self.plan()
        for trial in old["trials"]:
            trial["settings"]["output"] = str(self.output / "trials" / trial["name"])
        merged, _ = grid.plan_resume(self.output, old, self.plan())
        for trial in merged["trials"]:
            self.assertEqual(grid.trial_dir(self.output, trial), self.output / "trials" / trial["name"])

    def saved_scale_grid(self):
        argv = [*self.argv[:-3], "--wrm-target-scalings", "600", "1200", "1800"]
        plan = grid.make_plan(grid.parse_args(argv))
        self.output.mkdir()
        grid.atomic_json(self.output / grid.MANIFEST, plan)
        for t in plan["trials"]:
            directory = grid.trial_dir(self.output, t)
            is_v20 = t["settings"]["arch"].startswith("SFNNv20_")
            cp = self.sfnnv20_checkpoint(directory, "0002-0004sb") if is_v20 else self.checkpoint(directory, "0002")
            if is_v20:
                (cp / "sfnn2-optimizer.txt").write_text(t["settings"].get("optimizer", "ranger"))
                (cp / "sfnn2-loss.txt").write_text(t["settings"].get("loss", "bce"))
            self.summary(directory, [self.metrics(epoch=1), self.metrics(epoch=2, checkpoint=cp.name)])
            grid.atomic_json(directory / "bulletou-settings.json", t["settings"])
            grid.atomic_json(directory / "grid-state.json", {"status": "done", "elapsed_seconds": 3.0})
        return argv, plan

    def test_extend_subset_preserves_ids_folders_and_old_csv_results(self):
        argv, old = self.saved_scale_grid()
        untouched = grid.trial_dir(self.output, old["trials"][2])
        before = {p.name: p.read_bytes() for p in untouched.iterdir() if p.is_file()}
        original = {t["id"]: (grid.trial_dir(self.output, t) / "bulletou-settings.json").read_bytes()
                    for t in old["trials"]}
        requested = [*argv[:-1], "--resume", "--epochs", "7"]  # 600 / 1200 only
        seen = []

        def resumed(command, directory, cwd, trial_id):
            seen.append(trial_id)
            self.assertIn("--resume", command)
            s = grid.read_json(Path(command[2]))
            self.assertEqual(s["max_epochs"], 7)
            self.assertEqual(directory, grid.trial_dir(self.output, old["trials"][trial_id-1]))
            self.checkpoint(directory, "0007")
            self.summary(directory, [*grid.log_rows(directory), *[
                self.metrics(epoch=e, checkpoint="0007" if e == 7 else "-") for e in range(3,8)]])
            return 0, 1.0

        with patch.object(grid, "preflight_exe"), patch.object(grid, "run_child", side_effect=resumed), redirect_stdout(io.StringIO()):
            self.assertEqual(grid.main(requested), 0)
            self.assertEqual(grid.main(requested), 0)  # Idempotent; no second extension.
        self.assertEqual(seen, [1,2])
        merged = grid.read_json(self.output / grid.MANIFEST)
        self.assertEqual([t["settings"]["max_epochs"] for t in merged["trials"]], [7,7,2])
        self.assertEqual(merged["axes"], old["axes"])
        self.assertEqual(merged["report_epochs"], list(range(1,8)))
        self.assertEqual(before, {p.name: p.read_bytes() for p in untouched.iterdir() if p.is_file()})
        for t in old["trials"]:
            self.assertEqual(original[t["id"]], (grid.trial_dir(self.output,t) / "bulletou-settings.json").read_bytes())
        rows = grid.summarize(self.output, merged)[1]
        self.assertEqual(len(rows), 16)  # 7 + 7 + 2; no fictitious extra 1800 epochs.
        self.assertTrue(all(r["status"] == "done" for r in rows))

    def test_resume_reordered_subset_keeps_original_trial_id(self):
        argv, old = self.saved_scale_grid()
        req = grid.make_plan(grid.parse_args([*argv[:-3], "1200", "--epochs", "7", "--resume"]))
        merged, selected = grid.plan_resume(self.output, old, req)
        self.assertEqual(selected, {2})
        self.assertEqual(merged["trials"][0]["name"], old["trials"][1]["name"])
        self.assertEqual([t["id"] for t in merged["trials"]], [2, 1, 3])
        rows = grid.summarize(self.output, merged)[1]
        self.assertEqual([r["status"] for r in rows if r["trial"] == 2],
                         ["done", "done", "incomplete", "incomplete", "incomplete", "incomplete", "incomplete"])
        self.assertEqual({r["trial_status"] for r in rows if r["trial"] == 1}, {"done"})

    def test_extension_with_missing_checkpoint_refuses_restart(self):
        argv, old = self.saved_scale_grid()
        (grid.trial_dir(self.output, old["trials"][1]) / "0002" / "state.bin").unlink()
        before = (self.output / grid.MANIFEST).read_bytes()
        with patch.object(grid,"preflight_exe"),patch.object(grid,"run_child") as child,redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "checkpoint is incomplete"):
                grid.main([*argv,"--resume","--epochs","7"])
        child.assert_not_called()
        self.assertEqual((self.output / grid.MANIFEST).read_bytes(), before)
        self.assertFalse((self.output / "interrupted-runs").exists())

    def test_resume_adds_conditions_without_changing_existing_results(self):
        argv, old = self.saved_scale_grid()
        before = {p: p.read_bytes() for t in old["trials"]
                  for p in grid.trial_dir(self.output, t).rglob("*") if p.is_file()}
        requested = [*argv[:-3], "2400", "600", "3000", "--resume"]
        seen = []
        def child(command, directory, cwd, trial_id):
            self.assertNotIn("--resume", command)
            seen.append(trial_id)
            self.summary(directory, [self.metrics(epoch=1), self.metrics(epoch=2)])
            return 0, 1.0
        with patch.object(grid, "preflight_exe"), patch.object(grid, "run_child", side_effect=child), redirect_stdout(io.StringIO()):
            self.assertEqual(grid.main([*requested, "--dry-run"]), 0)
            self.assertEqual(grid.read_json(self.output / grid.MANIFEST), old)
            self.assertEqual(grid.main(requested), 0)
            self.assertEqual(grid.main(requested), 0)
        self.assertEqual(seen, [4, 5])
        merged = grid.read_json(self.output / grid.MANIFEST)
        self.assertEqual([t for t in merged["trials"] if t["id"] <= 3], old["trials"])
        self.assertEqual([t["id"] for t in merged["trials"]], [4, 1, 5, 2, 3])
        self.assertEqual([r["trial"] for r in grid.summarize(self.output, merged)[1]],
                         [4, 4, 1, 1, 5, 5, 2, 2, 3, 3])
        self.assertEqual(merged["axes"]["wrm_target_scaling"], [600, 1200, 1800, 2400, 3000])
        self.assertEqual(before, {p: p.read_bytes() for p in before})
        self.assertEqual({r["trial"] for r in grid.summarize(self.output, merged)[1]}, {1,2,3,4,5})

    def test_resume_error_lists_changes_without_writing(self):
        argv, old = self.saved_scale_grid()
        before = (self.output / grid.MANIFEST).read_bytes()
        grid.atomic_json(self.settings_path, {**self.common, "arch": "SFNN_halfka2_256_8_32"})
        with self.assertRaises(ValueError) as error:
            grid.main([*argv, "--resume", "--epochs", "3"])
        message = str(error.exception)
        self.assertIn("checkpoint-incompatible settings changed: arch", message)
        self.assertIn('requested="SFNN_halfka2_256_8_32"', message)
        self.assertNotIn("max_epochs: saved=", message)
        self.assertEqual(before, (self.output / grid.MANIFEST).read_bytes())
        self.assertEqual(grid.settings_diff({"batches_per_update": 1}, {"batches_per_update": 4}),
                         "  batches_per_update: saved=1, requested=4")
        self.assertIn("saved=null, requested=<not specified>", grid.settings_diff({"x": None}, {}))

    def test_resume_rejects_changed_threat_layout_without_writing(self):
        _, old = self.saved_scale_grid()
        before = (self.output / grid.MANIFEST).read_bytes()
        for setting, value in (("sfnn_threat_width", 256), ("sfnn_threat_factorizer", True)):
            requested = json.loads(json.dumps(old))
            for trial in requested["trials"]:
                trial["settings"][setting] = value
            with self.assertRaisesRegex(ValueError, f"checkpoint-incompatible settings changed: {setting}"):
                grid.plan_resume(self.output, old, requested)
            self.assertEqual(before, (self.output / grid.MANIFEST).read_bytes())

    def test_qat_after_warmup_requires_one_cycle(self):
        options = {**self.common, "arch": "SFNNv20_halfkahm2_ThreatFullSD_1536_16_64_k4k4",
                   "sfnn_qat_after_warmup": True, "lr_schedule": "one-cycle"}
        grid.check_settings(options)
        for extra in ({"lr_schedule": "step"}, {"sfnn_qat_after_warmup": 1}):
            with self.assertRaises(ValueError):
                grid.check_settings({**options, **extra})

    def test_ft_qat_start_is_a_positive_global_sb(self):
        options = {**self.common, "arch": "SFNNv20_halfkahm2_ThreatFullSD_1536_16_64_k4k4"}
        grid.check_settings({**options, "ft_weight_qat_start_sb": 10})
        for value in (0, -1, True, 2.5, "10"):
            with self.assertRaises(ValueError):
                grid.check_settings({**options, "ft_weight_qat_start_sb": value})
        with self.assertRaises(ValueError):
            grid.check_settings({**self.common, "ft_weight_qat_start_sb": 10})

    def test_i8_clamp_requires_packed_threat(self):
        options = {**self.common, "arch": "SFNNv20_halfkahm2_ThreatFullSD_1536_16_64_k4k4", "ft_i8_clamp": True}
        with self.assertRaises(ValueError):
            grid.check_settings(options)
        grid.check_settings({**options, "sfnn_threat_width": 512})
        with self.assertRaises(ValueError):
            grid.check_settings({**options, "sfnn_threat_width": 512, "ft_i8_clamp": "false"})

    def test_training_filter_settings_in_summary(self):
        settings = {**self.common, "skip_in_check": True, "score_drop_abs": 4144,
                    "validation_score_drop_abs": 0}
        grid.atomic_json(self.settings_path, settings)
        fields, rows = grid.summarize(self.output, self.plan())
        self.assertIn("skip_in_check", fields)
        self.assertTrue(all(r["skip_in_check"] is True for r in rows))
        for cap in (-1, 65536, 3.5, True, "4144"):
            with self.assertRaisesRegex(ValueError, "score_drop_abs"):
                grid.check_settings({**settings, "score_drop_abs": cap})

    def test_skip_in_check_requires_boolean_and_streaming(self):
        settings = {**self.common, "arch": "SFNNv20_halfkahm2_ThreatFullSD_1536_16_64_k4k4", "skip_in_check": True}
        grid.check_settings(settings)
        grid.check_settings({**self.common, "skip_in_check": False})
        for extra in ({"skip_in_check": 1}, {"teacher_shuffle_buffer_sbs": 1}, {"teacher_memory_cache_sbs": 1}):
            with self.assertRaises(ValueError):
                grid.check_settings({**settings, **extra})

    def test_threat_options_validate_width_and_architecture(self):
        arch = "SFNNv20_halfkahm2_CYF_ThreatFull_NEE_CYF_EK_1024_16_32_Progress8"
        base = {**self.common, "arch": arch, "sfnn_threat_width": 256, "sfnn_threat_factorizer": True}
        grid.check_settings(base)
        for width in (0, 3, 1026, True):
            with self.assertRaises(ValueError):
                grid.check_settings({**base, "sfnn_threat_width": width})
        with self.assertRaises(ValueError):
            grid.check_settings({**base, "arch": self.common["arch"]})
        k4 = {**base, "arch": "SFNNv20_halfkahm2_CYF_ThreatFull_NEE_CYF_EK_1536_16_64_k4k4", "sfnn_threat_width": 512}
        grid.check_settings(k4)
        for shape in (base, k4):
            for suffix in ("", "SD"):
                grid.check_settings({**shape, "arch": shape["arch"].replace("_CYF_ThreatFull_NEE_CYF_EK", "_ThreatFull" + suffix)})
            with self.assertRaises(ValueError):
                grid.check_settings({**shape, "arch": shape["arch"].replace("_NEE", "_NEE_SymDedup")})
        with self.assertRaises(ValueError):
            grid.check_settings({**k4, "sfnn_threat_width": 1538})

    def test_resume_shortens_unfinished_epoch_budget_and_retains_original_settings(self):
        argv, old = self.saved_scale_grid()
        for trial in old["trials"]:
            directory = grid.trial_dir(self.output, trial)
            trial["settings"]["max_epochs"] = 100
            grid.atomic_json(directory / "bulletou-settings.json", trial["settings"])
            grid.atomic_json(directory / "grid-state.json", {"status": "interrupted"})
        grid.atomic_json(self.output / grid.MANIFEST, old)
        originals = {p: p.read_bytes() for t in old["trials"]
                     for p in grid.trial_dir(self.output, t).rglob("*") if p.is_file()}

        def resumed(command, directory, cwd, trial_id):
            self.assertIn("--resume", command)
            self.assertEqual(grid.read_json(Path(command[2]))["max_epochs"], 3)
            self.summary(directory, [self.metrics(epoch=1), self.metrics(epoch=2, checkpoint="0002"),
                                     self.metrics(epoch=3)])
            return 0, 1.0

        with patch.object(grid, "preflight_exe"), patch.object(grid, "run_child", side_effect=resumed) as child, redirect_stdout(io.StringIO()):
            self.assertEqual(grid.main([*argv, "--resume", "--epochs", "3"]), 0)
        self.assertEqual(child.call_count, 3)
        merged = grid.read_json(self.output / grid.MANIFEST)
        for trial in merged["trials"]:
            self.assertEqual(trial["settings"]["max_epochs"], 3)
            self.assertEqual(trial["initial_settings"]["max_epochs"], 100)
            self.assertEqual(trial["epoch_settings"]["2"]["settings"]["max_epochs"], 100)
        for path, original in originals.items():
            if path.name not in ("summary-learn.csv", "grid-state.json"):
                self.assertEqual(path.read_bytes(), original)
        with patch.object(grid, "preflight_exe"), patch.object(grid, "run_child") as child, redirect_stdout(io.StringIO()):
            self.assertEqual(grid.main([*argv, "--resume", "--epochs", "3"]), 0)
        child.assert_not_called()

    def test_resume_shortened_completed_target_skips_training_and_preserves_files(self):
        argv, old = self.saved_scale_grid()
        before = {p: p.read_bytes() for t in old["trials"]
                  for p in grid.trial_dir(self.output, t).rglob("*") if p.is_file()}
        with patch.object(grid, "preflight_exe"), patch.object(grid, "run_child") as child, redirect_stdout(io.StringIO()):
            self.assertEqual(grid.main([*argv, "--resume", "--epochs", "1"]), 0)
        child.assert_not_called()
        self.assertEqual(before, {p: p.read_bytes() for p in before})

    def test_resume_factorizer_change_preserves_manifest_during_planning(self):
        argv, old = self.saved_scale_grid()
        before = (self.output / grid.MANIFEST).read_bytes()
        grid.atomic_json(self.settings_path, {**self.common, "sfnn_ft_factorizer": False})
        requested = grid.make_plan(grid.parse_args([*argv, "--epochs", "7"]))
        merged, _ = grid.plan_resume(self.output, old, requested)
        self.assertTrue(all(t["settings"]["sfnn_ft_factorizer"] is False for t in merged["trials"]))
        self.assertEqual(before, (self.output / grid.MANIFEST).read_bytes())

    def test_resume_adds_future_teacher_schedule_to_existing_trial(self):
        self.common["arch"] = "SFNNv20_halfkahm2_1024_16_32_k3k3_progress8"
        grid.atomic_json(self.settings_path, self.common)
        argv, old = self.saved_scale_grid()
        teacher = {"epoch1": self.common["teacher"], "epoch9": "E:/new-teacher"}
        grid.atomic_json(self.settings_path, {**self.common, "teacher": teacher, "max_epochs": 10})
        requested = grid.make_plan(grid.parse_args([*argv, "--resume"]))
        merged, selected = grid.plan_resume(self.output, old, requested)
        self.assertEqual(selected, {1, 2, 3})
        for before, after in zip(old["trials"], merged["trials"]):
            self.assertEqual(grid.trial_dir(self.output, before), grid.trial_dir(self.output, after))
            self.assertEqual(after["settings"]["teacher"], teacher)
            self.assertEqual(after["epoch_settings"]["1"]["settings"]["teacher"], self.common["teacher"])

    def test_resume_adds_future_parallel_teacher_to_existing_trial(self):
        self.common["arch"] = "SFNNv20_halfkahm2_1024_16_32_k3k3_progress8"
        grid.atomic_json(self.settings_path, self.common)
        argv, old = self.saved_scale_grid()
        paths = ["D:/part 1", "C:/part2"]
        teacher = {"epoch1": self.common["teacher"], "epoch9": paths}
        grid.atomic_json(self.settings_path, {**self.common, "teacher": teacher, "max_epochs": 10})
        requested = grid.make_plan(grid.parse_args([*argv, "--resume"]))
        merged, selected = grid.plan_resume(self.output, old, requested)
        self.assertEqual(selected, {1, 2, 3})
        for trial in merged["trials"]:
            self.assertEqual(trial["settings"]["teacher"], teacher)
            self.assertEqual(grid.resolve_epoch_settings(trial["settings"], 9)["teacher"], paths)
        grid.atomic_json(self.settings_path, {**self.common, "teacher": paths})
        plan = grid.make_plan(grid.parse_args(argv))
        self.assertEqual(plan["trials"][0]["settings"]["teacher"], paths)

    def test_resume_adds_ft_grad_schedule_to_existing_trial(self):
        self.common.update({"arch": "SFNNv20_halfkahm2_CYF_ThreatFull_NEE_CYF_EK_1536_16_64_k4k4",
                            "sfnn_threat_width": 512, "sfnn_threat_factorizer": True})
        grid.atomic_json(self.settings_path, self.common)
        argv, old = self.saved_scale_grid()
        schedule = {"epoch1": 1.0, "epoch3": 0.5}
        grid.atomic_json(self.settings_path, {**self.common, "ft_grad_keep": schedule})
        requested = grid.make_plan(grid.parse_args([*argv, "--resume"]))
        merged, selected = grid.plan_resume(self.output, old, requested)
        self.assertEqual(selected, {1, 2, 3})
        for before, after in zip(old["trials"], merged["trials"]):
            self.assertEqual(grid.trial_dir(self.output, before), grid.trial_dir(self.output, after))
            self.assertEqual(after["settings"]["ft_grad_keep"], schedule)

    def test_resume_common_changes_preserve_historical_epochs_and_original_launch(self):
        argv, old = self.saved_scale_grid()
        directory = grid.trial_dir(self.output, old["trials"][0])
        original = (directory / "bulletou-settings.json").read_bytes()
        grid.atomic_json(self.settings_path, {
            **self.common, "lr": 0.0003, "batches_per_update": 4,
            "superbatches": 8, "save_rate": 0, "validation_rate": 1, "max_epochs": 3,
        })
        requested = [*argv[:-3], "600", "--resume"]
        seen = []
        def child(command, path, cwd, trial_id):
            self.assertEqual(trial_id, 1)
            self.assertIn("--resume", command)
            settings = grid.read_json(Path(command[2]))
            self.assertEqual(settings["lr"], 0.0003)
            self.assertEqual(settings["batches_per_update"], 4)
            self.assertEqual(settings["superbatches"], 8)
            self.assertEqual(settings["wrm_target_scaling"], 600)
            self.summary(path, [*grid.log_rows(path), self.metrics(epoch=3, sb=8)])
            seen.append(trial_id)
            return 0, 1
        with patch.object(grid, "preflight_exe"), patch.object(grid, "run_child", side_effect=child), redirect_stdout(io.StringIO()) as out:
            self.assertEqual(grid.main(requested), 0)
            self.assertEqual(grid.main(requested), 0)
        self.assertEqual(seen, [1])
        self.assertIn("[SETTINGS CHANGED]", out.getvalue())
        self.assertEqual((directory / "bulletou-settings.json").read_bytes(), original)
        rows = [r for r in self.csv_rows(self.output / "grid_summary.csv") if r["trial"] == "1"]
        self.assertEqual([r["lr"] for r in rows], ["0.001", "0.001", "0.0003"])
        self.assertEqual([r["superbatches"] for r in rows], ["4", "4", "8"])
        self.assertEqual([r["batches_per_update"] for r in rows], ["", "", "4"])
        self.assertTrue(all(r["status"] == "done" for r in rows))
        history = grid.read_json(directory / "grid-settings-history.json")["launches"]
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["settings"]["lr"], 0.0003)
        self.assertEqual(history[0]["log_last_point_before_launch"], {"epoch": 2, "superbatch": 4})

    def test_new_grid_condition_uses_new_common_settings_without_altering_old_results(self):
        argv, old = self.saved_scale_grid()
        grid.atomic_json(self.settings_path, {**self.common, "lr": 0.0003})
        req = grid.make_plan(grid.parse_args([*argv[:-3], "2400", "--resume"]))
        merged, selected = grid.plan_resume(self.output, old, req)
        self.assertEqual(selected, {4})
        self.assertEqual(merged["trials"][0]["settings"]["lr"], 0.0003)
        self.assertEqual(merged["trials"][1:], old["trials"])

    def test_changed_settings_become_columns_with_historical_values(self):
        argv, old = self.saved_scale_grid()
        grid.atomic_json(self.settings_path, {**self.common, "sfnn_qat": True, "max_epochs": 3})
        requested = grid.make_plan(grid.parse_args([*argv, "--resume"]))
        merged, _ = grid.plan_resume(self.output, old, requested)
        trial = merged["trials"][0]
        directory = grid.trial_dir(self.output, trial)
        self.summary(directory, [*grid.log_rows(directory), self.metrics(epoch=3)])
        fields, rows = grid.summarize(self.output, merged)
        rows = [r for r in rows if r["trial"] == trial["id"]]
        self.assertEqual(fields.count("sfnn_qat"), 1)
        self.assertEqual([r["sfnn_qat"] for r in rows], ["", "", True])
        self.assertEqual([r["max_epochs"] for r in rows], [2, 2, 3])
        self.assertEqual(fields[-1], "checkpoint")
        # Removing the option retains its column and past explicit value.
        grid.atomic_json(self.settings_path, {**self.common, "max_epochs": 4})
        requested = grid.make_plan(grid.parse_args([*argv, "--resume"]))
        newer, _ = grid.plan_resume(self.output, merged, requested)
        fields, rows = grid.summarize(self.output, newer)
        rows = [r for r in rows if r["trial"] == trial["id"]]
        self.assertIn("sfnn_qat", fields)
        self.assertEqual([r["sfnn_qat"] for r in rows], ["", "", True, ""])

    def test_changed_column_survives_reverting_before_any_epoch_completes(self):
        old = self.plan()
        grid.atomic_json(self.settings_path, {**self.common, "sfnn_qat": True})
        merged, _ = grid.plan_resume(self.output, old, self.plan())
        grid.atomic_json(self.settings_path, self.common)
        reverted, _ = grid.plan_resume(self.output, merged, self.plan())
        self.assertIn("sfnn_qat", reverted["changed_setting_columns"])
        fields, rows = grid.summarize(self.output, reverted)
        self.assertIn("sfnn_qat", fields)
        self.assertTrue(all(row["sfnn_qat"] == "" for row in rows))

    def test_older_manifest_changes_are_discovered_for_summary_only(self):
        plan = self.plan()
        trial = plan["trials"][0]
        trial["initial_settings"] = {**trial["settings"], "sfnn_qat": False}
        trial["settings"]["sfnn_qat"] = True
        fields, _ = grid.summarize(self.output, plan)
        self.assertIn("sfnn_qat", fields)

    def test_common_changes_without_checkpoint_restart_with_new_launch_settings(self):
        def interrupted(command, directory, cwd, trial_id):
            self.summary(directory, [self.metrics(sb=2)])
            raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            self.run_grid(child=interrupted)
        grid.atomic_json(self.settings_path, {**self.common, "batches_per_update": 4})
        def restarted(command, directory, cwd, trial_id):
            self.assertNotIn("--resume", command)
            settings = grid.read_json(Path(command[2]))
            self.assertEqual(settings["batches_per_update"], 4)
            self.assertEqual(grid.log_rows(directory), [])
            return self.fake_run(command, directory, cwd, trial_id)
        code, calls = self.run_grid(["--resume"], restarted)
        self.assertEqual((code, calls.call_count), (0, 2))
        plan = grid.read_json(self.output / grid.MANIFEST)
        self.assertEqual(plan["trials"][0]["initial_settings"]["batches_per_update"], 4)
        self.assertNotIn("epoch_settings", plan["trials"][0])
        archives = list((self.output / "interrupted-runs").iterdir())
        self.assertEqual(len(archives), 1)
        self.assertNotIn("batches_per_update", grid.read_json(archives[0] / "bulletou-settings.json"))

    def test_grid_axis_overrides_json_and_retains_trial_identity(self):
        self.run_grid()
        old = grid.read_json(self.output / grid.MANIFEST)
        grid.atomic_json(self.settings_path, {**self.common, "lr": 0.02, "validation_rate": 1})
        req = self.plan(["--resume"])
        merged, selected = grid.plan_resume(self.output, old, req)
        self.assertEqual([t["settings"]["lr"] for t in merged["trials"]], [0.0001, 0.0002])
        self.assertEqual([t["name"] for t in merged["trials"]], [t["name"] for t in old["trials"]])
        self.assertEqual(selected, {1, 2})

    def test_rollback_recomputed_epoch_does_not_reuse_old_settings(self):
        argv, old = self.saved_scale_grid()
        grid.atomic_json(self.settings_path, {**self.common, "lr": 0.0003})
        req = grid.make_plan(grid.parse_args([*argv, "--resume", "--epochs", "3"]))
        merged, _ = grid.plan_resume(self.output, old, req)
        trial = merged["trials"][0]
        directory = grid.trial_dir(self.output, trial)
        rows = grid.log_rows(directory)
        rows[-1]["test_value_loss"] = "0.11"
        self.summary(directory, rows)
        result = [r for r in grid.summarize(self.output, merged)[1] if r["trial"] == 1]
        self.assertEqual(result[0]["lr"], 0.001)
        self.assertEqual(result[1]["lr"], 0.0003)

    def test_extension_dry_run_and_lock_failure_do_not_write(self):
        argv, old = self.saved_scale_grid()
        before = (self.output / grid.MANIFEST).read_bytes()
        grid.atomic_json(self.settings_path, {**self.common, "lr": 0.0003, "batches_per_update": 4})
        with patch.object(grid,"preflight_exe"), patch.object(grid,"run_child") as child, redirect_stdout(io.StringIO()):
            self.assertEqual(grid.main([*argv,"--resume","--epochs","7","--dry-run"]),0)
            with grid.grid_lock(self.output):
                with self.assertRaisesRegex(ValueError, "another grid"):
                    grid.main([*argv,"--resume","--epochs","7"])
            child.assert_not_called()
        self.assertEqual(before,(self.output / grid.MANIFEST).read_bytes())

    def test_extension_resume_after_interrupt_keeps_new_target(self):
        argv, old = self.saved_scale_grid()
        requested=[*argv[:-3],"600","--resume","--epochs","7"]
        def interrupted(command,directory,cwd,trial_id):
            self.checkpoint(directory,"0003")
            self.summary(directory,[*grid.log_rows(directory),self.metrics(epoch=3,checkpoint="0003")])
            raise KeyboardInterrupt
        with patch.object(grid,"preflight_exe"), patch.object(grid,"run_child",side_effect=interrupted), redirect_stdout(io.StringIO()):
            with self.assertRaises(KeyboardInterrupt):
                grid.main(requested)
        def resumed(command,directory,cwd,trial_id):
            self.assertIn("--resume",command)
            self.assertEqual(grid.log_rows(directory)[-1]["epoch"],"3")
            self.assertEqual(grid.read_json(Path(command[2]))["max_epochs"],7)
            self.summary(directory,[*grid.log_rows(directory),*[self.metrics(epoch=e) for e in range(4,8)]])
            return 0,1.0
        with patch.object(grid,"preflight_exe"), patch.object(grid,"run_child",side_effect=resumed) as child, redirect_stdout(io.StringIO()):
            self.assertEqual(grid.main(requested),0)
            self.assertEqual(child.call_count,1)


if __name__ == "__main__":
    unittest.main()
