import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import grid_search


class FtCheckpointResumeTests(unittest.TestCase):
    def test_resume_does_not_repeat_radam_momentum_transfer(self):
        settings = {"optimizer": "tatara-sgd", "initial_state": "source.bin",
                    "initial_dataloader_pos": "position.txt", "transfer_radam_momentum": True}
        self.assertEqual(grid_search.resume_settings(settings), {"optimizer": "tatara-sgd"})

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def checkpoint(self, epoch, sb, factorizer, *, total=100):
        directory = self.root / f"{epoch:04}-{sb:04}sb"
        directory.mkdir()
        (directory / "state.bin").write_bytes(b"state")
        (directory / "dataloader_pos.txt").write_text("12,0\n")
        (directory / "learn.log").write_text(
            "eval,epoch,superbatch,curr_batch,test_value_accuracy,test_value_loss,quantized_value_accuracy,quantized_value_loss,lr_start,lr_end,lambda,positions,teacher\n"
            f"SFNN,{epoch},{sb},1,-,-,-,-,0,0,1,1,teacher\n")
        (directory / "epoch_superbatches.txt").write_text(str(total))
        (directory / "bulletou-settings.json").write_text(json.dumps({
            "superbatches": total, "sfnn_ft_factorizer": factorizer,
        }))
        return directory

    def settings(self, factorizer):
        return {"superbatches": 100, "sfnn_ft_factorizer": factorizer}

    def test_change_after_checkpoint_keeps_on_and_allows_fold_off(self):
        self.checkpoint(4, 100, {"epoch1": True, "epoch5": False})
        self.assertTrue(grid_search.ft_factorizer_schedule_compatible(
            self.root, self.settings({"epoch1": True})))
        self.assertTrue(grid_search.ft_factorizer_schedule_compatible(
            self.root, self.settings({"epoch1": True, "epoch5": False})))

    def test_off_checkpoint_cannot_resume_with_factorizer_on(self):
        self.checkpoint(4, 100, True)
        self.checkpoint(5, 100, {"epoch1": True, "epoch5": False})
        self.assertFalse(grid_search.ft_factorizer_schedule_compatible(
            self.root, self.settings({"epoch1": True})))

    def test_mid_epoch_uses_current_epoch_and_missing_metadata_fails_closed(self):
        d = self.checkpoint(4, 50, True)
        self.assertTrue(grid_search.ft_factorizer_schedule_compatible(
            self.root, self.settings({"epoch1": True, "epoch5": False})))
        (d / "bulletou-settings.json").unlink()
        self.assertFalse(grid_search.ft_factorizer_schedule_compatible(
            self.root, self.settings({"epoch1": True})))

    def test_summary_is_backed_up_only_when_rolling_back(self):
        self.checkpoint(4, 100, True)
        summary = self.root / grid_search.SUMMARY_CSV_NAME
        original = b"eval,epoch,superbatch\na,4,100\na,5,1\n"
        summary.write_bytes(original)
        backup = grid_search.backup_summary_before_rollback(self.root)
        self.assertIsNotNone(backup)
        self.assertEqual(backup.read_bytes(), original)
        self.assertEqual(summary.read_bytes(), original)
        summary.write_bytes(b"eval,epoch,superbatch\na,4,100\n")
        self.assertIsNone(grid_search.backup_summary_before_rollback(self.root))

    def test_latest_checkpoint_uses_maximum_logged_position(self):
        later = self.checkpoint(5, 10, True)
        with (later / "learn.log").open("a") as f:
            f.write("SFNN,4,100,1,-,-,-,-,0,0,1,1,teacher\n")
        legacy = self.root / "0042"
        legacy.mkdir()
        (legacy / "state.bin").write_bytes(b"state")
        (legacy / "dataloader_pos.txt").write_text("12,0\n")
        (legacy / "learn.log").write_text(
            "eval,epoch,superbatch,curr_batch,test_value_accuracy,test_value_loss,quantized_value_accuracy,quantized_value_loss,lr_start,lr_end,lambda,positions,teacher\n"
            "SFNN,5,5,1,-,-,-,-,0,0,1,1,teacher\n"
            "SFNN,3,1,1,-,-,-,-,0,0,1,1,teacher\n")
        self.assertEqual(grid_search.latest_resume_checkpoint(self.root), (later, (5, 10)))
        (later / "nn-export-pending-or-invalid.txt").write_text("pending")
        self.assertEqual(grid_search.latest_resume_checkpoint(self.root), (legacy, (5, 5)))


if __name__ == "__main__":
    unittest.main()
