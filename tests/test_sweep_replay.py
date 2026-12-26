"""Check that held-out selection and manuscript comparison stay independent."""

import copy
import unittest

from downstream import heldout_selection as h
from tests.test_heldout_selection import sweep


def depth():
    digest = "e" * 64
    trials = []
    for lr, error, val in (
        (0.001, 0.9, 0.55),
        (0.01, 0.7, 0.8337158659704773),
        (0.1, 0.7, 0.45),
    ):
        history = [
            {"epoch": i, "heldout": error, "validation": val, "lr": lr}
            for i in range(1, 41)
        ]
        trials.append(
            {
                "lr": lr,
                "epoch": 40,
                "history": history,
                "heldout": error,
                "validation": val,
            }
        )
    for rate in (0.0001, 1, 10):
        trial = copy.deepcopy(trials[0])
        trial["lr"] = rate
        for row in trial["history"]:
            row["lr"] = rate
        trials.append(trial)
    return {
        "model": "mage",
        "task": "nyuv2",
        "seed": 0,
        "smoke": False,
        "protocol": "heldout_lr_v1",
        "status": "COMPLETED_VALID",
        "metric": "RMSE_m",
        "epochs": 40,
        "grid": [t["lr"] for t in trials],
        "selected_lr": 0.01,
        "interior": True,
        "reported_value": trials[1]["validation"],
        "final_epoch_value": trials[1]["validation"],
        "heldout_ids_sha256": digest,
        "split_sizes": {
            "train": 715,
            "raw_train": 795,
            "heldout": 80,
            "validation": 654,
            "raw_validation": 654,
            "heldout_ids_sha256": digest,
        },
        "per_lr": trials,
    }


class Replay(unittest.TestCase):
    def setUp(self):
        self.assertTrue(hasattr(h, "replay"))

    def test_table(self):
        rows = h.references()
        self.assertEqual(len(rows), 47)
        self.assertEqual(rows["mage", "ssv2"]["rate"], 1000)
        self.assertEqual(rows["croco", "ssv2"]["display"], "11.68")
        self.assertEqual(sum(r["rule"] == "count" for r in rows.values()), 19)
        self.assertEqual(sum(r["rule"] == "minimum" for r in rows.values()), 9)

    def test_depth(self):
        d = depth()
        result = h.replay(d)
        self.assertEqual(result["selected_lr"], 0.01)
        self.assertTrue(result["matches"])
        d["per_lr"][1]["history"][-1]["validation"] = d["per_lr"][1]["validation"] = d[
            "reported_value"
        ] = d["final_epoch_value"] = 0.8338
        result = h.replay(d)
        self.assertFalse(result["matches"])
        self.assertTrue(result["display_matches"])

    def test_inconsistent(self):
        for change in (
            lambda d: d.update(selected_lr=0.1),
            lambda d: d.update(grid=[0.001, 0.01, 0.01]),
            lambda d: d.update(heldout_ids_sha256="f" * 64),
            lambda d: d.update(interior=False),
            lambda d: d.update(metric="top1"),
            lambda d: d["split_sizes"].update(validation=655),
            lambda d: d["per_lr"][0]["history"].pop(),
            lambda d: d["per_lr"][0]["history"][0].update(epoch=2),
            lambda d: d["per_lr"][0]["history"][0].update(heldout=float("nan")),
            lambda d: d["per_lr"][0]["history"][-1].update(validation=0.7),
            lambda d: d["per_lr"][0].update(diverged=True),
            lambda d: d.update(next_larger={"lr": 0.1, "outcome": "worse"}),
            lambda d: d.update(seed=True),
        ):
            d = depth()
            change(d)
            with self.subTest(change=change), self.assertRaises(ValueError):
                h.replay(d)

    def test_maximum(self):
        d = depth()
        d.update(task="ade20k", metric="mIoU")
        d["split_sizes"].update(
            train=19200,
            raw_train=20210,
            heldout=1010,
            validation=2000,
            raw_validation=2000,
        )
        d["grid"] = [0.1, 1, 10, 0.01, 100]
        d["per_lr"].pop()
        for t, lr in zip(d["per_lr"], d["grid"]):
            t["lr"] = lr
            for row in t["history"]:
                row["lr"] = lr
        d["selected_lr"] = 1
        t = d["per_lr"][1]
        t["history"][-1]["heldout"] = t["heldout"] = 32
        self.assertEqual(h.replay(d)["selected_lr"], 1)
        self.assertFalse(h.replay(d)["matches"])

    def test_cached(self):
        d = sweep()
        self.assertEqual(h.replay(d)["value"], h.audit_selection(d)["validation_top1"])
        with self.assertRaises(ValueError):
            h.replay(dict(d, model="unknown"))

    def test_percentage(self):
        model = next(
            m for (m, t), row in h.references().items() if row["rule"] == "percentage"
        )
        d = sweep("croco", "imagenet1k", 0)
        grid = [0.01, 0.03, 0.1, 0.3, 1, 3, 10]
        d.update(model=model, grid=grid, per_lr={}, selected_lr=10, interior=False)
        for i, lr in enumerate(grid):
            score = 20 + i / 100000
            d["per_lr"][str(lr)] = {
                "heldout_history": [score] * 100,
                "val_history": [37.98399865627289] * 100,
                "heldout_final": score,
                "val_final": 37.98399865627289,
            }
        d["reported_val_final_top1"] = d["final_epoch_value"] = 37.98399865627289
        self.assertTrue(h.replay(d)["matches"])
        d["per_lr"]["3"]["heldout_history"].pop()
        with self.assertRaises(ValueError):
            h.replay(d)

    def test_incomplete_adopted_grid(self):
        d = depth()
        d["grid"].pop()
        d["per_lr"].pop()
        with self.assertRaises(ValueError):
            h.replay(d)

    def test_diverged(self):
        d = depth()
        d["per_lr"][2] = {
            "lr": 0.1,
            "diverged": True,
            "diverged_epoch": 1,
            "diverged_step": 0,
            "heldout": None,
            "validation": None,
        }
        d["next_larger"] = {"lr": 0.1, "outcome": "diverged"}
        self.assertTrue(h.replay(d)["matches"])
        d["next_larger"]["outcome"] = "tied"
        with self.assertRaises(ValueError):
            h.replay(d)


class Precision(unittest.TestCase):
    def test_reciprocal(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("requires numpy")
        from downstream.checkpoint_controls import compression

        def panel(r):
            return np.array(
                [[[1.0, 0], [1.0, 0], [1 - r, (1 - (1 - r) ** 2) ** 0.5]]] * 2
            )

        stats = compression(panel(1), panel(0.00406848884))
        self.assertIn("rounded_before_inversion", stats)
        self.assertEqual(stats["rounded_before_inversion"], 240)
        self.assertEqual(round(stats["inverse_median_change"], -1), 250)
        self.assertIsNone(compression(panel(0), panel(1))["rounded_before_inversion"])


class Batch(unittest.TestCase):
    def test_command(self):
        import json
        import subprocess
        import sys
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            path.write_text(json.dumps(depth()))
            cmd = [sys.executable, "-m", "downstream.heldout_selection", str(path)]

            def run(*extra):
                return subprocess.run(
                    [*cmd, *extra], capture_output=True, text=True, check=False
                )

            ok = run()
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertIn("unverified", ok.stdout)
            summary = json.loads(ok.stdout)
            self.assertEqual(len(summary["unverified"]), 46)
            self.assertEqual(summary["trials"], 6)
            self.assertEqual(summary["matched"], 1)
            self.assertNotEqual(run(str(path)).returncode, 0)
            path.write_text(json.dumps(sweep()).replace("11.684223272775716", "11.6"))
            mismatch = run()
            self.assertEqual(mismatch.returncode, 1)
            self.assertEqual(json.loads(mismatch.stdout)["matched"], 0)
            self.assertFalse(
                json.loads(mismatch.stdout)["results"][0]["display_matches"]
            )


class Evidence(unittest.TestCase):
    def test_metadata(self):
        for case in (
            {"metric": "RMSE_m"},
            {"next_larger": {"lr": 8, "outcome": "worse"}},
            {"selected_lr_float_rule": 999},
            {"heldout_ids_sha256": "b" * 64},
        ):
            with self.subTest(case=case), self.assertRaises(ValueError):
                h.replay(dict(sweep(), **case))
        for case in (
            {"code_provenance": {"protocol": "other"}},
            {"selected_lr": 0.01, "seed": False},
        ):
            with self.subTest(case=case), self.assertRaises(ValueError):
                h.replay(dict(depth(), **case))

    def test_evaluation_ids(self):
        d = depth()
        d["split_sizes"]["evaluation_ids"] = list(range(654))
        self.assertTrue(h.replay(d)["matches"])
        d["split_sizes"]["evaluation_ids"][-1] = 0
        with self.assertRaises(ValueError):
            h.replay(d)

    def test_evidence(self):
        for change in (
            {"diverged_epoch": 1.25},
            {"diverged_step": True},
            {"diverged_phase": "train"},
            {"history": []},
            {"diverged_reason": "unverified"},
        ):
            t = {
                "lr": 0.001,
                "diverged": True,
                "diverged_epoch": 1,
                "diverged_step": 0,
                "heldout": None,
                "validation": None,
            }
            d = depth()
            d["per_lr"][0] = dict(t, **change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                h.replay(d)

    def test_float_rule(self):
        d = sweep()
        d["selected_lr_float_rule"] = 5
        d["next_larger"] = {"lr": 10, "outcome": "worse"}
        self.assertTrue(h.replay(d)["matches"])
        d["per_lr"]["10"]["heldout_final"] = d["per_lr"]["10"]["heldout_history"][
            -1
        ] = d["per_lr"]["5"]["heldout_final"] + 0.000001
        d["next_larger"]["outcome"] = "tied"
        with self.assertRaises(ValueError):
            h.replay(d)
        d["selected_lr_float_rule"] = 10
        self.assertTrue(h.replay(d)["matches"])


class FirstPass(unittest.TestCase):
    def test_repeat(self):
        d = sweep()
        old = copy.deepcopy(d)
        old.update(grid=d["grid"][:9], selected_lr=1, interior=False)
        old["per_lr"] = {k: t for k, t in old["per_lr"].items() if float(k) <= 1}
        old["final_epoch_value"] = 90
        old["reported_val_final_top1"] = 90
        pin = d["first_pass_check"]
        pin.update(
            atol=1e-6,
            per_lr=[{"lr": x, "heldout": 0.0, "validation": 0.0} for x in old["grid"]],
            largest_delta=0.0,
        )
        self.assertTrue(hasattr(h, "compare_passes"))
        self.assertEqual(h.compare_passes(old, d)["rates"], 9)
        for key, val in (
            ("seed", 4),
            ("model", "other"),
            ("selected_lr", 0.1),
            ("final_epoch_value", 89.0),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                h.compare_passes(dict(old, **{key: val}), d)
        trial = old["per_lr"]["1"]
        trial["val_history"][-1] = trial["val_final"] = old["final_epoch_value"] = old[
            "reported_val_final_top1"
        ] = 90 - 1e-8
        with self.assertRaises(ValueError):
            h.compare_passes(old, d)
        pin["per_lr"][-1]["validation"] = 90 - trial["val_final"]
        with self.assertRaises(ValueError):
            h.compare_passes(old, d)
        pin["largest_delta"] = 90 - trial["val_final"]
        self.assertGreater(h.compare_passes(old, d)["largest_delta"], 0.0)
        pin["per_lr"][-1]["validation"] *= -1
        with self.assertRaises(ValueError):
            h.compare_passes(old, d)
        trial["val_history"][-1] = trial["val_final"] = old["final_epoch_value"] = old[
            "reported_val_final_top1"
        ] = 89
        pin["per_lr"][-1]["validation"] = pin["largest_delta"] = 1.0
        with self.assertRaises(ValueError):
            h.compare_passes(old, d)

    def test_split_change(self):
        d = depth()
        old = copy.deepcopy(d)
        old["per_lr"] = old["per_lr"][:3] + old["per_lr"][4:5]
        old["grid"] = [t["lr"] for t in old["per_lr"]]
        old["selected_lr"] = 0.001
        for rec in (d, old):
            t = rec["per_lr"][0]
            t["heldout"] = t["history"][-1]["heldout"] = 0.6
            rec["selected_lr"] = 0.001
            rec["reported_value"] = rec["final_epoch_value"] = t["validation"]
            rec["checkpoint_sha256"] = "a" * 64
        old["interior"] = False
        d["first_pass_check"] = {
            "selected_lr": 0.001,
            "grid": old["grid"],
            "per_lr": [
                {"lr": x, "heldout": 0.0, "validation": 0.0} for x in old["grid"]
            ],
            "atol": 1e-6,
            "largest_delta": 0.0,
        }
        self.assertEqual(h.compare_passes(old, d)["rates"], 4)
        with self.assertRaises(ValueError):
            h.compare_passes(dict(old, checkpoint_sha256="b" * 64), d)
        old["heldout_ids_sha256"] = old["split_sizes"]["heldout_ids_sha256"] = "a" * 64
        with self.assertRaises(ValueError):
            h.compare_passes(old, d)
