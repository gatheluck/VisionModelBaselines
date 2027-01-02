"""Replicate held-family effects and seed-level fine-tuning comparisons."""

import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from downstream import finetune_trials as ft


class FineTuning(unittest.TestCase):
    def test_report_table_and_paired_arms(self):
        run = subprocess.run(
            [sys.executable, "-m", "downstream.finetune_trials", "--revision", "v68"],
            check=True,
            text=True,
            capture_output=True,
        )
        data = json.loads(run.stdout)
        self.assertIn("table54", data)
        self.assertEqual(data["mismatches"], {})
        self.assertEqual(len(data["table54"]), 6)
        self.assertEqual(data["table54"]["DINO"]["resid0.25"], "86.09")
        self.assertEqual(data["controls"]["quarter"], "29.10")
        self.assertEqual(data["controls"]["base"], "73.68")
        self.assertEqual(data["controls"]["fifteen"], ["84.26", "85.25"])
        self.assertEqual(data["controls"]["SwAV"], ["39.24", "88.79"])
        self.assertEqual(data["controls"]["paired_reversals"], [["BYOL", "MoCo v3"]])
        self.assertEqual(data["controls"]["stored_minus_16"], [-0.2, False])

    def test_distinguish_the_only_reversed_pair_from_the_number_of_arm_pairs(self):
        controls = ft.v68_report()["controls"]
        self.assertEqual(controls.get("other_paired_reversals"), [])
        self.assertEqual(controls.get("stored_minus_16_signs"), [1, -1])

    def test_one_seed_cannot_reverse_both(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "finetune_trials.csv"
            source = (ft.DATA / path.name).read_text()
            self.assertEqual(source.count("table50,iBOT,resid0.25,0,5,0.0001,8868\n"), 1)
            path.write_text(source.replace("table50,iBOT,resid0.25,0,5,0.0001,8868\n", "table50,iBOT,resid0.25,0,5,0.0001,8700\n"))
            self.assertEqual(
                ft.v68_report(Path(d))["controls"]["paired_reversals"],
                [["BYOL", "MoCo v3"]],
            )

    def test_changed_table_entry(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "finetune_trials.csv"
            source = (ft.DATA / path.name).read_text()
            self.assertEqual(source.count("8879\n"), 1)
            path.write_text(source.replace("8879\n", "8800\n"))
            self.assertIn("SwAV / lngain", ft.v68_report(Path(d))["mismatches"])

    def test_changed_control_not_silently_accepted(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "finetune_trials.csv"
            source = (ft.DATA / path.name).read_text()
            self.assertEqual(source.count("2858\n"), 1)
            path.write_text(source.replace("2858\n", "2800\n"))
            self.assertIn("quarter", ft.v68_report(Path(d))["mismatches"])


@unittest.skipUnless(importlib.util.find_spec("numpy"), "needs NumPy")
class SizeControls(unittest.TestCase):
    def test_held_family_replay(self):
        from downstream.v68_plane import size_controls

        result = size_controls()
        for mode, task, base, value in [
            ("global", "ade20k", 0.679, 0.814),
            ("global", "nyuv2", 0.661, 0.750),
            ("local", "ade20k", 0.706, 0.860),
            ("local", "nyuv2", 0.722, 0.760),
        ]:
            row = result[mode][task]
            self.assertEqual(row["n"], 96)
            self.assertAlmostEqual(row["agreement"], base, places=3)
            self.assertAlmostEqual(row["parameters"], value, places=3)
        self.assertEqual(result["local"]["ssv2"]["n"], 95)
        for name, target in (
            ("supervised", -0.062),
            ("vssl", -0.204),
            ("both", -0.090),
        ):
            self.assertAlmostEqual(result["omit"][name], target, places=3)
        for mode, bound in [("global", 0.04342105), ("local", 0.06918976)]:
            self.assertAlmostEqual(result["max_rank_gain"][mode], bound, places=6)
        transformed = result["transforms"]
        self.assertAlmostEqual(
            transformed["scores"]["raw"]["ade20k"]["angle"], 56.86127, places=4
        )
        for name, rho in (
            ("center", 0.99455709),
            ("standard", 0.99151177),
            ("whiten", 0.95887466),
        ):
            self.assertAlmostEqual(transformed["rho"][name], rho, places=6)
        for name, bound in [
            ("global_x", 0.28095496),
            ("local_x", 0.27998664),
            ("global_xy", 0.08579761),
            ("local_xy", 0.08452067),
        ]:
            self.assertAlmostEqual(transformed["max_change"][name], bound, places=6)

    def test_missing_and_corrupt_observations(self):
        from downstream import v68_plane as plane

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for path in plane.DATA.glob("plane*.csv"):
                shutil.copy(path, root)
            meta = root / "plane_controls.csv"
            self.assertTrue(meta.exists())
            lines = meta.read_text().splitlines()
            for pos, value in [
                (0, "absent"),
                (1, "0"),
                (1, "1.2"),
                (2, "nan"),
                (3, "0.2"),
                (4, "-0.4"),
                (6, "nan"),
            ]:
                fields = lines[1].split(",")
                fields[pos] = value
                meta.write_text("\n".join([lines[0], ",".join(fields), *lines[2:]]))
                with self.assertRaisesRegex(
                    ValueError, "finite log" if pos in (2, 3) else "."
                ):
                    plane.size_controls(root)
