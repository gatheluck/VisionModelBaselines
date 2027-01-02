"""Check the v68 Table 49 grouping separately from the embedding fit."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "requires NumPy")
class EpochTrials(unittest.TestCase):
    def setUp(self):
        # Method 0 loses one checkpoint to method 1 at the same epoch.
        self.x = np.repeat(np.eye(24, 128)[:, None], 3, axis=1)
        self.x[0, 0] = self.x[1, 0]
        self.x[0, 0, 24] = 0.1
        self.y = np.arange(24)

    def test_individual_neighbours_are_available(self):
        from downstream import weight_space

        self.assertTrue(callable(getattr(weight_space, "nearest_checkpoints", None)))
        nearest = weight_space.nearest_checkpoints(self.x)
        self.assertEqual(nearest[0], 3)
        self.assertFalse(np.any(nearest == np.arange(72)))

    def test_split_after_global_nearest_search(self):
        from downstream.v68_epochs import measure

        row = measure(self.x, self.y)
        self.assertEqual(row["stronger"], 36)
        self.assertEqual(row["weaker"], 35)
        self.assertEqual(row["exceptions"], [["BYOL", 100, "Barlow Twins", 100]])
        self.assertEqual(row["same_epoch"], 1 / 72)
        self.assertEqual(row["own_run"], 71 / 72)
        other = measure(self.x, -self.y)
        self.assertEqual((other["stronger"], other["weaker"]), (35, 36))
        with self.assertRaises(ValueError):
            measure(self.x, np.zeros(24))

    def test_cli_refits_and_reports_mismatches(self):
        from downstream.v68_theta import METHODS

        with tempfile.TemporaryDirectory() as d:
            data = Path(d) / "weights_energy"
            data.mkdir()
            scores = Path(d) / "weights_ridge"
            scores.mkdir()
            (scores / "scores_300.tsv").write_text(
                "method\tImageNet-1K\tADE20K\tNYUv2\tSSv2\n"
                + "".join(f"{m}\t{i}\t1\t2\t3\n" for i, m in enumerate(METHODS))
            )
            for size in ("200m", "1b", "3b"):
                for form in ("stored", "equalized"):
                    x = (
                        self.x
                        if form == "stored"
                        else np.tile(np.eye(3, 128), (24, 1, 1))
                    )
                    (data / f"theta_{size}_{form}.tsv").write_text(
                        "method\tepochs"
                        + "".join(f"\tz{i}" for i in range(128))
                        + "\n"
                        + "".join(
                            f"{m}\t{e}\t" + "\t".join(map(str, x[i, j])) + "\n"
                            for i, m in enumerate(METHODS)
                            for j, e in enumerate((100, 200, 300))
                        )
                    )
            run = subprocess.run(
                [sys.executable, "-m", "downstream.v68_epochs", d],
                capture_output=True,
                text=True,
            )
            self.assertTrue(run.stdout, run.stderr)
            self.assertEqual(run.returncode, 1)
            report = json.loads(run.stdout)
            self.assertEqual(len(report), 6)
            self.assertEqual(report["1B / equalized"]["values"]["accuracy"], 1)
            self.assertEqual(report["200M / stored"]["values"]["weaker"], 35)
            self.assertEqual(
                report["1B / stored"]["mismatches"]["mean_epochs"],
                ["112.7", "210.5", "274.6"],
            )
            self.assertEqual(
                report["3B / equalized"]["mismatches"]["exceptions"],
                [["Jigsaw Puzzles", 100, "Context Encoder", 100]],
            )

            for size, expected in [("200M", "13"), ("1B", "240"), ("3B", "260")]:
                compared = report[f"{size} / equalized"]
                self.assertEqual(compared["mismatches"].get("distance_ratio"), expected)
                self.assertAlmostEqual(compared["values"]["distance_ratio"], 0)

            for size, before, after, far in [
                ("200M", "33", "6.4", "10.3"),
                ("1B", "85", "4.0", "22.3"),
                ("3B", "101", "5.6", "13.7"),
            ]:
                before_row = report[f"{size} / stored"]
                after_row = report[f"{size} / equalized"]
                self.assertEqual(before_row["mismatches"].get("spread"), before)
                self.assertEqual(after_row["mismatches"]["spread"], after)
                self.assertEqual(after_row["mismatches"]["nearest_ratio"], far)
                self.assertEqual(before_row["values"]["spread"], 0)
                self.assertEqual(after_row["values"]["spread"], 100)
                self.assertEqual(after_row["values"]["nearest_ratio"], 0)

    def test_distance_to_nearest_other_excludes_self(self):
        from downstream.v68_epochs import separation

        # Private coordinate pairs for each method, with angles 0, 30, 90 degrees.
        x = np.zeros((24, 3, 128))
        for i in range(24):
            x[i, :, 2 * i : 2 * i + 2] = [[1, 0], [np.sqrt(3), 1], [0, 3]]
        metrics = separation(x, equalized=True)
        self.assertAlmostEqual(metrics["spread"], 50.0)
        duplicate = x.copy()
        duplicate[0, 1] = duplicate[0, 0]
        with self.assertRaisesRegex(ValueError, "own-run"):
            separation(duplicate, equalized=True)
        self.assertAlmostEqual(metrics["nearest_ratio"], 1 / (1 - np.sqrt(3) / 2))
        with self.assertRaisesRegex(ValueError, "between runs"):
            separation(np.ones_like(x), equalized=True)

    def test_ratio_of_medians_uses_normalized_endpoints(self):
        from downstream.v68_epochs import endpoint_distance, distance_ratio

        def panel(distances):
            x = np.tile(np.eye(3, 128), (24, 1, 1))
            x[:, 0, 0] = 11
            x[:, 2, 0] = 3 * (1 - distances)
            x[:, 2, 2] = 3 * np.sqrt(1 - (1 - distances) ** 2)
            return x

        original = endpoint_distance(panel(np.repeat([0.1, 0.3, 1.8], 8)))
        equalized = endpoint_distance(panel(np.repeat([0.001, 0.01, 0.006], 8)))
        self.assertAlmostEqual(original, 0.3)
        self.assertAlmostEqual(equalized, 0.006)
        # Median of paired ratios would be 100.
        self.assertAlmostEqual(distance_ratio(original, equalized), 50)
        with self.assertRaisesRegex(ValueError, "finite"):
            endpoint_distance(np.zeros_like(self.x))
        with self.assertRaises(ValueError):
            distance_ratio(original, 0)

    def test_reported_distance_precision(self):
        from downstream.v68_epochs import format_ratio

        for value, expected in [
            (13.3825313, "13"),
            (243.5625024, "240"),
            (264.6524868, "260"),
            (245.01, "250"),
        ]:
            self.assertEqual(format_ratio(value), expected)

    def test_precision_and_exception(self):
        from downstream.v68_epochs import differences

        row = dict(
            same_epoch=1 / 72,
            own_run=71 / 72,
            accuracy=24 / 72,
            mean_epochs=[206.01, 202.449, 208.1],
            stronger=36,
            weaker=35,
            exceptions=[["Jigsaw Puzzles", 100, "Context Encoder", 100]],
        )
        self.assertEqual(differences("3B", "equalized", row), {})
        row.update(
            own_run=70 / 72,
            stronger=35,
            mean_epochs=[206, 202.46, 208.1],
            exceptions=[],
        )
        self.assertEqual(
            set(differences("3B", "equalized", row)),
            {"own_run", "stronger", "mean_epochs", "exceptions"},
        )
