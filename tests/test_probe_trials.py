"""Check published averages against the individual probe measurements."""

import csv
from pathlib import Path
import shutil
import tempfile
import unittest

from downstream.arxiv54 import DATA, summary


class ProbeTrials(unittest.TestCase):
    def test_reference(self):
        observed = summary(DATA)
        self.assertEqual(observed.get("verified_probe_cells"), {"figure3": 50, "table30": 36})
        self.assertEqual(observed.get("probe_runs"), 195)

    def test_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for source in DATA.glob("*.csv"):
                shutil.copy(source, root)
            self.assertEqual(summary(root).get("probe_runs"), 195)
            for table, model, task, field, value in [
                ("probe_trials", "RAEv2", "COCO", "seed", "1"),
                ("probe_trials", "RAEv2", "NYUv2", "squared_error", "0"),
                ("probe_trials", "DINOv3-L", "NYUv2", "valid_pixels", "0"),
                ("probe_trials", "DINOv3-L", "NYUv2", "score", "0.705"),
                ("probe_trials", "DINOv3-L", "SSv2", "secondary", "0"),
                ("probe_trials", "SigLIP 2-G", "ADE20K", "method", "DPT"),
                ("probe_trials", "RAEv2", "ImageNet-1K", "score", "nan"),
                ("scaling", "DINOv3-B", "nyuv2_rmse", "std", "0.004"),
                ("scaling", "DINOv3-B", "imagenet_top1", "mean", "82.30"),
                ("unified", "RAEv2", "COCO", "mean", "23.20"),
                ("unified", "RAEv2", "NYUv2", "std", "0.001"),
            ]:
                with self.subTest(change=(table, model, task, field)):
                    path = root / (table + ".csv")
                    with path.open(encoding="utf-8") as stream:
                        rows = list(csv.DictReader(stream))
                    row = next(r for r in rows if r["model"] == model and
                               r.get("task", r.get("metric")) == task and r.get("seed", "0") == "0")
                    self.assertNotEqual(row[field], value)
                    row[field] = value
                    with path.open("w", encoding="utf-8", newline="") as stream:
                        writer = csv.DictWriter(stream, fieldnames=list(row))
                        writer.writeheader()
                        writer.writerows(rows)
                    reason = "repeated probe run" if field == "seed" else ".+"
                    with self.assertRaisesRegex(ValueError, reason):
                        summary(root)
                    shutil.copy(DATA / path.name, path)

    def test_adapted_runs(self):
        result = summary(DATA)
        self.assertEqual(result.get("adaptation_runs"), 105)
        self.assertEqual(result.get("verified_figure3_cells"), 85)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for source in DATA.glob("*.csv"):
                shutil.copy(source, root)
            path = root / "adaptation_trials.csv"
            with path.open(encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            for key, value in (("score", "0"), ("method", "LP"), ("seed", "1")):
                self.assertNotEqual(rows[0][key], value)
                with path.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerow(dict(rows[0], **{key: value}))
                    writer.writerows(rows[1:])
                with self.assertRaisesRegex(ValueError, "differ" if key == "score" else "adaptation"):
                    summary(root)
