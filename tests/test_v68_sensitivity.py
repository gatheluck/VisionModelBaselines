"""The v68 Appendix F four-method removal and Table 45 midranks."""

import csv
import importlib.util
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from downstream.arxiv68 import DATA


class Observations(unittest.TestCase):
    def test_table_45(self):
        path = DATA / "readout_ranks.csv"
        self.assertTrue(path.is_file(), "expected Table 45 observations")
        with path.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 32)
        self.assertEqual([r["method"] for r in rows if r["ssv2_subset_standard"] == "9.5"],
                         ["DINOv2", "I-JEPA"])
        self.assertEqual([r["method"] for r in rows if float(r["ade20k_ratio"]) > 5],
                         ["SwAV", "SimSiam", "SimCLR v1", "Barlow Twins", "SimCLR v2"])
        self.assertEqual(rows[5]["method"], "CMC")
        self.assertEqual(rows[5]["ssv2_subset_ratio"], "5.45")


@unittest.skipUnless(importlib.util.find_spec("numpy"), "requires NumPy")
class Comparisons(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec("downstream.v68_sensitivity"),
                             "expected v68 exclusion analysis")
        from downstream import v68_sensitivity
        self.report = v68_sensitivity.report

    def test_archived_removals(self):
        result = self.report()
        for task, full, selected, alternative, substitute in [
            ("ade20k", .73460410557, .95785440613, .95019157088, "Instance Discrimination"),
            ("nyuv2", .81231671554, .98905309250, .99069512863, "MoCo v1"),
            ("ssv2", .66239002933, .89545703339, .87246852764, "DINO"),
            ("ssv2_subset", .67051599585, .87806214042, .86601889411, "Instance Discrimination"),
        ]:
            row = result[task]
            self.assertEqual(row["other_subsets"], 35959)
            self.assertEqual(row["matching_or_better"], int(task == "nyuv2"))
            self.assertAlmostEqual(row["rho_all"], full, places=9)
            self.assertAlmostEqual(row["without_four"], selected, places=9)
            self.assertAlmostEqual(row["best_other"], alternative, places=9)
            self.assertEqual(set(row["removed"]), {
                "SwAV", "SimCLR v2", "Barlow Twins" if task == "nyuv2" else "SimCLR v1", substitute,
            })

    def test_reject_unpaired_or_corrupt_results(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            for stem, model, key, value in (
                ("readout_ranks", "I-JEPA", "ssv2_subset_standard", "9"),
                ("readout_ranks", "SwAV", "order", "swap"),
                ("readout_ranks", "CMC", "ade20k_ratio", "2.98"),
                ("readout_ranks", "CMC", "nyuv2_ratio", "inf"),
                ("readout_ranks", "SwAV", "method", "Franca"),
                ("raw", "SwAV", "method", "other"),
                ("controlled", "SwAV", "ssv2", "nan"),
                ("controlled", "SwAV", "ssv2", "9.77"),
                ("readouts", "I-JEPA", "method", "other"),
                ("readouts", "I-JEPA", "score", "100"),
            ):
                with self.subTest(stem=stem, key=key):
                    for table in ("raw", "controlled", "readouts", "readout_ranks"):
                        shutil.copy(DATA / (table + ".csv"), root)
                    path = root / (stem + ".csv")
                    with path.open(encoding="utf-8") as stream:
                        rows = list(csv.DictReader(stream))
                    record = next(r for r in rows if r["method"] == model and r.get("epochs", "300") == "300")
                    if key == "order":
                        rows[1], rows[0] = rows[0], rows[1]
                    else:
                        self.assertNotEqual(record[key], value)
                        record[key] = value
                    with path.open("w", encoding="utf-8", newline="") as stream:
                        writer = csv.DictWriter(stream, fieldnames=list(record))
                        writer.writeheader()
                        writer.writerows(rows)
                    with self.assertRaises(ValueError):
                        self.report(root)
