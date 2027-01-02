"""Verify the reported revision against independent paper observations."""

import csv
import shutil
import tempfile
import unittest
from pathlib import Path

from downstream import arxiv54


class RevisionTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.source = arxiv54.DATA.with_name("arxiv68")
        for path in self.source.glob("*.csv"):
            shutil.copy(path, self.root)

    def run_report(self):
        from downstream import arxiv68
        return arxiv68.summary(self.root)

    def change(self, table, row, column, value):
        path = self.root / (table + ".csv")
        with path.open() as f:
            data = list(csv.reader(f))
        data[row][column] = value
        with path.open("w", newline="") as f:
            csv.writer(f).writerows(data)

    def test_latest_tables(self):
        self.assertTrue((self.root / "asis.csv").is_file(), "Missing revised observations")
        result = self.run_report()
        self.assertEqual(result["first"], "DINOv3-7B")
        self.assertEqual(result["ranked"], 102)
        self.assertEqual(result["standardized_asis"], 7)
        self.assertEqual(result["not_converged"], 5)
        self.assertEqual(result["frontier"]["DINOv3-7B LP"]["ssv2"], 12)
        self.assertEqual(result["heads"]["grid_selections"], 96)
        self.assertEqual(result["extended_wins"]["AP"]["VGGT-Ω"], 0)
        self.assertEqual(result["verified_figure3_cells"], 68)
        self.assertEqual(result["verified_probe_cells"], {"figure3": 40, "table32": 36})
        self.assertEqual(result["extended_wins"]["AP"]["DINOv3-7B"], 31)
        self.assertEqual(result["extended_wins"]["LP"]["SigLIP 2-G"], 7)
        self.assertEqual(result["controlled_changes"], {"100": 34, "200": 32, "300": 30})
        self.assertEqual(result["raw_changes"], 36)
        self.assertEqual(result["changed_correlations"], 99)
        self.assertEqual(result["extended_changes"], 8)
        self.assertEqual(result["ssv2_reversals"], 2)

    def test_rejects_inconsistent_sources(self):
        for table, row, col, bad in (
            ("asis", 1, 2, "99"),
            ("annotations", 1, 1, "Imaginary"),
            ("annotations", 12, 2, "13"),
            ("frontier", 3, 5, "15.40"),
            ("labels", 1, 1, "VAE"),
            ("rankings", 1, 0, "3"),
            ("unified", 1, 2, "AP"),
            ("unified", 1, 3, "99"),
            ("extended", 1, 1, "3. missing"),
            ("extended", 1, 2, "nan"),
            ("extended", 30, 2, "72.40"),
            ("controlled", 1, 1, "Rotation"),
            ("controlled", 1, 3, "1.57"),
            ("raw", 1, 3, "nan"),
            ("raw", 8, 3, "nan"),
            ("interventions", 1, 4, "0.75"),
            ("interventions", 1, 5, "0"),
        ):
            with self.subTest(table=table, column=col):
                self.change(table, row, col, bad)
                with self.assertRaises(ValueError):
                    self.run_report()
                shutil.copy(self.source / (table + ".csv"), self.root)

    def test_earlier_population_is_still_runnable(self):
        self.assertEqual(arxiv54.ranking(arxiv54.DATA)[0], "RAEv2")
