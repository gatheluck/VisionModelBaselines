"""Independent checks on the COCO inclusion rule and the plotted LP series."""
import csv
import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

from downstream import arxiv54 as study


class Controls(unittest.TestCase):
    def test_loss(self):
        self.assertTrue(hasattr(study, "detector_learned"), "COCO decision missing")
        check = study.detector_learned
        losses = [1] + [1.3]*10 + [.99]
        self.assertFalse(check(losses, "record"))
        losses[4] = .989999
        self.assertTrue(check(losses, "record"))
        for precision in ("0.0001", "sampled-step mean"):
            with self.assertRaises(ValueError):
                check(losses, precision)
            self.assertTrue(check([1, .989] + [1]*10, precision))
        for bad in (losses[:-1], [0]*12, [1]*11 + [-1], [1]*11 + [float("nan")]):
            with self.assertRaises(ValueError):
                check(bad, "record")
        with self.assertRaises(ValueError):
            check(losses, "unknown")

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy required")
    def test_data(self):
        self.assertTrue(hasattr(study, "detector_mask"))
        mask = study.detector_mask(study.DATA)
        self.assertEqual(len(mask), 105)
        self.assertEqual({k for k, v in mask.items() if not v}, {"CaiT", "HighwayNet"})
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for stem in ("plane", "plane_coco_losses"):
                shutil.copy(study.DATA / (stem + ".csv"), root)
            path = root / "plane_coco_losses.csv"
            with path.open() as f:
                rows = list(csv.reader(f))
            next(r for r in rows if r[0] == "CaiT")[2:] = ["2"] + ["1"]*11
            with path.open("w", newline="") as f:
                csv.writer(f).writerows(rows)
            with self.assertRaisesRegex(ValueError, "coco"):
                study.geometry(root)
            rows[1] = rows[2]
            with path.open("w", newline="") as f:
                csv.writer(f).writerows(rows)
            with self.assertRaises(ValueError):
                study.detector_mask(root)

    def test_scaling(self):
        result = subprocess.run([sys.executable, "-m", "downstream.scaling_plot"],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(result.stdout.strip(), "Figure 17 missing")
        self.assertEqual(result.stdout, (study.DATA / "scaling.svg").read_text())
        svg = ET.fromstring(result.stdout)
        groups = svg.findall("{*}g")
        self.assertEqual(len(groups), 5)
        for i, g in enumerate(groups):
            self.assertEqual(len(g.findall("{*}circle")), 4)
            self.assertEqual(len(g.findall("{*}path")), 4)
            self.assertEqual(len(g.findall("{*}rect")), 1)
            bold = g.find("{*}text[@font-weight='bold']")
            self.assertEqual(bold.text, ["86.56", "41.33", "47.18", "0.657", "13.52"][i])
            for text in g.findall("{*}text"):
                if text.text.startswith("±") or text == bold:
                    self.assertGreater(float(text.get("y")), 268, "keep labels below the plot")
        self.assertIn("±0.003", list(groups[3].itertext()))
        point = groups[1].find("{*}circle")
        y = float(point.get("cy"))
        error = groups[1].find("{*}path").get("d").split()
        self.assertAlmostEqual(y, (float(error[2]) + float(error[5])) / 2, places=3)
        self.assertAlmostEqual(float(error[5])-float(error[2]), 180*.1/15, places=3)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy required")
    def test_external_family_leak(self):
        from downstream.agreement_plane import nested
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for path in study.DATA.glob("plane*.csv"):
                shutil.copy(path, root)
            path = root / "plane_candidates.csv"
            s = path.read_text()
            key = "CLIP ViT-B/32,vssl|vlm,"
            self.assertIn(key, s)
            path.write_text(s.replace(key, "CLIP ViT-B/32,vssl,"))
            with self.assertRaisesRegex(ValueError, "family"):
                nested(root)
