"""Rebuild the reported panels from the release inputs."""
import csv
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'docs/arxiv54'


class PaperTables(unittest.TestCase):
    def test_inputs_delivered(self):
        for file, count in dict(rankings=112, asis=114, unified=85, controlled=96,
                                extended=80, frontier=4, plane=105, scaling=36, raw=96).items():
            with self.subTest(file=file):
                path = DATA / (file + '.csv')
                self.assertTrue(path.is_file(), file)
                with path.open(encoding='utf-8') as stream:
                    self.assertEqual(len(list(csv.DictReader(stream))), count)

    def test_rebuild(self):
        result = subprocess.run([sys.executable, '-m', 'downstream.arxiv54'],
                                cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        panel = json.loads(result.stdout)
        self.assertEqual(panel['first'], 'RAEv2')
        self.assertEqual(panel['extended_wins']['LP']['DINOv3-7B'], 29)
        self.assertEqual(panel['ssv2_lp_correct'], 77)
        self.assertEqual(panel['unified_cells'], 85)

    def test_joint_ranking(self):
        from downstream.arxiv54 import ranks
        self.assertEqual(ranks([5, 5, 4, 2]), [1, 1, 3, 4])
        self.assertEqual(ranks([5, 5, 4, 2], lower=True), [3, 3, 2, 1])
        for bad in ([], [1, float('nan')], [float('inf')]):
            with self.assertRaises(ValueError):
                ranks(bad)

    def test_held_out_predictions(self):
        try:
            import numpy
        except ImportError:
            self.skipTest('NumPy required')
        from downstream.arxiv54 import geometry
        report = geometry(DATA)
        for task, (count, first, both) in {
            'imagenet': (105, .90, .89), 'coco': (103, .29, .54),
            'ade20k': (105, .15, .73), 'nyuv2': (105, -.12, .73),
            'ssv2': (105, .67, .70),
        }.items():
            item = report[task]
            self.assertEqual(item['n'], count)
            self.assertEqual(len(item['folds']), 7)
            self.assertEqual(round(item['rho_x'], 2), first)
            self.assertEqual(round(item['rho_xy'], 2), both)

    def test_mismatched_probe_metrics(self):
        from tempfile import TemporaryDirectory
        from downstream.arxiv54 import extended
        with TemporaryDirectory() as folder:
            path = Path(folder) / "extended.csv"
            rows = (DATA / path.name).read_text().splitlines()
            rows[41] = rows[41].replace("↑", "↓")
            path.write_text("\n".join(rows))
            with self.assertRaisesRegex(ValueError, "disagree"):
                extended(path.parent)

    def test_revision_guide(self):
        guide = DATA.parent / 'ARXIV_54.md'
        self.assertIn(guide.name, (DATA.parent / 'PAPER_REPRODUCTION_GUIDE.md').read_text())
        for item in DATA.glob('*.csv'):
            self.assertIn('arxiv54/' + item.name, guide.read_text())

    def test_video_reader_paths(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch required")
        from downstream.arxiv54 import video_context
        tokens = torch.arange(2 * 16 * 3 * 4.).reshape(2, 16, 3, 4)
        for name in ("DINOv3-7B", "RAEv2", "SigLIP 2-G"):
            torch.testing.assert_close(video_context(name, tokens), tokens.mean(2))
            with self.assertRaises(ValueError):
                video_context(name, tokens[:, :8])
        for name in ("VGGT-Ω", "V-JEPA 2.1-g"):
            torch.testing.assert_close(video_context(name, tokens[:, :8]),
                                       tokens[:, :8].reshape(2, 24, 4))
        with self.assertRaises(ValueError):
            video_context("unknown", tokens)
