"""The published v68 plane and its two different evaluation populations."""

import csv
import importlib.util
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

DATA = Path(__file__).resolve().parents[1] / "docs" / "arxiv68"


class Inputs(unittest.TestCase):
    def test_population(self):
        for name, count in (("plane", 97), ("plane_candidates", 133)):
            path = DATA / (name + ".csv")
            with self.subTest(name=name):
                self.assertTrue(path.is_file(), "missing revised plane observations")
                with path.open(encoding="utf-8") as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(len({r["model"] for r in rows}), count)
                if name == "plane":
                    self.assertEqual([r["model"] for r in rows if not r["ssv2"]], ["HunyuanVideo-1.5"])
                    self.assertEqual(sum(r["protocol"] == "F" for r in rows), 19)
                    self.assertEqual(len({r["family"] for r in rows}), 7)


@unittest.skipUnless(importlib.util.find_spec("numpy"), "requires NumPy")
class Results(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec("downstream.v68_plane"),
                             "expected the revised held-family comparison")
        from downstream import v68_plane
        self.api = v68_plane

    def test_figure_7(self):
        result = self.api.fixed()
        self.assertEqual(round(result["spearman_x_y"], 2), -.10)
        self.assertNotIn("pi3", result["models"])
        self.assertIn("CaiT", result["models"])
        for task, n, angle, x, xy in (
            ("imagenet", 96, 0, .90, .90),
            ("ssv2", 95, 15, .64, .69),
            ("coco", 96, 33, .34, .35),
            ("ade20k", 96, 53, .12, .68),
            ("nyuv2", 96, 70, -.39, .66),
        ):
            item = result["tasks"][task]
            self.assertEqual((item["n"], round(item["theta"]), round(item["rho_x"], 2),
                              round(item["rho_xy"], 2)), (n, angle, x, xy))
            self.assertEqual(len(item["refits"]), 7)
            self.assertEqual([min(item["refits"].values()), max(item["refits"].values())],
                             item["fold_range"])
        self.assertEqual([round(result["tasks"][t]["local_xy"], 2)
                          for t in ("ade20k", "nyuv2")], [.71, .72])

    def test_tables_34_35(self):
        from downstream.representation_plane import _correlation

        with (DATA / "plane.csv").open(encoding="utf-8") as stream:
            observations = list(csv.DictReader(stream))
        results = self.api.nested()
        groups = ("3D/4D Geometric Models", "Vision Generative Models", "Supervised Models",
                  "Video Generative", "VideoSSL", "VLM, MLLM and Other Models", "VSSL")
        v = "VGGT-Omega"
        for task, rho, choices in (
            ("ade20k", .54, ["DINOv3-7B", v, "SigLIP 2-G", v, v, v, v]),
            ("nyuv2", .60, ["V-JEPA 1 / ViT-L", v, "pi3", v, v, v, "V-DPM"]),
        ):
            self.assertEqual(len(results[task]["predictions"]), 97)
            actual = [float(r[task]) * (-1 if task == "nyuv2" else 1) for r in observations]
            self.assertAlmostEqual(_correlation(actual, results[task]["predictions"]),
                                   results[task]["rho"])
            self.assertEqual(round(results[task]["rho"], 2), rho)
            self.assertEqual(results[task]["chosen"], dict(zip(groups, choices)))

    def test_appendix_d(self):
        self.assertTrue(hasattr(self.api, "additional"), "expected reference-free comparison")
        result = self.api.additional()
        for task, patch, rho, dimensions in (
            ("ade20k", .96, .62, {3, 4}),
            ("nyuv2", .95, .52, {2, 4}),
        ):
            self.assertEqual(round(result["dense_rho"][task], 2), patch)
            fit = result["reference_free"][task]
            self.assertEqual(round(fit["spearman"], 2), rho)
            self.assertEqual({f["k"] for f in fit["folds"]}, dimensions)
            self.assertEqual(len(fit["predictions"]), 97)

    def test_reject_reordered_centered_matrix(self):
        self.assertTrue((DATA / "plane_centered.csv").exists(), "expected centered observations")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for item in DATA.glob("plane*.csv"):
                (root / item.name).write_bytes(item.read_bytes())
            path = root / "plane_centered.csv"
            header, row1, row2, *rest = path.read_text(encoding="utf-8").splitlines(True)
            path.write_text("".join([header, row2, row1, *rest]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Centered observations"):
                self.api.additional(root)

    def test_corrupt_or_leaky_inputs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for table, label, column, bad in (
                ("plane", "CaiT", "coco", ""),
                ("plane", "HunyuanVideo-1.5", "ssv2", "1.24"),
                ("plane", "pi3", "protocol", "A"),
                ("plane", "CaiT", "image_agreement", "-0.1"),
                ("plane", "CaiT", "model", "VAE"),
                ("plane_candidates", "CLIP / ViT-B/32", "blocked", "VSSL"),
                ("plane_candidates", "VAE", "VAE", "0.5"),
                ("plane_candidates", "VAE", "pi3", "0.9"),
                ("plane_candidates", "VAE", "model", "CaiT"),
            ):
                with self.subTest(table=table, label=label, column=column):
                    for src in ("plane", "plane_candidates"):
                        name = src + ".csv"
                        with (DATA / name).open(encoding="utf-8") as stream:
                            rows = list(csv.DictReader(stream))
                        if src == table:
                            next(r for r in rows if r["model"] == label)[column] = bad
                        with (root / name).open("w", encoding="utf-8", newline="") as stream:
                            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                            writer.writeheader()
                            writer.writerows(rows)
                    message = "Unexpected exclusions" if column in ("ssv2", "coco") else "."
                    with self.assertRaisesRegex(ValueError, message):
                        self.api.fixed(root)
