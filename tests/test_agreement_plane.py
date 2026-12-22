"""Figure 7 and Appendix D.2 behavior on aligned observations and small grids."""
import csv
import importlib.util
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from downstream.arxiv54 import DATA


def api(case):
    case.assertIsNotNone(importlib.util.find_spec("downstream.agreement_plane"),
                         "the revised agreement analysis must be available")
    from downstream import agreement_plane
    return agreement_plane


class Distribution(unittest.TestCase):
    def test_aggregates(self):
        for stem, count in (("dense", 106), ("candidates", 142), ("centered", 106)):
            path = DATA / f"plane_{stem}.csv"
            with self.subTest(stem=stem):
                self.assertTrue(path.is_file())
                with path.open(encoding="utf-8") as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(len({r["model"] for r in rows}), count)
                self.assertEqual(len(rows), count)


@unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy required")
class Plane(unittest.TestCase):
    def test_directions(self):
        report = api(self).fixed()
        self.assertAlmostEqual(report["display_rotation_deg"], -3.3949504672)
        self.assertAlmostEqual(report["spearman_x_y"], .03448079246)
        self.assertEqual(report["order"], ["imagenet", "ssv2", "coco", "ade20k", "nyuv2"])
        self.assertTrue(all(order == report["order"] for order in report["fold_order"].values()))
        self.assertEqual(len(report["fold_order"]), 7)
        self.assertEqual(report["adjacent_overlap"], [False, False, True, True])
        self.assertAlmostEqual(report["max_local_change"], .02976596259)
        for name, angle, local_x, local_xy in (
                ("imagenet", 0, .89093536, .86624694), ("coco", 43.57798519, .33013829, .54869872),
                ("ssv2", 14.65859586, .66654317, .67199488),
                ("ade20k", 56.78003215, .17422900, .75226666),
                ("nyuv2", 73.02088701, -.08188680, .77810321)):
            task = report["tasks"][name]
            self.assertAlmostEqual(task["theta"], angle)
            self.assertAlmostEqual(task["local_x"], local_x)
            self.assertAlmostEqual(task["local_xy"], local_xy)
            self.assertEqual(len(task["refits"]), 7)
        self.assertAlmostEqual(report["tasks"]["imagenet"]["refits"]["vssl"], -6.5096460782)
        self.assertAlmostEqual(report["dense_rho"]["ade20k"], .9720220092)
        self.assertAlmostEqual(report["dense_rho"]["nyuv2"], .9674190530)
        groups = report["tasks"]["nyuv2"]["families"]
        self.assertEqual(len(groups), 6)
        self.assertNotIn("vlm", groups)
        self.assertAlmostEqual(groups["geo_3d4d"]["rho_xy"], .7181818182)
        self.assertAlmostEqual(groups["geo_3d4d"]["rho_x"], -.4636363636)

    def test_held_family_cannot_supply_its_own_reference(self):
        import numpy as np
        plane = api(self)
        families = np.repeat(["a", "b", "c", "d"], 5)
        models = np.array([str(i) for i in range(len(families))])
        rng = np.random.default_rng(186)
        x, scores, noise = rng.random((3, len(models)))
        candidates = [{"model": "perfect", "blocked": "a|b"},
                      {"model": "unrestricted", "blocked": ""}]
        raw = np.stack([scores, noise])
        result = plane._select(x, scores, families, models, candidates, raw)
        self.assertEqual(result["chosen"], {"a": "unrestricted", "b": "unrestricted",
                                            "c": "perfect", "d": "perfect"})

    def test_nested(self):
        report = api(self).nested()
        for task, expected in (("ade20k", .5176903171), ("nyuv2", .7214339719),
                               ("imagenet", .8786452713), ("ssv2", .6431248964)):
            result = report["selected"][task]
            self.assertAlmostEqual(result["rho"], expected)
            self.assertEqual(len(result["chosen"]), 7)
        # Correlation alone is unchanged if both prediction and target are reversed.
        predicted = report["selected"]["nyuv2"]["predictions"]
        self.assertEqual(len(predicted), 106)
        self.assertAlmostEqual(predicted[0], .63122290843)
        self.assertAlmostEqual(predicted[-1], .58727189985)
        for task, rho, ks in (("ade20k", .66434404965, {3, 4}), ("nyuv2", .5596047854, {2, 3, 4})):
            output = report["reference_free"][task]
            self.assertAlmostEqual(output["spearman"], rho)
            self.assertEqual({f["k"] for f in output["folds"]}, ks)
            self.assertEqual(len(output["predictions"]), 106)
        for task, expected in (("ade20k", ["DINOv3-7B", "SigLIP 2-G", "StreamVGGT"]),
                               ("nyuv2", ["V-JEPA 1 (ViT-L)", "π³", "π³"])):
            chosen = report["selected"][task]["chosen"]
            for group, value in zip(("geo_3d4d", "supervised", "vssl"), expected):
                self.assertEqual(chosen[group], value)
            for group in ("image_gen", "video_gen", "video_ssl", "vlm"):
                self.assertEqual(chosen[group], "VGGT-Ω (aggregator)")

    def test_invalid_observations(self):
        plane = api(self)
        with TemporaryDirectory() as folder:
            for stem, column, value, error in (
                    ("dense", 0, "wrong model", "order"),
                    ("dense", -1, "nan", "finite"),
                    ("dense", 1, "nan", "finite"),
                    ("dense", -1, "0.5", "reference"),
                    ("candidates", 0, "missing", "candidate"),
                    ("centered", 0, "different", "order"),
                    ("centered", None, "bad column", "columns"),
                    ("", 3, "0.123", "inconsistent"),
                    ("centered", 1, "1.5", "agreement"),
                    ("candidates", 1, "unknown", "family"),
                    ("candidates", 2, "0.314", "symmetric")):
                for file in DATA.glob("plane*.csv"):
                    (Path(folder) / file.name).write_bytes(file.read_bytes())
                path = Path(folder) / ("plane_" + stem + ".csv" if stem else "plane.csv")
                with path.open(encoding="utf-8") as stream:
                    rows = list(csv.reader(stream))
                if stem == "candidates" and column == 0:
                    self.assertIn(rows[1][0], rows[0][2:])
                if column is None:
                    rows[0][1], rows[0][2] = rows[0][2], rows[0][1]
                else:
                    rows[1][column] = value
                with path.open("w", encoding="utf-8", newline="") as stream:
                    csv.writer(stream).writerows(rows)
                with self.subTest(stem=stem, value=value), self.assertRaisesRegex(ValueError, error):
                    plane.nested(Path(folder))


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch required")
class Patches(unittest.TestCase):
    def test_common_queries_and_original_indices(self):
        import torch
        plane = api(self)
        generator = torch.Generator().manual_seed(71)
        a, b = [torch.randn(3, 4, 7, 7, generator=generator) for _ in range(2)]
        a[0, :, 0, 0] = 0
        b[2, :, 1, 0] = 0
        for center in (False, True):
            def brute(maps):
                x = maps.permute(0, 2, 3, 1).reshape(3, 49, 4).double()
                x = torch.nn.functional.normalize(x, dim=-1)
                if center:
                    x = torch.nn.functional.normalize(x - x.mean(0), dim=-1)
                x = x.flatten(0, 1)
                scores = (x @ x.T).tolist()
                nz = x.norm(dim=1).nonzero().flatten().tolist()
                return {i: set(sorted((j for j in nz if j // 49 != i // 49),
                                      key=scores[i].__getitem__, reverse=True)[:10]) for i in nz}
            left, right = brute(a), brute(b)
            common = left.keys() & right.keys()
            expected = sum(len(left[i] & right[i]) for i in common) / (10 * len(common))
            result = plane.patch_agreement([a, b], center_positions=center, chunk_size=11)
            self.assertAlmostEqual(result[0, 1], expected)
            self.assertEqual(result[1, 0], result[0, 1])
            self.assertEqual(result[0, 0], 1)

    def test_impossible_comparisons(self):
        import torch
        function = api(self).patch_agreement
        maps = torch.ones(4, 1, 7, 7)
        first, last = maps.clone(), maps.clone()
        first[:2] = last[2:] = 0
        for values, message in (([], "empty"), ([maps, maps[:2]], "aligned"),
                                ([first, last], "common"), ([maps * 0], "neighbors")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                function(values)
