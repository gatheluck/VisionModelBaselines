"""Selection and frozen clip training for the additional v68 experiments."""

import csv
import shutil
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None


class TestTrials(unittest.TestCase):
    def test_published_tables(self):
        from downstream import v68_heads as h

        self.assertEqual(
            h.verify(),
            {
                "grid_trials": 537,
                "grid_selections": 96,
                "video_trials": 48,
                "video_means": 16,
            },
        )
        with (h.DATA / "grid.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(sum(r["model"] == "V-JEPA" for r in rows), 30)
        self.assertEqual(
            {r["grid"] for r in rows if r["model"] == "Jigsaw Puzzles++"},
            {"40.03", "40.77", "40.79"},
        )

    def test_corrupt_records(self):
        from downstream import v68_heads as h

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("grid.csv", "heads.csv", "controlled.csv", "unified.csv"):
                shutil.copy(h.DATA / name, root)
            for name, changes in [
                (
                    "grid.csv",
                    {
                        "model": "unknown",
                        "epochs": "150",
                        "rate": "0",
                        "grid": "0",
                        "score": "nan",
                        "selected": "0",
                    },
                ),
                (
                    "heads.csv",
                    {
                        "model": "unknown",
                        "seed": "3",
                        "head": "none",
                        "score": "101",
                        "mean": "1",
                    },
                ),
            ]:
                path = root / name
                with path.open() as f:
                    rows = list(csv.DictReader(f))
                for key, value in changes.items():
                    with self.subTest(field=key, file=name):
                        with path.open("w") as f:
                            writer = csv.DictWriter(f, fieldnames=rows[0])
                            writer.writeheader()
                            writer.writerows([dict(rows[0], **{key: value}), *rows[1:]])
                        with self.assertRaises(ValueError):
                            h.verify(root)
                shutil.copy(h.DATA / name, root)

    def test_incomplete_and_conflicting_records(self):
        from downstream import v68_heads as h

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("grid.csv", "heads.csv", "controlled.csv", "unified.csv"):
                shutil.copy(h.DATA / name, root)
            for name, broken in (("grid.csv", "3.267"), ("heads.csv", "30.08041")):
                path = root / name
                with path.open() as src:
                    rows = list(csv.DictReader(src))
                variants = [
                    rows[1:],
                    rows + rows[:1],
                    [dict(rows[0], score=broken), *rows[1:]],
                ]
                for i, data in enumerate(variants):
                    with self.subTest(file=name, case=i):
                        with path.open("w", newline="") as stream:
                            writer = csv.DictWriter(stream, fieldnames=rows[0])
                            writer.writeheader()
                            writer.writerows(data)
                        with self.assertRaises(ValueError):
                            h.verify(root)
                shutil.copy(h.DATA / name, root)

    def test_cross_references(self):
        from downstream import v68_heads as h

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("grid.csv", "heads.csv", "controlled.csv", "unified.csv"):
                shutil.copy(h.DATA / name, root)
            for name, old, new in [
                ("controlled.csv", "100,VAE,11.01", "100,VAE,11.00"),
                ("unified.csv", "DINOv3-7B,SSv2,LP,11.75", "DINOv3-7B,SSv2,LP,11.76"),
                ("unified.csv", "VGGT-Ω,SSv2,AP,60.61", "VGGT-Ω,SSv2,AP,60.62"),
            ]:
                with self.subTest(name=name, old=old):
                    path = root / name
                    self.assertIn(old, path.read_text())
                    path.write_text(path.read_text().replace(old, new))
                    with self.assertRaises(ValueError):
                        h.verify(root)
                    shutil.copy(h.DATA / name, root)

    def test_rotation_uses_final_epoch(self):
        from downstream.v68_heads import select

        trials = {0.0001: [1, 2], 0.001: [3, 4], 0.01: [22, 7], 0.1: [9, 10], 1: [5, 6]}
        self.assertEqual(select("Rotation", trials), (0.1, 10))
        self.assertEqual(select("CMC", trials), (0.01, 22))
        for bad in [
            {},
            {**trials, 0.1: []},
            {**trials, 1: [5, 25]},
            {**trials, 0.1: [22, 1]},
            {**trials, 0.1: [-1, 1]},
            {**trials, 0.1: [float("nan"), 1]},
        ]:
            with self.assertRaises(ValueError):
                select("CMC", bad)


@unittest.skipIf(torch is None, "requires torch")
class TestClips(unittest.TestCase):
    def test_input_contract(self):
        from downstream.v68_heads import train

        x = torch.ones(8, 256, 4)
        y = torch.arange(256) % 174
        for kwargs in ({"seed": 3}, {"seed": 1, "epochs": 51}):
            with self.assertRaises(ValueError):
                train(x, y, x[0], y, **kwargs)
        for val, target in ((x[0, :, :3], y), (x[0, :0], y[:0]), (x[0], y.float())):
            with self.assertRaises(ValueError):
                train(x, y, val, target, seed=1, epochs=1)
        with self.assertRaises(ValueError):
            train(x * float("nan"), y, x[0], y, seed=1, epochs=1)

    def test_schedule(self):
        from downstream.v68_heads import rate

        self.assertAlmostEqual(rate(0, 2), 1e-6, places=12)
        self.assertAlmostEqual(rate(5, 2), 0.0500005, places=12)
        self.assertAlmostEqual(rate(10, 2), 0.1)
        self.assertAlmostEqual(rate(55, 2), 0.05)
        self.assertAlmostEqual(rate(100, 2), 0.0)

    def test_bad_validation_features(self):
        from downstream import v68_heads as h

        with self.assertRaises(ValueError):
            h.train(
                torch.zeros(8, 256, 2),
                torch.zeros(256, dtype=torch.long),
                torch.full((1, 2), float("nan")),
                torch.tensor([0]),
                seed=0,
                epochs=1,
            )

    def test_training_and_eval(self):
        from downstream import v68_heads as h

        g = torch.Generator().manual_seed(14)
        data = torch.randn((8, 257, 5), generator=g, requires_grad=True)
        labels = torch.arange(257) % 174
        val = data[0, :17].detach()
        model, scores = h.train(data, labels, val, labels[:17], seed=2, epochs=2)
        self.assertIsNone(data.grad)
        self.assertFalse(model.training)
        self.assertEqual(set(scores), {"l2", "bn", "l2bn", "raw"})
        for n, z in model(val).items():
            self.assertEqual(z.shape, (17, 174))
            self.assertEqual(
                scores[n],
                100 * int((z.topk(5).indices[:, 0] == labels[:17]).sum()) / 17,
            )

        # Derive both updates independently with separate linear classifiers.
        import torch.nn.functional as F

        offsets = torch.randint(8, (257,), generator=torch.Generator().manual_seed(779))
        for n, head in model.layers.items():
            linear = torch.nn.Linear(5, 174)
            torch.nn.init.zeros_(linear.weight)
            torch.nn.init.zeros_(linear.bias)
            opt = torch.optim.SGD(
                linear.parameters(), lr=1e-6, momentum=0.9, weight_decay=1e-4
            )
            bn = torch.nn.BatchNorm1d(5, affine=False, eps=1e-6)
            for e in (0, 1):
                idx = torch.randperm(
                    257, generator=torch.Generator().manual_seed(2 + e)
                )[:256]
                x = data.detach()[(offsets[idx] + e) % 8, idx]
                if n.startswith("l2"):
                    x = F.normalize(x)
                if n.endswith("bn"):
                    x = bn(x)
                opt.param_groups[0]["lr"] = (1e-6, 0.0200008)[e]
                opt.zero_grad()
                z = x.bfloat16() @ linear.weight.bfloat16().T + linear.bias.bfloat16()
                F.cross_entropy(z.float(), labels[idx]).backward()
                opt.step()
            torch.testing.assert_close(
                head.weight, linear.weight, rtol=1e-5, atol=1e-10
            )
            torch.testing.assert_close(head.bias, linear.bias, rtol=1e-5, atol=1e-10)
            if n.endswith("bn"):
                torch.testing.assert_close(model.norms[n].running_mean, bn.running_mean)
        for x, y in [
            (data[:7], labels),
            (data, labels[:-1]),
            (data, labels + 174),
            (data[:, :10], labels[:10]),
        ]:
            with self.assertRaises(ValueError):
                h.train(x, y, val, labels[:17], seed=0, epochs=1)
