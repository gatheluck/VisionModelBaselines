"""Check the final epoch, the seed anchor and the shared training run."""

import importlib.util
import math
import unittest


def records():
    results = {}
    for variant, score in (("l2", 86.546), ("bn", 85.004), ("l2bn", 85.04)):
        history = []
        for epoch in range(1, 101):
            history.append(
                {
                    "epoch": epoch,
                    "n": 50000,
                    "train_loss": 1.0,
                    "top1": 90.0 if epoch < 100 else score,
                    "top5": 98.0,
                    "lr_first": 0.1 * math.cos(math.pi * (epoch - 1) / 200) ** 2,
                    "lr_last": 0.1 * math.cos(math.pi * (epoch - 1 / 5004) / 200) ** 2,
                }
            )
        results[variant] = {
            "model_key": "example",
            "model": "example",
            "dataset": "imagenet1k",
            "seed": 0,
            "smoke": False,
            "status": "COMPLETED_VALID",
            "checkpoint_sha256": "a" * 64,
            "attempts": [{"last_epoch": 100}],
            "optimizer": "SGD",
            "lr": 0.1,
            "momentum": 0.9,
            "weight_decay": 0,
            "nesterov": False,
            "schedule": {"type": "cosine", "min_ratio": 0.0, "warmup_epochs": 0},
            "world_size": 8,
            "effective_batch": 256,
            "micro_batch": 32,
            "accumulation": 1,
            "steps_per_epoch": 5004,
            "epochs": 100,
            "train_size": 1281167,
            "val_size": 50000,
            "resolution": 224,
            "train_draws_per_epoch": 1281024,
            "variant": variant,
            "history": history,
            "best": history[0],
            "final": history[-1],
            "primary": score,
            "anchor": {
                "released_seed0": 86.546,
                "delta_pp": 0.0,
                "seed_range_pp": 0.014,
                "within_proxy": True,
            },
        }
    return results


class History(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec("downstream.probe_history"))
        from downstream.probe_history import audit

        self.check = audit

    def test_precision(self):
        r = self.check(records(), [86.546, 86.56, 86.56])
        self.assertEqual(r["display"], {"l2": "86.55", "bn": "85.00", "l2bn": "85.04"})
        self.assertEqual(r["best_epochs"], dict.fromkeys(r["display"], 1))
        self.assertAlmostEqual(r["span"], 0.014)

    def test_reject(self):
        for change in (
            lambda d: d.pop("bn"),
            lambda d: d["bn"].update(primary=90.0),
            lambda d: d["l2"]["history"].pop(),
            lambda d: d["l2"]["history"][50].update(n=49999),
            lambda d: d["bn"]["history"][12].update(top1=89.999),
            lambda d: d["bn"]["history"][12].update(lr_last=0.03),
            lambda d: d["l2bn"]["history"][0].update(lr_first=0.0),
            lambda d: d["bn"].update(attempts=[]),
            lambda d: d["bn"].update(checkpoint_sha256="f" * 64),
            lambda d: d["l2"].update(best=d["l2"]["final"]),
            lambda d: d["l2"]["anchor"].update(seed_range_pp=0.3),
            lambda d: d["bn"].update(optimizer="Adam"),
        ):
            d = records()
            change(d)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.check(d, [86.546, 86.56, 86.56])
        with self.assertRaises(ValueError):
            self.check(records(), [86.546, 86.9, 86.9])

    def test_sharded(self):
        d = records()
        for row in d.values():
            row["checkpoint_sha256"] = {"part1": "a" * 64, "part2": "b" * 64}
        self.assertEqual(
            self.check(d, [86.546, 86.56, 86.56])["display"]["bn"], "85.00"
        )
        for invalid in ({}, {"part1": "a" * 64, "part2": "oops"}):
            for row in d.values():
                row["checkpoint_sha256"] = invalid
            with self.assertRaises(ValueError):
                self.check(d, [86.546, 86.56, 86.56])
