"""Test the 3D and 4D cached classification sweep."""

import unittest

from downstream.heldout_selection import audit_selection


def sweep(model="croco", task="ssv2", rounds=2):
    """Synthetic histories with the published CroCo SSv2 validation endpoint."""
    grid = [0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1, 5, 10][
        : 7 + 2 * rounds
    ]
    video = task == "ssv2"
    n, epochs = (8450, 50) if video else (10000, 100)
    rates = {}
    selected = 1 if model == "pi3" and not video else grid[-2]
    for i, rate in enumerate(grid):
        score = (1000 + i - 2 * (rate > selected)) * 100 / n
        validation = 11.684223272775716 if rate == selected else 90
        rates[str(rate)] = {
            "heldout_final": score,
            "val_final": validation,
            "heldout_history": [80] * (epochs - 1) + [score],
            "val_history": [95] * (epochs - 1) + [validation],
        }
    record = {
        "status": "COMPLETED_VALID",
        "seed": 0,
        "smoke": False,
        "task": task,
        "model": model,
        "protocol": "heldout_lr_v1",
        "selection_split": "train_heldout",
        "sizes": {
            "train": 160463 if video else 1271167,
            "val": 24777 if video else 50000,
            "heldout": n,
        },
        "heldout_spec": {"seed": 0, "n": n, "sha256": "a" * 64},
        "epochs": epochs,
        "grid": grid,
        "per_lr": rates,
        "selected_lr": selected,
        "interior": selected < grid[-1],
        "reported_val_final_top1": 11.684223272775716,
        "final_epoch_value": 11.684223272775716,
        "original_grid_check": {"grid": grid[:7], "selected_lr": min(selected, 0.1)},
    }
    if rounds == 2:
        record["first_pass_check"] = {"grid": grid[:9], "selected_lr": 1}
    return record


class SelectionTest(unittest.TestCase):
    def test_final_epoch_after_two_extensions(self):
        report = audit_selection(sweep())
        self.assertEqual(report["selected_lr"], 5)
        self.assertEqual(report["heldout_correct"], 1009)
        self.assertEqual(report["validation_top1"], 11.684223272775716)

    def test_rounding_ties_ignore_float_noise_and_validation(self):
        record = sweep("da3", "imagenet1k", 1)
        trial = record["per_lr"]["1"]
        trial["heldout_final"] = trial["heldout_history"][-1] = 10.07000001
        self.assertEqual(audit_selection(record)["selected_lr"], 0.5)

    def test_endpoint_exception(self):
        record = sweep("pi3", "imagenet1k", 1)
        self.assertEqual(audit_selection(record)["selected_lr"], 1)
        record["model"] = "da3"
        with self.assertRaises(ValueError):
            audit_selection(record)

    def test_divergence_requires_extension_and_evidence(self):
        record = sweep()
        record["per_lr"]["10"] = {
            "diverged": True,
            "lr": 10,
            "diverged_epoch": 2,
            "diverged_step": 1,
            "heldout": None,
            "validation": None,
        }
        self.assertEqual(audit_selection(record)["selected_lr"], 5)
        for lr, epoch in ((0.01, 2), (10, 0)):
            invalid = sweep()
            invalid["per_lr"][str(lr)] = dict(
                record["per_lr"]["10"], lr=lr, diverged_epoch=epoch
            )
            with self.assertRaises(ValueError):
                audit_selection(invalid)

    def test_original_grid_is_fixed_even_if_trial_keys_agree(self):
        record = sweep(rounds=1)
        record["grid"][2] = record["original_grid_check"]["grid"][2] = 0.002
        record["per_lr"]["0.002"] = record["per_lr"].pop("0.001")
        with self.assertRaises(ValueError):
            audit_selection(record)

    def test_invalid_records(self):
        for change in (
            lambda r: r.update(selected_lr=1),
            lambda r: r.update(seed=False),
            lambda r: r.update(selection_split="validation"),
            lambda r: r["heldout_spec"].update(sha256="invalid"),
            lambda r: r.update(epochs=100),
            lambda r: r["per_lr"]["1"].update(lr=0.5),
            lambda r: r["per_lr"]["1"].update(diverged="no"),
            lambda r: r["per_lr"]["1"].update(heldout_final=1),
            lambda r: r["per_lr"]["1"].update(val_final=True, val_history=[True] * 50),
            lambda r: r.update(reported_val_final_top1=95, final_epoch_value=95),
            lambda r: r.update(status="RUNNING"),
            lambda r: r.update(model="unrelated"),
            lambda r: r["sizes"].update(heldout=10000),
            lambda r: r["per_lr"]["1"]["val_history"].pop(0),
            lambda r: r["per_lr"]["1"]["heldout_history"].pop(0),
            lambda r: r["per_lr"]["1"].update(val_final=1),
            lambda r: r["per_lr"]["1"]["val_history"].__setitem__(0, float("nan")),
            lambda r: r["per_lr"]["1"].update(
                heldout_final=9.3, heldout_history=[9.3] * 50
            ),
            lambda r: r["per_lr"].pop("10"),
            lambda r: r["per_lr"].update({"1.0": r["per_lr"]["1"]}),
            lambda r: r["grid"].pop(),
            lambda r: r["original_grid_check"].update(selected_lr=0.01),
            lambda r: r["first_pass_check"].update(selected_lr=0.5),
        ):
            with (
                self.subTest(line=change.__code__.co_firstlineno),
                self.assertRaises(ValueError),
            ):
                record = sweep()
                change(record)
                audit_selection(record)
