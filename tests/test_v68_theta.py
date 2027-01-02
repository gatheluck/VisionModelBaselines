"""Table 53 uses keyed records for each of nine panels."""

import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "requires NumPy")
class TestPanels(unittest.TestCase):
    def test_reference(self):
        p = Path(__file__).resolve().parents[1] / "docs" / "arxiv68" / "theta.csv"
        self.assertTrue(p.is_file(), "Missing printed Table 53")
        with p.open() as f:
            rows = list(csv.reader(f))
        self.assertEqual(len(rows), 10)
        self.assertIn(
            ["3B", "canonical", "0.208", "0.694", "0.733", "0.059", "0.463", "0.196"],
            rows,
        )

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_keyed_input(self):
        self.assertIsNotNone(
            importlib.util.find_spec("downstream.v68_theta"), "Missing study TSV reader"
        )
        from downstream import v68_theta as t

        tasks = self.root / "weights_ridge" / "scores_300.tsv"
        tasks.parent.mkdir()
        with tasks.open("w") as f:
            f.write("method\tImageNet-1K\tADE20K\tNYUv2\tSSv2\n")
            for i, name in reversed(list(enumerate(t.METHODS))):
                f.write(f"{name}\t{i}\t2\t{0.5 + i / 100}\t4\n")
        scores = t.read_scores(self.root)
        self.assertEqual(scores.shape, (24, 4))
        self.assertEqual(scores[0].tolist(), [0, 2, -0.5, 4])
        self.assertEqual(scores[-1, 0], 23)
        tasks.write_text(tasks.read_text().replace("BYOL", "Franca"))
        with self.assertRaises(ValueError):
            t.read_scores(self.root)
        panel = self.root / "panel.tsv"
        rows = ["method\tepochs\t" + "\t".join(f"z{i}" for i in range(128))]
        for i, name in enumerate(t.METHODS):
            for epoch in [300, 200, 100]:
                rows.append(
                    f"{name}\t{epoch}\t"
                    + "\t".join(str(1 + i + epoch + j) for j in range(128))
                )
        panel.write_text("\n".join(rows))
        x = t.read_panel(panel)
        self.assertEqual(x.shape, (24, 3, 128))
        self.assertEqual(x[0, 0, 0], 101)
        self.assertEqual(x[23, 2, -1], 451)
        for bad in [
            rows[1:],
            rows[:-1],
            rows + [rows[1]],
            [rows[0].replace("z7", "z88"), *rows[1:]],
            [rows[0], rows[1].replace("301", "nan"), *rows[2:]],
            [rows[0], rows[1].replace("300", "400"), *rows[2:]],
        ]:
            panel.write_text("\n".join(bad))
            with self.assertRaises(ValueError):
                t.read_panel(panel)

    def test_table_and_differences(self):
        from downstream import v68_theta as t

        refs = t.reference()
        self.assertEqual(len(refs), 9)
        canonical = refs["1B", "canonical"]
        self.assertEqual(canonical["mean"], "0.749")
        self.assertEqual(
            t.differences({k: float(v) for k, v in canonical.items()}, canonical), {}
        )
        changed = {k: float(v) for k, v in canonical.items()}
        changed["rho_se"] += 0.00045
        self.assertEqual(t.differences(changed, canonical), {})
        changed["rho_se"] += 0.0001
        self.assertEqual(set(t.differences(changed, canonical)), {"rho_se"})

    def test_panel_mapping(self):
        from unittest.mock import patch

        from downstream import v68_theta as t

        paths = []

        def read(path):
            paths.append(path.relative_to(self.root).as_posix())
            return len(paths)

        def measure(x, y):
            return dict.fromkeys(t.FIELDS, x + y)

        with (
            patch.object(t, "read_scores", return_value=0),
            patch.object(t, "read_panel", read),
            patch.object(t, "measure", measure),
        ):
            output = t.report(self.root)
        self.assertEqual(len(output), 9)
        self.assertEqual(output["1B / canonical"]["values"]["mean"], 6)
        self.assertEqual(output["3B / published"]["mismatches"]["own_run"], "0.097")
        self.assertEqual(
            paths,
            [
                path
                for size in ("200m", "1b", "3b")
                for path in (
                    f"weights_energy/theta_{size}_stored.tsv",
                    f"weights_energy/theta_{size}_equalized.tsv",
                    f"weights_canonical/theta_{size}_canonical.tsv",
                )
            ],
        )

    def test_invalid_table(self):
        from downstream import v68_theta as t

        path = self.root / "ref.csv"
        lines = t.REFERENCE.read_text().splitlines()
        for bad in (
            lines[:-1],
            lines[1:],
            lines + lines[1:2],
            [l.replace("200M", "200B") for l in lines],
        ):
            path.write_text("\n".join(bad))
            with self.assertRaises(ValueError):
                t.reference(path)

    def test_real_computation(self):
        from downstream import v68_theta as t

        # Synthetic run signatures: every nearest neighbour is another epoch of the same run.
        rng = np.random.default_rng(168)
        x = rng.normal(size=(24, 1, 128)) + rng.normal(size=(24, 3, 128)) * 0.001
        y = x[:, 2, :4]
        with self.assertRaises(ValueError):
            t.measure(x[:20], y[:20])
        actual = t.measure(x, y)
        self.assertEqual(actual["own_run"], 1.0)
        self.assertEqual(actual["same_epoch"], 0.0)
        for key in ("mean", "se", "rho", "rho_se"):
            self.assertTrue(np.isfinite(actual[key]))
