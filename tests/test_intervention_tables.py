"""Verify Tables 43-45 with independent ranks, ties and subsets."""
import unittest
import importlib.util


@unittest.skipUnless(importlib.util.find_spec("numpy"), "requires NumPy")
class InterventionTables(unittest.TestCase):
    def test_rank_before_rounding_on_common_population(self):
        from downstream.intervention_tables import compare
        x = dict(a=1.001, b=1.002, c=3., d=4.)
        y = dict(a=1., b=2., c=2., d=0.)
        z = dict(a=1., b=2., c=3.)
        raw, std = compare(x, y, z)
        self.assertAlmostEqual(raw, 1.)
        self.assertAlmostEqual(std, 3**.5 / 2)
        for bad in [dict(a=1., b=1.), dict(x, a=float("nan")), dict(z, e=4.)]:
            with self.assertRaises(ValueError):
                compare(x, y, bad)

    def test_archive(self):
        import csv
        from pathlib import Path
        path = Path(__file__).resolve().parents[1] / "docs/arxiv54/interventions.csv"
        self.assertTrue(path.is_file())
        with path.open(encoding="utf8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len({(r["task"], r["condition"]) for r in rows}), 78)
        rows = {(r['task'],r['condition']):r for r in rows}
        self.assertEqual(rows['ade','center']['SwAV'], '24.88')
        self.assertEqual(rows['nyu','sgd_raw']['SimCLR v1'], '0.938')
        self.assertEqual(rows['ssv2','std']['rho_raw'], '0.71')

    def test_archive_uses_matched_layernorm_epsilon(self):
        import csv
        from pathlib import Path
        path = Path(__file__).resolve().parents[1] / "docs/arxiv54/interventions.csv"
        with path.open(encoding="utf-8") as stream:
            selected = {row["condition"]: (row["rho_raw"], row["rho_standard"])
                        for row in csv.DictReader(stream) if row["task"] == "nyu"}
        self.assertEqual(selected["shift30"], ("0.92", "0.80"))
        self.assertEqual(selected["sgd_shift10"], ("0.98", "0.78"))

    @staticmethod
    def inputs():
        from downstream.intervention_tables import AFFINE, DEFAULT, DISPLAY, OPT
        names = [*DISPLAY, "CMC", "SplitBrain", *[f"model{i}" for i in range(24)]]
        observations = []
        tasks = {}
        for task, prefix in zip(("ade", "nyu", "ssv2"), ("A_truth", "N_truth", "S_truth")):
            methods = []
            tasks[task] = {"grid10": {"methods": methods}}
            for i, method in enumerate(names):
                # Standalone readouts run in the opposite order to their paired references.
                values = {prefix: 32 - i, prefix + "_std": i + 1}
                values.update({prefix + "_" + name: i + 1 for name in OPT})
                methods.append({"method": method, "values": values})
                for name in DEFAULT + AFFINE:
                    if name in AFFINE and method in ("CMC", "SplitBrain"):
                        continue
                    key = prefix if name == "raw" else prefix + "_" + name
                    score = 32 - i if name == "std" else i + 1
                    observations.append(dict(task=task, method=method, recipe=key, value=score,
                                             seed="0", epoch="300"))
        return observations, {"tasks": tasks}

    def test_table_cli_pairs_every_intervention_on_its_own_population(self):
        import csv
        import json
        import subprocess
        import sys
        from pathlib import Path
        from tempfile import TemporaryDirectory
        observations, optimizers = self.inputs()
        with TemporaryDirectory() as folder:
            diag, opt = Path(folder) / "d.csv", Path(folder) / "o.json"
            with diag.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(observations[0]))
                writer.writeheader()
                writer.writerows(observations)
            opt.write_text(json.dumps(optimizers), encoding="utf-8")
            result = subprocess.run([sys.executable, "-m", "downstream.intervention_tables", diag, opt],
                                    cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = list(csv.DictReader(result.stdout.splitlines()))
        self.assertEqual(len(rows), 78)
        for row in rows:
            with self.subTest(task=row["task"], condition=row["condition"]):
                expected = ("1.00", "-1.00") if row["condition"] == "raw" else ("-1.00", "1.00")
                self.assertEqual((row["rho_raw"], row["rho_standard"]), expected)
                first = 32 if row["condition"] == "std" else 1
                self.assertEqual(float(row["SimCLR v1"]), first)
        self.assertEqual(sum(r["methods"] == "30" for r in rows), 15)

    def test_invalid_paired_readouts(self):
        from downstream.intervention_tables import tables
        for key, value in (("N_truth", None), ("N_truth_std", float("nan"))):
            diag, opt = self.inputs()
            record = opt["tasks"]["nyu"]["grid10"]["methods"][0]["values"]
            if value is None:
                del record[key]
            else:
                record[key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "paired|finite"):
                list(tables(diag, opt))

    def test_remove_four_exactly(self):
        from downstream.intervention_tables import removal
        import csv
        from pathlib import Path
        folder = Path(__file__).resolve().parents[1] / "docs/arxiv54"
        def values(name):
            with (folder / (name + ".csv")).open() as f:
                return {r["method"]: float(r["ade20k"]) for r in csv.DictReader(f)
                        if r["epochs"] == "300"}
        raw, std = values('raw'), values('controlled')
        report = removal(raw, std)
        self.assertEqual(report["other_subsets"], 35959)
        self.assertAlmostEqual(report["without_four"], .96223316913)
        self.assertAlmostEqual(report["best_other"], .95292829776)
        self.assertEqual(report["matching_or_better"], 0)
        with self.assertRaises(ValueError):
            removal(raw, {})
