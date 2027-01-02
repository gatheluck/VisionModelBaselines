"""Behavioral checks for the matched 500-sample reference in v68."""

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from downstream import v68_frontier

ROOT = Path(__file__).resolve().parents[1]


class FrontierTest(unittest.TestCase):
    def test_reference(self):
        result = v68_frontier.report()
        self.assertEqual(len(result), 4)
        self.assertEqual(result["DINOv3-7B LP"]["ssv2"], 12.0)
        self.assertEqual(result["GPT-6.3 Astra"]["nyuv2"], 89.37)
        with (ROOT / "docs/arxiv68/frontier.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 4)
        for row in rows:
            self.assertEqual(result[row.pop("method")],
                             {k: float(v) for k, v in row.items()})

    def test_independent_answers(self):
        score = v68_frontier.score
        self.assertEqual(score("ssv2", [173] * 500, [173] * 60 + [0] * 440), (60, 500))
        self.assertEqual(score("imagenet", [999] * 500, [999] * 499 + [0]), (499, 500))
        self.assertEqual(score("nyuv2", [[0, 1, 2, 3] * 5] * 500,
                               [[0, 1, 2, 0] * 5] * 500), (7500, 10000))
        self.assertEqual(score("coco", [[1, 2], []] * 250,
                               [[1, 3], [2]] * 250), (500, 1250))
        targets = [[1] * 32] * 457 + [[1] * 30 + [0] * 2] + [[0] * 32] * 42
        self.assertEqual(score("ade20k", [[1] * 32] * 500, targets), (14654, 14654))

    def test_reject_malformed_samples(self):
        for task, answer, truth in [("imagenet", True, 1), ("ssv2", 174, 1),
                                    ("nyuv2", [0] * 19, [2] * 20),
                                    ("nyuv2", [0] * 20, [3] * 20),
                                    ("ade20k", [1] * 32, [1] * 32),
                                    ("coco", [3, 3], [1]), ("coco", [1], [0]),
                                    ("imagenet", 0, 1000), ("other", 1, 1)]:
            with self.subTest(task=task, answer=answer), self.assertRaises(ValueError):
                v68_frontier.score(task, [answer] * 500, [truth] * 500)
        for a, t in [(499, 500), (500, 501)]:
            with self.assertRaises(ValueError):
                v68_frontier.score("ssv2", [1] * a, [1] * t)

    def test_pair_depth(self):
        depth = v68_frontier.depth_answer
        self.assertEqual(depth(0.2, 0.22), 2)
        self.assertEqual(depth(4.97, 5.02), 2)
        # Binary64 puts the gap just below two percent here.
        self.assertEqual(depth(4.9, 5.0), 2)
        self.assertEqual(depth(98, 100), 0)
        self.assertEqual(depth(100, 98), 1)
        self.assertEqual(depth(1, 1), 2)
        for invalid in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                depth(invalid, 1)

    def test_selection_uses_only_other_images(self):
        # Thresholds 0.54 through 0.62 tie. The held-out samples favor 0.53.
        truth = {i: [1] for i in range(5000)}
        best = {i: [[1, 0.53]] if i < 500 else [[1, 0.62], [2, 0.53]]
                for i in truth}
        best[0] = [[1, 0.54], [2, 0.54]]
        select = v68_frontier.calibrate
        self.assertEqual(select(truth, best, range(500)),
                         {"cutoff": 0.54, "f1": 100.0, "f1_on_the_500_samples": 0.4})
        for i in range(500):
            best[i] = [[1, 0.95]]
        self.assertEqual(select(truth, best, range(500))["cutoff"], 0.54)
        for bad in ([0] * 500, range(501), range(4501, 5001)):
            with self.assertRaises(ValueError):
                select(truth, best, bad)
        for item in ([[1, 0.2], [1, 0.6]], [[1, float("nan")]], [[2, 1.1]]):
            with self.assertRaises(ValueError):
                select(truth, {**best, 1: item}, range(500))
        del best[5]
        with self.assertRaises(ValueError):
            select(truth, best, range(500))

    def test_cutoff_endpoints(self):
        for value in (0.05, 0.95):
            truth = {i: [2] for i in range(5000)}
            best = {i: [[2, value], [1, value - 0.001]] for i in truth}
            result = v68_frontier.calibrate(truth, best, range(500))
            self.assertEqual(result["cutoff"], value)
            self.assertEqual(result["f1"], 100.0)

    def test_score_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "targets.json"
            answers = Path(directory) / "answers.jsonl"
            target.write_text(json.dumps([0] * 250 + [1] * 250))
            rows = [json.dumps({"answer": i // 250, "index": i}) for i in reversed(range(500))]
            answers.write_text("\n".join([json.dumps({"samples": 500}), *rows]))
            cmd = [sys.executable, "-m", "downstream.v68_frontier", "score",
                   "imagenet", str(answers), str(target)]
            self.assertEqual(json.loads(subprocess.check_output(cmd, cwd=ROOT))["score"], 100)
            answers.write_text("\n".join(rows + rows[-1:]))
            self.assertNotEqual(subprocess.run(cmd, cwd=ROOT, capture_output=True, check=False).returncode, 0)

    def test_calibration_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            annotations, subset, best = [folder / item for item in ("annotations", "subset", "best")]
            annotations.write_text(json.dumps({
                "images": [{"id": i} for i in range(5000)],
                "annotations": [{"image_id": i, "category_id": 1} for i in range(5000)],
            }))
            subset.write_text(json.dumps(list(range(500))))
            lines = [json.dumps({"image": i, "best": [[1, .62], [2, .61]]}) for i in range(5000)]
            best.write_text("\n".join(lines))
            cmd = [sys.executable, "-m", "downstream.v68_frontier", "calibrate",
                   str(annotations), str(subset), str(best)]
            self.assertEqual(json.loads(subprocess.check_output(cmd, cwd=ROOT))["cutoff"], .62)
            best.write_text("\n".join(lines + lines[-1:]))
            self.assertNotEqual(subprocess.run(cmd, cwd=ROOT, capture_output=True, check=False).returncode, 0)

    def test_archived_detector_and_dense_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            targets, answers = folder / "targets.json", folder / "answers.json"
            cmd = [sys.executable, "-m", "downstream.v68_frontier", "score",
                   "coco", str(answers), str(targets)]
            targets.write_text(json.dumps([{"id": i, "categories": [1]} for i in range(500)]))
            trial = {"task": "COCO", "answers": [[1]] * 500, "samples": 500, "score": 0}
            answers.write_text(json.dumps(trial))
            output = subprocess.run(cmd, cwd=ROOT, capture_output=True, check=False)
            self.assertEqual(output.returncode, 0, output.stderr)
            self.assertEqual(json.loads(output.stdout)["score"], 100)
            targets.write_text(json.dumps([{"id": 0, "categories": [1]}] * 500))
            self.assertNotEqual(subprocess.run(cmd, cwd=ROOT, capture_output=True, check=False).returncode, 0)
            cmd[4] = "ade20k"
            targets.write_text(json.dumps([
                {"id": str(i), "points": [[.4, .5, int(32 * i + j < 14654)] for j in range(32)]}
                for i in range(500)
            ]))
            answers.write_text(json.dumps({**trial, "task": "ADE20K", "answers": [[1] * 32] * 500}))
            self.assertEqual(json.loads(subprocess.check_output(cmd, cwd=ROOT))["of"], 14654)
            answers.write_text(json.dumps({**trial, "answers": [[1] * 32] * 500}))
            self.assertNotEqual(subprocess.run(cmd, cwd=ROOT, capture_output=True, check=False).returncode, 0)

    def test_selected_detector_threshold_matches_brute_force(self):
        import random
        rng = random.Random(68)
        subset = set(rng.sample(range(5000), 500))
        truth = {i: [1, 3] if i % 7 else [] for i in range(5000)}
        best = {i: [[1, rng.random()], [2, .45 * rng.random()], [3, rng.random()]] for i in truth}

        def f1(ids, cutoff):
            predictions = {i: {k for k, x in best[i] if x >= cutoff} for i in ids}
            return 200 * sum(len(predictions[i].intersection(truth[i])) for i in ids) / sum(
                len(predictions[i]) + len(truth[i]) for i in ids
            )

        other = truth.keys() - subset
        cutoff = max((i / 100 for i in range(5, 96)), key=lambda x: f1(other, x))
        self.assertEqual(v68_frontier.calibrate(truth, best, subset), {
            "cutoff": cutoff, "f1": round(f1(other, cutoff), 2),
            "f1_on_the_500_samples": round(f1(subset, cutoff), 2),
        })

    def test_metadata_cannot_mix_tasks(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.jsonl"
            lines = [json.dumps({"index": i, "answer": 0}) for i in range(500)]
            path.write_text("\n".join([json.dumps({"samples": 500, "task": "SSv2"}), *lines]))
            with self.assertRaises(ValueError):
                v68_frontier._answers(path, "imagenet")
            self.assertEqual(v68_frontier._answers(path, "ssv2"), [0] * 500)

    def test_calibration_accepts_matched_sample_records(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            annotations, subset, best = [folder / item for item in ("annotations", "subset", "best")]
            annotations.write_text(json.dumps({
                "images": [{"id": i} for i in range(5000)],
                "annotations": [{"image_id": i, "category_id": 1} for i in range(5000)],
            }))
            rows = [{"id": i, "categories": [1]} for i in range(500)]
            subset.write_text(json.dumps(rows))
            best.write_text("\n".join(json.dumps({"image": i, "best": [[1, .54], [2, .53]]})
                                      for i in range(5000)))
            cmd = [sys.executable, "-m", "downstream.v68_frontier", "calibrate",
                   str(annotations), str(subset), str(best)]
            result = subprocess.run(cmd, cwd=ROOT, capture_output=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)["cutoff"], .54)
            rows[40]["categories"] = [2]
            subset.write_text(json.dumps(rows))
            self.assertNotEqual(subprocess.run(cmd, cwd=ROOT, capture_output=True, check=False).returncode, 0)
