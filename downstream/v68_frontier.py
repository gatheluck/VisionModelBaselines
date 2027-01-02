"""Score the five v68 reference interfaces and select detector cutoffs offline."""

import argparse
import json
import math
from bisect import bisect_right
from pathlib import Path

from downstream.frontier import _labels

TASKS = ("imagenet", "coco", "ade20k", "nyuv2", "ssv2")
CUTOFFS = tuple(k / 100 for k in range(5, 96))

# Correct decisions in task order, except COCO which stores (2 TP, 2 TP + FP + FN).
# These are archived counts, independent of the rounded table in docs/arxiv68.
COUNTS = {
    "GPT-6.3 Astra": (436, (2624, 2927), 11573, 8937, 384),
    "GPT-5.6 Sol": (391, (2518, 2932), 9876, 7360, 285),
    "DINOv3-7B LP": (429, (2602, 2970), 11719, 8527, 60),
    "DINOv3-7B AP": (439, (2600, 2926), 11868, 8965, 236),
}


def report():
    """Recompute Table 31 in percent from the saved totals."""
    totals = (500, None, 14654, 10000, 500)
    result = {}
    for model, counts in COUNTS.items():
        result[model] = {}
        for task, count, total in zip(TASKS, counts, totals):
            if task == "coco":
                count, total = count
            result[model][task] = round(100 * count / total, 2)
    return result


def depth_answer(a, b):
    """Compare two positive depths in metres using the study's strict tie tests."""
    if not all(math.isfinite(x) and x > 0 for x in (a, b)):
        raise ValueError("Expected positive finite depths")
    gap = abs(a - b)
    if gap < 0.03 or gap / max(a, b) < 0.02:
        return 2
    return int(b < a)


def score(task, answers, targets):
    """Return the integer numerator and denominator on the matched subset."""
    if task not in TASKS or len(answers) != 500 or len(targets) != 500:
        raise ValueError("Expected a known task and 500 answer/target pairs")
    if task in ("imagenet", "ssv2"):
        allowed = range(1000 if task == "imagenet" else 174)
        _labels(answers, allowed)
        _labels(targets, allowed)
        return sum(a == t for a, t in zip(answers, targets)), 500

    numerator = denominator = 0
    for row, truth in zip(answers, targets):
        if task == "coco":
            predicted = set(_labels(row, range(1, 91), unique=True))
            actual = set(_labels(truth, range(1, 91), unique=True))
            numerator += 2 * len(predicted & actual)
            denominator += len(predicted) + len(actual)
            continue
        if task == "ade20k":
            _labels(row, range(1, 151), count=32)
            _labels(truth, range(151), count=32)
        else:
            _labels(row, range(4), count=20)
            _labels(truth, range(3), count=20)
        for guess, label in zip(row, truth):
            if task == "ade20k" and label == 0:
                continue
            numerator += guess == label
            denominator += 1
    if not denominator or (task == "ade20k" and denominator != 14654):
        raise ValueError("Invalid number of decisions for the matched subset")
    return numerator, denominator


def _ids(items, size):
    if (len(items) != size or any(type(i) is not int or i < 0 for i in items)
            or len(set(items)) != size):
        raise ValueError(f"Expected {size} distinct integer IDs")
    return set(items)


def calibrate(truth, best, subset):
    """Select the first maximum on the complement, then score the 500 samples."""
    images = _ids(truth, 5000)
    held = _ids(subset, 500)
    if images != _ids(best, 5000) or not held <= images:
        raise ValueError("The calibration and prediction IDs do not align")

    # A prediction contributes to every grid point up to and including its score.
    # Bin once, then accumulate downwards instead of rescanning every detection.
    def curve(ids):
        hits = [0] * len(CUTOFFS)
        predicted = [0] * len(CUTOFFS)
        positives = 0
        for image in ids:
            target = set(_labels(truth[image], range(1, 91), unique=True))
            positives += len(target)
            seen = set()
            for category, confidence in best[image]:
                if (type(category) is not int or category not in range(1, 91)
                        or category in seen or type(confidence) not in (float, int)
                        or not 0 <= confidence <= 1):
                    raise ValueError("Expected one finite best score per category")
                seen.add(category)
                stop = bisect_right(CUTOFFS, confidence)
                if stop:
                    predicted[stop - 1] += 1
                    hits[stop - 1] += category in target
        if not positives:
            raise ValueError("Expected positive labels on both splits")
        for i in range(len(CUTOFFS) - 2, -1, -1):
            hits[i] += hits[i + 1]
            predicted[i] += predicted[i + 1]
        return [200 * tp / (p + positives) for tp, p in zip(hits, predicted)]

    validation = curve(images - held)
    index = validation.index(max(validation))
    return {"cutoff": CUTOFFS[index], "f1": round(validation[index], 2),
            "f1_on_the_500_samples": round(curve(held)[index], 2)}


def _records(path, key, field, expected_task=None):
    result = {}
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream):
            row = json.loads(line)
            if line_number == 0 and key == "index" and key not in row and row.get("samples") == 500:
                if row.get("task", expected_task).lower() != expected_task:
                    raise ValueError("Incorrect answer task")
                continue
            if row[key] in result:
                raise ValueError("Repeated identifier")
            result[row[key]] = row[field]
    return result


def _answers(path, task):
    # DINOv3 summaries contain ordered answer arrays. The raw responses
    # instead have one indexed answer per line and may start with metadata.
    with path.open(encoding="utf-8") as stream:
        try:
            item = json.load(stream)
        except json.JSONDecodeError:
            item = None
    expected = "imagenet-1k" if task == "imagenet" else task
    if isinstance(item, dict) and "answers" in item:
        if item.get("samples") != 500 or item.get("task", "").lower() != expected:
            raise ValueError("Incorrect summary task or sample count")
        return item["answers"]
    rows = _records(path, "index", "answer", expected)
    if _ids(rows, 500) != set(range(500)):
        raise ValueError("Indices must cover 0 to 499")
    return [rows[i] for i in range(500)]


def _targets(path, task):
    rows = json.loads(path.read_text())
    if not isinstance(rows, list) or len(rows) != 500:
        raise ValueError("Expected 500 ordered targets")
    if isinstance(rows[0], dict):
        if len({r["id"] for r in rows}) != 500:
            raise ValueError("Repeated sample identifiers")
        if task == "coco":
            return [r["categories"] for r in rows]
        if task == "ade20k":
            return [[label for _, _, label in r["points"]] for r in rows]
        raise ValueError("Supply an ordered list of labels for this task")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode")
    scoring = modes.add_parser("score")
    scoring.add_argument("task", choices=TASKS)
    scoring.add_argument("answers", type=Path)
    scoring.add_argument("targets", type=Path)
    tuning = modes.add_parser("calibrate")
    tuning.add_argument("annotations", type=Path)
    tuning.add_argument("subset", type=Path)
    tuning.add_argument("predictions", type=Path)
    args = parser.parse_args()
    try:
        if args.mode == "score":
            num, den = score(args.task, _answers(args.answers, args.task),
                             _targets(args.targets, args.task))
            result = {"correct": num, "of": den, "score": round(100 * num / den, 2)}
        elif args.mode == "calibrate":
            annotations = json.loads(args.annotations.read_text())
            truth = {i: set() for i in _ids([r["id"] for r in annotations["images"]], 5000)}
            for row in annotations["annotations"]:
                truth[row["image_id"]].add(row["category_id"])
            subset = json.loads(args.subset.read_text())
            if not isinstance(subset, list) or len(subset) != 500:
                raise ValueError("Expected 500 matched image IDs")
            if isinstance(subset[0], dict):
                for sample in subset:
                    categories = _labels(sample["categories"], range(1, 91), unique=True)
                    if set(categories) != truth[sample["id"]]:
                        raise ValueError("Matched labels differ from the supplied annotations")
                subset = [sample["id"] for sample in subset]
            result = calibrate({i: list(v) for i, v in truth.items()},
                               _records(args.predictions, "image", "best"), subset)
        else:
            result = report()
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
