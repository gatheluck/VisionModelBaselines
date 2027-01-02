"""Current adaptation panel, tested via the documented CLI."""

import csv
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"


class Comparisons(unittest.TestCase):
    def test_complete_panel(self):
        paths = DOCS.parent / "configs" / "figure3-lora-v68.example.json"

        def label(name):
            return name.lower().replace("ω", "omega").replace(" ", "").replace("-", "")

        models = {
            label(Path(path).name): model
            for model, path in json.loads(paths.read_text())["encoders"].items()
        }
        with (DOCS / "arxiv68/unified.csv").open() as f:
            expected = {
                (models[label(m)], t.lower().split("-")[0], p.lower()): dict(
                    mean=v, sd=s
                )
                for m, t, p, v, s, _ in list(csv.reader(f))[1:]
                if p in ("LoRA", "DPT")
            }
        out = self.report({"revision": "v68", "cells": []})
        actual = {
            (r["model"], r["task"], r["track"]): r["expected"] for r in out["cells"]
        }
        self.assertEqual(len(actual), 28)
        self.assertEqual(actual, expected)
        self.assertEqual(out["revision"], "v68")

    def report(self, data, error=False):
        with tempfile.TemporaryDirectory() as d:
            config, out = Path(d) / "plan.json", Path(d) / "result.json"
            config.write_text(
                json.dumps({"schema": "portable_figure3_comparison_v1", **data})
            )
            run = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "downstream.revised_reporting",
                    "--config",
                    str(config),
                    "--out",
                    str(out),
                ],
                capture_output=True,
                text=True,
            )
            if error:
                self.assertNotEqual(run.returncode, 0)
                self.assertFalse(out.exists())
                self.assertIn("ValueError", run.stderr)
            else:
                self.assertEqual(run.returncode, 0, run.stderr)
                return json.loads(out.read_text())

    def test_invalid_input(self):
        self.report(
            {
                "revision": "v68",
                "cells": [dict(model="raev2_k7", task="coco", track="lora", runs=[])],
            },
            True,
        )
        self.report({"revision": "v69", "cells": []}, True)
        self.assertEqual(
            len(self.report({"revision": "v54", "cells": []})["cells"]), 35
        )

    def test_documented_plan(self):
        text = (DOCS / "LORA_FULL_REPRODUCTION.md").read_text()
        (plan,) = [
            json.loads(x)
            for x in re.findall(r"```json\n(.*?)\n```", text, re.S)
            if "portable_figure3_comparison_v1" in x
        ]
        self.assertEqual(len(self.report(plan)["cells"]), 28)
