"""Independent small-input checks for Theta extraction and frozen probes."""

import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import Mock


class Replay(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec("downstream.theta_replay"),
                             "missing weight-space replay")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch required")
    def test_pool(self):
        import torch
        from downstream.theta_replay import encode
        windows = [SimpleNamespace(mask=torch.tensor(m, dtype=torch.bool)) for m in
                   ([[1, 1], [0, 0]], [[1, 0], [0, 1]])]
        pipe = Mock()
        pipe.prepare_state.return_value = windows
        code = [torch.tensor([[1.], [float("nan")]]), torch.tensor([[2.], [9.]])]
        pipe.encode.return_value = SimpleNamespace(latents=code, state_dict="packed")
        with self.assertRaises(ValueError):
            encode(pipe, "net")
        def result():
            return encode(pipe, "net", layout=(2, 4, 3, 1))
        self.assertEqual(result().item(), 4)
        pipe.encode.assert_called_with("net", lape=None, batch_size=1)
        pipe.prepare_state.assert_called_with("packed", lape=None)
        code[0] = code[0].double()
        with self.assertRaises(ValueError):
            result()
        code[0] = code[0].float()
        code[0][0] = float("nan")
        with self.assertRaises(ValueError):
            result()
        code.pop()
        with self.assertRaises(ValueError):
            result()

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy required")
    def test_held_run(self):
        import numpy as np
        from downstream.theta_replay import displacement
        x = np.random.default_rng(55).normal(size=(5, 3, 6))
        y = x[:, ::-1].copy()
        result = displacement(x, y)
        self.assertEqual(result["nearest_own_target"], [5, 5, 5])
        np.testing.assert_allclose(result["projection"], [1, 0, -1], atol=1e-12)
        # Fit a primal ridge separately for each training set.
        readings = []
        for i in range(5):
            train = np.delete(x, i, axis=0).reshape(-1, 6)
            centered = train - train.mean(0)
            reg = np.linalg.norm(centered)**2 / len(train)
            w = np.linalg.solve(centered.T @ centered + reg*np.eye(6),
                                centered.T @ np.tile([-100, 0, 100], 4))
            readings.append(200 + (y[i] - train.mean(0)) @ w)
        np.testing.assert_allclose(result["probe"], np.mean(readings, axis=0))
        np.testing.assert_allclose(result["fraction"][0], 1)
        for bad in [y[:-1], y * 0, y * np.nan]:
            with self.assertRaises(ValueError):
                displacement(x, bad)
        x[:, 2] = x[:, 0]
        with self.assertRaises(ValueError):
            displacement(x, y)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy required")
    def test_distances(self):
        import numpy as np
        from downstream import theta_replay as replay
        self.assertTrue(hasattr(replay, "distances"), "missing Appendix H.4 distances")
        x = np.array([[[1., 0.], [1., 1.], [0., 2.]]]*3)
        y = x.copy()
        y[:, 0] = [-1., 0.]
        y[2, 0] = x[2, 2]
        ratios = replay.distances(x, y, x)
        self.assertAlmostEqual(ratios["to_target_cosine"], 1.)
        self.assertAlmostEqual(ratios["to_target_euclidean"], 1.)
        self.assertAlmostEqual(ratios["to_control_cosine"], 2.)
        y[:2, 0] = [0., 1.]
        ratios = replay.distances(x, y, x)
        self.assertAlmostEqual(ratios["to_target_cosine"], 0.)
        self.assertAlmostEqual(ratios["to_target_euclidean"], 1 / 5**.5)
        x[0, 2] = [2., 0.]
        with self.assertRaises(ValueError):
            replay.distances(x, y, x)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy required")
    def test_report_cli(self):
        import numpy as np
        import json
        from pathlib import Path
        import subprocess
        import tempfile
        import sys
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder) / "copies.npz"
            x = np.random.default_rng(99).normal(size=(24, 3, 128))
            copies = dict(original=x, full=x[:, ::-1], full_inv=x[:, ::-1],
                          shrink=x, control=x, full_half=x, full_2x=np.roll(x, 1, axis=0))
            np.savez(data, **copies)
            command = [sys.executable, "-m", "downstream.theta_replay", "report", str(data)]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(result.stdout.strip(), "Table 2 report is missing")
            report = json.loads(result.stdout)
            self.assertAlmostEqual(report["full"]["distances"]["to_control_cosine"], 1.)
            self.assertEqual(report["full"]["nearest_own_target"], [24]*3)
            self.assertEqual(report["full_2x"]["nearest_other_epoch"][1], [0, 24, 0])
            self.assertEqual(report["control"]["projection"], [0., 0., 0.])
            copies["original"] = x[:23]
            np.savez(data, **copies)
            error = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(error.returncode, 0)
            self.assertIn("24 runs", error.stderr)

    @unittest.skipUnless(importlib.util.find_spec("timm"), "timm required")
    def test_transform(self):
        import torch
        from timm.models.vision_transformer import VisionTransformer
        from downstream import theta_replay as replay
        self.assertTrue(hasattr(replay, "transform"))
        state = VisionTransformer(img_size=16, patch_size=8, embed_dim=16, depth=1,
                                  num_heads=2, num_classes=0).state_dict()
        keys = ["blocks.0.attn.proj.weight", "blocks.0.norm1.weight", "blocks.0.attn.qkv.weight"]
        original = [state[k].double().clone() for k in keys]
        for arm, scales in [("shrink", [.646,1,1]), ("control", [.646]*3),
                            ("full", [.646,1/.646,.646]), ("full_inv", [1/.646,.646,1/.646]),
                            ("full_half", [.5,2,.5]), ("full_2x", [2,.5,2])]:
            copy = replay.transform(state, arm)
            for k, value, factor in zip(keys, original, scales):
                torch.testing.assert_close(copy[k], value * factor)
                self.assertTrue(torch.equal(state[k].double(), value))
        with self.assertRaises(ValueError):
            replay.transform(state, "invalid")

    @unittest.skipUnless(importlib.util.find_spec("timm"), "timm required")
    def test_extract_cli(self):
        from unittest.mock import patch
        import numpy as np
        import tempfile
        import torch
        from pathlib import Path
        from downstream import theta_replay as replay
        self.assertTrue(hasattr(replay, "main"), "no extraction command")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            output = root / "out.npy"
            state = root / "input.pt"
            model = torch.nn.Linear(2, 1)
            torch.save(model.state_dict(), state)
            vendor = Mock()
            vendor.WeightSpacePipeline.from_pretrained.return_value.to.return_value = pipeline = Mock()
            vector = np.arange(128, dtype=np.float32)
            argv = ["theta_replay", "extract", str(root), str(state), str(output)]
            for backend in (torch.backends.cudnn, torch.backends.cuda.matmul):
                self.addCleanup(setattr, backend, "allow_tf32", backend.allow_tf32)
            with patch("sys.argv", argv), patch("torch.manual_seed"), patch("torch.set_num_threads"), \
                    patch("timm.create_model", return_value=model), patch.dict("sys.modules", theta=vendor), \
                    patch.object(replay, "encode", return_value=vector) as apply:
                replay.main()
                apply.assert_called_once_with(pipeline, model)
                options = vendor.WeightSpacePipeline.from_pretrained.call_args.kwargs
                self.assertTrue(options["local_files_only"])
                self.assertFalse(options["use_amp"])
                self.assertEqual(options["torch_dtype"], torch.float32)
                with self.assertRaises(FileExistsError):
                    replay.main()
                np.testing.assert_array_equal(np.load(output), vector)
