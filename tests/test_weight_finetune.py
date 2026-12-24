"""Compare the five-epoch adaptation with a separate two-batch reference."""
import importlib.util
import math
import unittest


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("torch", "timm", "torchvision")),
                     "torch and timm required")
class FineTune(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec("downstream.weight_finetune"),
                             "the paired fine-tuning implementation is missing")

    def test_updates(self):
        import torch
        from copy import deepcopy
        from downstream.weight_finetune import fit
        x = torch.tensor([[1., 2.], [-2., 1.]])
        y = torch.tensor([1, 0])
        batches = [(x, y), (x + 1, y)]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(127)
            model = torch.nn.Sequential(torch.nn.Linear(2, 3), torch.nn.Linear(3, 2))
        expected = deepcopy(model)
        history = fit(model, batches, [(x, y)], device="cpu")
        opt = torch.optim.AdamW(expected.parameters(), weight_decay=.05)
        for i in range(10):
            images, labels = batches[i % 2]
            opt.param_groups[0]["lr"] = (5e-5, 1e-4)[i] if i < 2 else (
                5e-5 * (1 + math.cos((i - 2) * math.pi / 8)))
            opt.zero_grad()
            torch.nn.functional.cross_entropy(expected(images), labels).backward()
            opt.step()
        for a, b in zip(model.parameters(), expected.parameters()):
            torch.testing.assert_close(a, b, atol=1e-7, rtol=0)
        self.assertEqual([r["epoch"] for r in history], [1, 2, 3, 4, 5])
        self.assertEqual(history[-1]["val_top1"], 50 * int((expected(x).argmax(1) == y).sum()))
        with self.assertRaises(ValueError):
            fit(model, [], batches, device="cpu")

    def test_backbone_and_perturbation(self):
        import torch
        from timm.models.vision_transformer import VisionTransformer
        from downstream.weight_finetune import prepare, check_equivalence
        def tiny(classes):
            return VisionTransformer(img_size=16, patch_size=8, embed_dim=16, depth=1,
                                     num_heads=2, num_classes=classes)
        state = tiny(0).state_dict()
        before = state["cls_token"].clone()
        for arm in ("orig", "resid0.25", "resid4", "resid16", "lngain"):
            net, error = prepare(state, arm, factory=tiny, size=16)
            self.assertEqual(net.head.out_features, 100)
            self.assertFalse(net.head.weight.count_nonzero() or net.head.bias.count_nonzero())
            self.assertLess(error, 1e-9)
        self.assertTrue(torch.equal(before, state["cls_token"]))
        with self.assertRaises(ValueError):
            prepare(state, "resid2", factory=tiny, size=16)
        with self.assertRaises(ValueError):
            check_equivalence(tiny(0), state, tiny(0).state_dict(), 1., 16)

    def test_loaders(self):
        import torch
        from unittest.mock import patch
        from pathlib import Path
        from torchvision import transforms
        from downstream.weight_finetune import loaders

        class Dataset:
            def __init__(self, root, transform):
                self.train = root.name == "train"
                self.transform = transform
                self.classes = list(range(100))

            def __len__(self):
                return 50000 if self.train else 10000

        with patch("torchvision.datasets.ImageFolder", Dataset):
            train, val = loaders(Path("."), 1)
        self.assertEqual((len(train), len(val)), (390, 40))
        self.assertIsInstance(train.sampler, torch.utils.data.RandomSampler)
        self.assertIsInstance(val.sampler, torch.utils.data.SequentialSampler)
        self.assertEqual(train.generator.initial_seed(), 1)
        self.assertEqual(train.dataset.transform.transforms[0].scale, (.5, 1.))
        self.assertIsInstance(val.dataset.transform.transforms[0], transforms.Resize)
        with patch("torchvision.datasets.ImageFolder", return_value=val.dataset):
            with self.assertRaises(ValueError):
                loaders(Path("."), 0)

    def test_cli(self):
        import json
        from pathlib import Path
        import tempfile
        from unittest.mock import patch
        import torch
        from timm.models.vision_transformer import VisionTransformer
        from downstream import weight_finetune as ft

        def tiny(classes):
            return VisionTransformer(img_size=16, patch_size=8, embed_dim=16, depth=1,
                                     num_heads=2, num_classes=classes)
        prepare, fit = ft.prepare, ft.fit
        batches = [(torch.ones(2, 3, 16, 16), torch.tensor([0, 1]))]
        with tempfile.TemporaryDirectory() as tmp:
            state, output = Path(tmp) / "tiny.pt", Path(tmp) / "scores.json"
            torch.save(tiny(0).state_dict(), state)
            argv = ["train", str(state), tmp, str(output), "--method", "fixture",
                    "--arm", "resid4", "--seed", "0"]
            with patch("sys.argv", argv), patch.object(ft, "loaders", return_value=(batches, batches)), \
                    patch.object(ft, "prepare", lambda s, a: prepare(s, a, factory=tiny, size=16)), \
                    patch.object(ft, "fit", lambda *args, **kw: fit(*args, device="cpu", **kw)):
                ft.main()
                raw = output.read_bytes()
                result = json.loads(raw)
                self.assertEqual(result["arm"], "resid4")
                self.assertEqual(result["history"][4]["val_top1"], result["final_top1"])
                with self.assertRaises(SystemExit), patch("sys.stderr"):
                    ft.main()
                self.assertEqual(output.read_bytes(), raw)
                argv[3] = str(Path(tmp) / "extended.json")
                argv[-1] = "2"
                argv.extend(["--epochs", "15", "--lr", "5e-5"])
                ft.main()
                longer = json.loads(Path(argv[3]).read_text())
                self.assertEqual((longer["seed"], longer["lr"], len(longer["history"])),
                                 (2, .00005, 15))

    def test_controls(self):
        import torch
        from downstream import weight_finetune as ft
        from timm.models.vision_transformer import VisionTransformer

        def tiny(classes):
            return VisionTransformer(img_size=16, patch_size=8, embed_dim=16, depth=12,
                                     num_heads=2, num_classes=classes)
        state = tiny(0).state_dict()
        self.assertTrue(hasattr(ft, "optimizer"), "missing separate learning rates")
        net, _ = ft.prepare(state, "lrwrites4", factory=tiny, size=16)
        opt = ft.optimizer(net, .0001, slow_writes=True)
        by_param = {id(p): group for group in opt.param_groups for p in group["params"]}
        self.assertEqual(sum(g["lr"] == .000025 for g in by_param.values()), 52)
        for key, p in net.named_parameters():
            group = by_param[id(p)]
            slow = (key in ("pos_embed", "cls_token") or key.startswith("patch_embed.")
                    or ".attn.proj." in key or ".mlp.fc2." in key)
            self.assertEqual(group["lr"], .000025 if slow else .0001)
            self.assertEqual(group["weight_decay"], .05)
            self.assertEqual(group["eps"], 1e-8)
        with self.assertRaises(ValueError):
            ft.optimizer(torch.nn.Linear(2, 3), .0001, slow_writes=True)
        with torch.no_grad():
            x = torch.randn(2, 3, 16, 16)
            original = net.forward_features(x)
            adjusted, _ = ft.prepare(state, "resid4eps", factory=tiny, size=16)
            self.assertEqual(adjusted.norm.eps, net.norm.eps * 16)
            torch.testing.assert_close(original, adjusted.forward_features(x), rtol=0, atol=0)
            canon, err = ft.prepare(state, "canon", factory=tiny, size=16)
            self.assertLess(err, 1e-9)
            self.assertAlmostEqual(float(canon.patch_embed.proj.weight.norm()), 26.66, places=4)

    def test_long_schedule(self):
        import torch
        from downstream import weight_finetune as ft
        from inspect import signature
        self.assertIn("epochs", signature(ft.fit).parameters)
        a = torch.nn.Linear(2, 2)
        b = torch.nn.Linear(2, 2)
        b.load_state_dict(a.state_dict())
        batch = [(torch.ones(2, 2), torch.tensor([0, 1]))]
        history = ft.fit(a, batch, batch, device="cpu", epochs=15, lr=.00005)
        self.assertEqual(history[-1]["epoch"], 15)
        ref = torch.optim.AdamW(b.parameters(), weight_decay=.05)
        for i in range(15):
            ref.param_groups[0]["lr"] = 5e-5 if not i else 2.5e-5*(1+math.cos((i-1)*math.pi/14))
            ref.zero_grad()
            torch.nn.functional.cross_entropy(b(batch[0][0]), batch[0][1]).backward()
            ref.step()
        for p, q in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(p, q, rtol=0, atol=1e-7)
