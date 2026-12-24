"""ImageNet probe training with real ImageFolder input and a tiny frozen encoder."""
import random
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    import torch
    from PIL import Image
    from torchvision import transforms as T
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "needs torch, torchvision, Pillow and numpy")
class ProbeImages(unittest.TestCase):
    def setUp(self):
        from downstream import probe_images
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        self.api = probe_images
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.image = Image.fromarray(np.random.default_rng(4).integers(
            0, 256, (276, 317, 3), dtype="uint8"))

    def images(self):
        for split, n in (("train", 9), ("val", 5)):
            for i in range(n):
                folder = self.root / split / str(i % 2)
                folder.mkdir(parents=True, exist_ok=True)
                self.image.crop((i, i, 306, 265)).save(folder / f"{i}.png")

    def test_transforms(self):
        for train in (True, False):
            transform = self.api.image_transform(train)
            for seed in range(4):
                torch.manual_seed(seed)
                if train:
                    box = T.RandomResizedCrop.get_params(self.image, (0.08, 1), (0.75, 4/3))
                    image = T.functional.resized_crop(self.image, *box, (224, 224))
                    if torch.rand(1).item() < 0.5:
                        image = T.functional.hflip(image)
                else:
                    image = T.functional.center_crop(T.functional.resize(self.image, 256), 224)
                expected = T.functional.normalize(T.functional.to_tensor(image),
                                                  (.485, .456, .406), (.229, .224, .225))
                torch.manual_seed(seed)
                self.assertTrue(torch.equal(transform(self.image), expected))

    def test_validation_preserves_four_image_groups(self):
        ids = self.api.validation_indices
        self.assertEqual(list(ids(20, 0, 2)), [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19])
        self.assertEqual(list(ids(20, 1, 2)), [4, 5, 6, 7, 12, 13, 14, 15])
        self.assertEqual(list(ids(20, 1, 2, final=True)), list(range(20)))
        with self.assertRaises(ValueError):
            ids(20, 2, 2)

    def test_sampler_plan_and_steps(self):
        for workers in (2, 8):
            loader = self.api.training_loader(range(1281167), workers, 3, 8)
            self.assertEqual((loader.num_workers, loader.batch_size, len(loader)),
                             (workers, 32, 5004))
            self.assertTrue(loader.pin_memory)
            self.assertEqual(loader.sampler.num_samples, 160146)
            for epoch in (0, 1):
                loader.sampler.set_epoch(epoch)
                expected = torch.randperm(1281167, generator=torch.Generator().manual_seed(epoch))
                self.assertEqual(next(iter(loader.batch_sampler)), expected[3:256:8].tolist())
        with self.assertRaises(ValueError):
            self.api.training_loader(range(1281167), 3, 0, 8)

    def test_smoke_and_guards(self):
        self.images()
        encoder = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(),
                                      torch.nn.Linear(3, 5))
        calls = []
        encoder.register_forward_hook(
            lambda net, args, out: calls.append((len(out), net.training, out.requires_grad)))
        initial = encoder[-1].weight.detach().clone()
        train = self.api.train_probes
        with self.assertRaisesRegex(ValueError, "eight"):
            train(self.root, encoder, 5, 2)
        with self.assertRaisesRegex(ValueError, "frozen"):
            train(self.root, encoder, 5, 2, smoke=True)
        encoder.requires_grad_(False)
        model, history = train(self.root, encoder, 5, 2, smoke=True)
        self.assertEqual(calls, [(4, False, False)] * 3 + [(1, False, False)])
        self.assertTrue(torch.equal(initial, encoder[-1].weight))
        self.assertEqual(len(history), 1)
        self.assertEqual(set(history[0]), {"l2", "bn", "l2bn"})
        for key, score in history[0].items():
            self.assertEqual(score["n"], 5)
            self.assertTrue(0 <= score["top1"] <= score["top5"])
            self.assertLessEqual(score["top5"], 100)
            self.assertGreater(model.heads[key].weight.abs().sum().item(), 0)
        self.assertTrue(all(int(norm.num_batches_tracked) == 2 for norm in model.norms.values()))
        (self.root / "val" / "1").rename(self.root / "val" / "2")
        with self.assertRaisesRegex(ValueError, "classes"):
            train(self.root, encoder, 5, 2, smoke=True)

    def test_validation_restores_rng_and_weights_partial_batch(self):
        def predict(x):
            random.random()
            np.random.random()
            torch.rand(1)
            return {"l2": x, "bn": x, "l2bn": x}

        logits = torch.tensor([[1., 2., 3., 4., 5., 6.]]).repeat(5, 1)
        labels = torch.tensor([5, 5, 5, 0, 1])
        seed = torch.random.get_rng_state(), random.getstate(), np.random.get_state()
        result = self.api.validate(predict, [(logits[:4], labels[:4]), (logits[4:], labels[4:])],
                                   torch.device("cpu"), 5)
        self.assertEqual(result["l2"], dict(n=5, top1=60., top5=80.))
        self.assertTrue(torch.equal(seed[0], torch.random.get_rng_state()))
        self.assertEqual(seed[1], random.getstate())
        np.testing.assert_equal(seed[2], np.random.get_state())
        with self.assertRaisesRegex(ValueError, "count"):
            self.api.validate(predict, [(logits, labels)], torch.device("cpu"), 10)

    def test_seeded_factory_and_rank_mean(self):
        from unittest.mock import patch
        self.images()
        observed = []

        def create():
            observed.append(torch.initial_seed())
            return torch.nn.Sequential(torch.nn.AdaptiveMaxPool2d(1), torch.nn.Flatten())

        self.api.train_probes(self.root, create, 3, 8, smoke=True)
        self.assertEqual(observed, [0])
        parameter = torch.nn.Parameter(torch.ones(1))
        parameter.grad = torch.tensor([3.])
        with patch("torch.distributed.all_reduce", side_effect=lambda t: t.add_(13)):
            self.api.average_gradients([parameter], 8)
        self.assertEqual(parameter.grad.item(), 2)

    def test_final_replicated_counts(self):
        from unittest.mock import patch
        logits = torch.arange(6).float().repeat(2, 1)
        batches = [(logits, torch.tensor([0, 5]))]

        def predict(x):
            return dict(l2=x, bn=x, l2bn=x)

        with patch("torch.distributed.is_initialized", return_value=True), \
             patch("torch.distributed.all_reduce", side_effect=lambda t: t.mul_(8)):
            scores = self.api.validate(predict, batches, torch.device("cpu"), 2, replicas=8)
            self.assertEqual(scores["l2bn"], dict(n=2, top1=50., top5=50.))
            with self.assertRaisesRegex(ValueError, "count"):
                self.api.validate(predict, batches, torch.device("cpu"), 2)
        logits[1, 2] = float("nan")
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            self.api.validate(predict, batches, torch.device("cpu"), 2)
