"""Exercise the training command on frozen features without any downloads."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

try:
    import numpy as np
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "needs NumPy and PyTorch")
class ReadoutCLI(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.rng = np.random.default_rng(904)
        self.cache()

    def cache(self, dense=False, depth=False):
        for split, count in [('train', 11), ('val', 5)]:
            x = self.rng.normal(size=(count, 2, 2, 4) if dense else (count, 4))
            if split == 'val':
                x += 10
            y = np.arange(count) % 2
            if dense:
                y = np.tile(y[:, None, None], (1, 8, 8))
                if depth:
                    y = y.astype('float32')[:, None] + 1
                    y[:, :, 0] = 0
                else:
                    y[:, 0] = 255
            np.save(self.root / (split + '_x.npy'), x.astype('float32'))
            np.save(self.root / (split + '_y.npy'), y)

    def launch(self, *args):
        from downstream.readout_cli import main
        return main([*args, '--cache', str(self.root), '--out', str(self.root / 'run')])

    def test_cli_matches_both_ssv2_updates(self):
        cmd = [sys.executable, '-m', 'downstream.readout_cli', 'ssv2',
               '--cache', str(self.root), '--out', str(self.root / 'run'), '--smoke']
        completed = subprocess.run(cmd, capture_output=True, text=True,
                                   cwd=Path(__file__).resolve().parents[1])
        self.assertEqual(completed.returncode, 0, completed.stderr)
        folder = self.root / 'run'
        report = json.loads((folder / 'metrics.json').read_text())
        self.assertTrue(report['smoke'])
        self.assertEqual(report['updates'], 2)
        self.assertEqual(report['statistics_count'], 11)
        state = torch.load(folder / 'heads.pt', map_location='cpu', weights_only=True)
        x, y = [torch.from_numpy(np.load(self.root / ('train_' + k + '.npy'))) for k in ('x','y')]
        order = torch.randperm(11, generator=torch.Generator().manual_seed(0))
        for name in ('raw','standardize'):
            torch.manual_seed(0)
            head = torch.nn.Linear(4, 174)
            torch.nn.init.normal_(head.weight, std=.01)
            torch.nn.init.zeros_(head.bias)
            opt = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.01)
            z = x if name == 'raw' else ((x - x.double().mean(0).float()) /
                                        (x.double().var(0, unbiased=False) + 1e-6).sqrt().float())
            for i in order.split(8):
                opt.zero_grad()
                torch.nn.functional.cross_entropy(head(z[i]), y[i]).backward()
                opt.step()
            torch.testing.assert_close(state[name+'.weight'], head.weight, atol=1e-7, rtol=1e-6)
            self.assertIn(name, report['scores'])
        with self.assertRaises(FileExistsError):
            self.launch('ssv2', '--smoke')

    def test_three_heads_and_drop_last(self):
        self.launch('imagenet', '--smoke')
        report = json.loads((self.root/'run/metrics.json').read_text())
        self.assertEqual(set(report['scores']), {'bn','l2','l2bn'})
        self.assertEqual(report['updates'], 1)
        self.assertEqual(report['validation_count'], 5)

    def test_segmentation_ignores_void(self):
        self.cache(dense=True)
        self.launch('ade20k','--smoke')
        report = json.loads((self.root/'run/metrics.json').read_text())
        self.assertEqual(report['statistics_count'], 44)
        self.assertEqual(report['validation_count'], 280)
        self.assertEqual(report['metric'], 'miou_percent')

    @unittest.skipUnless(importlib.util.find_spec("h5py"), "depth dependencies required")
    def test_depth_pools_valid_pixels(self):
        self.cache(dense=True, depth=True)
        self.launch('nyuv2','--smoke')
        report = json.loads((self.root/'run/metrics.json').read_text())
        self.assertEqual(report['validation_count'], 280)
        self.assertEqual(report['metric'], 'rmse_m')
        self.assertGreater(report['scores']['raw'], 0)

    def test_rejects_invalid_labels_and_features(self):
        for bad in [np.array([0,1,174,2,3]), np.array([0.,1.,1.,2.,3.])]:
            np.save(self.root/'val_y.npy', bad)
            with self.assertRaises(ValueError):
                self.launch('ssv2','--smoke')
        self.cache()
        np.save(self.root/'train_x.npy', np.full((11,4),np.nan,dtype='float32'))
        with self.assertRaises(ValueError):
            self.launch('ssv2','--smoke')
        self.assertFalse((self.root/'run/metrics.json').exists())

    def test_debug_data_cannot_claim_full_run(self):
        with self.assertRaisesRegex(ValueError, 'split'):
            self.launch('ssv2')

    def test_second_seed_changes_shared_order_and_initialization(self):
        from downstream.readout_cli import run
        states = []
        from unittest.mock import patch
        for i, seed in enumerate([0, 1, 1]):
            folder = self.root / str(i)
            with patch.object(torch, 'randperm', side_effect=lambda n, **kw: torch.arange(n)):
                result = run('ssv2', self.root, folder, True, 'cpu', seed)
            self.assertEqual(result['seed'], seed)
            states.append(torch.load(folder / 'heads.pt', weights_only=True))
        for key in states[0]:
            self.assertTrue(torch.equal(states[1][key], states[2][key]))
        self.assertFalse(torch.equal(states[0]['raw.weight'], states[1]['raw.weight']))

    def test_metrics_pool_before_reduction(self):
        from downstream.readout_cli import _metric, _score
        pred = torch.tensor([[[[2., 4.]]], [[[5., 8.]]]])
        truth = torch.tensor([[[[0., 1.]]], [[[4., 6.]]]])
        total, n = _score("nyuv2", pred, truth)
        self.assertAlmostEqual(_metric("nyuv2", total, n), (14 / 3)**.5)
        labels = torch.tensor([[[0, 0, 255]], [[1, 1, 1]]])
        logits = torch.tensor([[[[1., 0., 1.]], [[0., 1., 0.]]],
                               [[[0., 0., 0.]], [[1., 1., 1.]]]])
        table, n = _score("ade20k", logits, labels)
        self.assertEqual(n, 5)
        self.assertAlmostEqual(_metric("ade20k", table, n), 62.5)
        with self.assertRaises(ValueError):
            _metric("nyuv2", total, 0)


class ExperimentGuide(unittest.TestCase):
    def test_revised_guide_reaches_commands_and_results(self):
        docs = Path(__file__).resolve().parents[1] / 'docs'
        guide = (docs/'ARXIV_54.md').read_text()
        for page in ('READOUT_CLI.md','READOUT_DIAGNOSTICS.md','NORM_CONTROLS.md',
                     'INTERVENTION_CLI.md','WEIGHT_FEATURES.md','WEIGHT_UNCERTAINTY.md',
                     'arxiv54/interventions.csv'):
            self.assertIn('](' + page + ')', guide)
            self.assertTrue((docs / page).is_file())
