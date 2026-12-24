"""Check H.9 controls and H.10 scale comparisons on small ViTs."""
import unittest

from tests.test_directed import split, merge
from tests.test_weight_features import torch, fixture, predict


@unittest.skipIf(torch is None, "requires torch")
class Controls(unittest.TestCase):
    def setUp(self):
        from downstream import directed
        self.d = directed
        self.s = fixture()

    def test_plan(self):
        self.assertTrue(hasattr(self.d, "control_plan"))
        seen = set()
        for size in ("200M", "1B", "3B"):
            for past in (False, True):
                plan = self.d.control_plan(size, past)
                self.assertEqual(plan[-1], ("mean", None))
                self.assertEqual([k for k, _ in plan[:-1]],
                                 ["sign"]*20 + ["permute"]*20 + ["scalar"]*20)
                seeds = [s for _, s in plan[:-1]]
                self.assertFalse(seen.intersection(seeds))
                seen.update(seeds)
        self.assertEqual(seen, {2026121900 + i*100+j for i in range(6) for j in range(60)})
        self.assertEqual(plan[0], ("sign", 2026122400))
        with self.assertRaises(ValueError):
            self.d.control_plan("missing", True)

    def test_draws(self):
        self.assertTrue(hasattr(self.d, "control"))
        orbit = self.d.Orbit(self.s)
        with torch.no_grad():
            for p in orbit.parameters():
                p.copy_(torch.linspace(-.6, .8, p.numel(), dtype=p.dtype).reshape_as(p))
        base = orbit.qk.detach().clone()
        for kind, seed in [("sign", 1), ("permute", 3), ("scalar", 5), ("mean", None)]:
            drawn = self.d.control(orbit, 2, kind, seed)
            torch.testing.assert_close(drawn.state_dict(), self.d.control(orbit, 2, kind, seed).state_dict())
            torch.testing.assert_close(predict(drawn(self.s)[0], 1e-5), predict(self.s, 1e-5))
            for p, v in zip((orbit.gains, orbit.qk.view(2,2,2)), (drawn.gains, drawn.qk.view(2,2,2))):
                if kind == "sign":
                    torch.testing.assert_close(p.abs(), v.abs())
                    self.assertFalse(torch.equal(p, v))
                if kind == "permute":
                    torch.testing.assert_close(p.abs().flatten().sort().values, v.abs().flatten().sort().values)
                    self.assertFalse(torch.equal(p.abs(), v.abs()))
                if kind == "scalar":
                    rms = p.tanh().square().mean(-1, keepdim=True).sqrt()
                    torch.testing.assert_close(v.tanh().abs(), rms.expand_as(v))
                    torch.testing.assert_close(v[..., 0], v[..., -1])
                if kind == "mean":
                    torch.testing.assert_close(v.tanh(), p.tanh().mean(-1, keepdim=True).expand_as(v))
        torch.testing.assert_close(base, orbit.qk)
        for args in [(3,"mean",None),(2,"scalar",None),(2,"bad",1)]:
            with self.assertRaises(ValueError):
                self.d.control(orbit,*args)
        with self.assertRaises(ValueError):
            self.d.control(self.d.Orbit(split(self.s),public=True),2,"mean",None)

    def test_replay(self):
        self.assertTrue(hasattr(self.d, "fit_orbit"))
        def encode(s):
            return torch.cat([x.flatten() for x in s.values()])
        e = encode(self.s)
        bank = torch.stack([e, e.roll(1)])
        args = self.s, encode, bank, 0, 1, 2
        move, trace = self.d.fit_orbit(*args)
        output, expected = self.d.optimize(*args)
        torch.testing.assert_close(move(self.s)[0], output)
        self.assertEqual(trace, expected)
        self.assertFalse(any(p.requires_grad for p in move.parameters()))
        folded = self.d.fold(self.s)
        torch.testing.assert_close(predict(folded, 1e-5), predict(self.s, 1e-5))
        torch.testing.assert_close(folded["blocks.1.norm2.weight"], torch.ones(4,dtype=e.dtype))
        torch.testing.assert_close(folded["blocks.0.norm1.bias"], torch.zeros(4,dtype=e.dtype))

    def test_scale(self):
        self.assertTrue(hasattr(self.d, "scale_ranks"))
        s = split(self.s)
        bank = torch.tensor([[1., 1.], [1., 4.], [1., 4.], [1., 8.]])
        def encode(state):
            fused = merge(state)
            c = float(fused["cls_token"].norm()/self.s["cls_token"].norm())
            torch.testing.assert_close(predict(fused, 1e-4), predict(self.s, 1e-4/c**2))
            return torch.tensor([1., c])
        results = self.d.scale_ranks(s, encode, bank, 0, 1)
        self.assertEqual(list(results), [.25,.5,1.,2.,4.])
        self.assertEqual(results[1.], 2)
        self.assertEqual(results[4.], 1)
        with self.assertRaises(ValueError):
            self.d.scale_ranks(s, encode, bank, 3, 1)
        with self.assertRaises(ValueError):
            self.d.scale_ranks(s, encode, bank, 1, 1)


class Recorded(unittest.TestCase):
    def test_saved_controls(self):
        import importlib.util
        self.assertIsNotNone(importlib.util.find_spec("downstream.retrieval_panel"))
        from downstream.retrieval_panel import report
        result = report()
        self.assertEqual(len(result), 6)
        for size, fraction in zip(("200M", "1B", "3B"), (.104753, .774438, .731600)):
            other = result[size + "/different"]
            self.assertEqual(other["below_start"], 60)
            self.assertEqual(other["sign"]["position"], 1)
            own = result[size + "/earlier"]
            self.assertAlmostEqual(own["sign"]["median_fraction"], fraction, places=5)
            self.assertLessEqual(own["scalar"]["p05"], own["scalar"]["median"])
            self.assertGreaterEqual(own["scalar"]["p95"], own["scalar"]["median"])

    def test_corrupt(self):
        import importlib.util
        self.assertIsNotNone(importlib.util.find_spec("downstream.retrieval_panel"))
        from downstream.retrieval_panel import report, DATA
        import tempfile
        from pathlib import Path
        lines = DATA.read_text().splitlines()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scores.csv"
            for key, value in (("seed", "0"), ("cosine","nan"), ("optimized","-1"), ("kind","other")):
                row = lines[1].split(",")
                row[lines[0].split(",").index(key)] = value
                path.write_text("\n".join([lines[0], ",".join(row), *lines[2:]]))
                with self.assertRaises(ValueError):
                    report(path)
            path.write_text("\n".join(lines[:-1]))
            with self.assertRaises(ValueError):
                report(path)
