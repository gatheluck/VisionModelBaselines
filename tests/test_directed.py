"""End-to-end invariants for both directed retrieval settings."""
import math
from types import SimpleNamespace
import unittest

from tests.test_weight_features import fixture, predict, torch


def split(state):
    names = {"cls_token": "embeddings.cls_token", "pos_embed": "embeddings.position_embeddings",
             "patch_embed.proj": "embeddings.patch_embeddings.projection", "norm": "layernorm"}
    out = {}
    for key, value in state.items():
        name, _, suffix = key.rpartition(".")
        if name.startswith("blocks."):
            _, i, layer = name.split(".", 2)
            base = f"vit.encoder.layer.{i}."
            if layer == "attn.qkv":
                for part, x in zip(("query", "key", "value"), value.chunk(3)):
                    out[base + "attention.attention." + part + "." + suffix] = x
                continue
            dest = {"norm1": "layernorm_before", "norm2": "layernorm_after",
                    "attn.proj": "attention.output.dense", "mlp.fc1": "intermediate.dense",
                    "mlp.fc2": "output.dense"}[layer]
            out[base + dest + "." + suffix] = value
        else:
            out["vit." + (names[name] + "." + suffix if name else names[key])] = value
    return out


def merge(state):
    out = {}
    for k, v in fixture().items():
        pieces = split({k: v})
        out[k] = torch.cat([state[p] for p in pieces]) if len(pieces) > 1 else state[next(iter(pieces))]
    return out


@unittest.skipIf(torch is None, "requires torch")
class Directed(unittest.TestCase):
    def setUp(self):
        from downstream import directed
        self.d = directed

    def test_equivalence(self):
        for public in (False, True):
            s = split(fixture()) if public else fixture()
            orbit = self.d.Orbit(s, public=public)
            with torch.no_grad():
                for param in orbit.parameters():
                    param.copy_(torch.linspace(-.6, .7, param.numel()).reshape_as(param))
            state, c = orbit(s)
            self.assertEqual(list(state), list(s))
            self.assertAlmostEqual(float(c.detach()), 4**math.tanh(float(orbit.residual.detach())) if public else 1.)
            actual = merge(state) if public else state
            torch.testing.assert_close(predict(actual, 1.e-3), predict(fixture(), 1.e-3/float(c.detach())**2),
                                       atol=1e-11, rtol=1e-11)
            a = 4**orbit.qk[0].tanh()
            w = fixture()["blocks.0.attn.qkv.weight"]
            gain = 4**orbit.gains[0, 0].tanh()
            torch.testing.assert_close(actual["blocks.0.attn.qkv.weight"][:4], w[:4]*a[:, None]*c/gain)
            torch.testing.assert_close(actual["blocks.0.norm1.bias"], fixture()["blocks.0.norm1.bias"]/c)
            if public:
                x, y = map(self.d.canonical_public, (s, state))
                self.assertAlmostEqual(float(merge(x)["patch_embed.proj.weight"].norm()), 1.)
                torch.testing.assert_close(x, y)
                m = merge(x)
                q, k, v = m["blocks.1.attn.qkv.weight"].chunk(3)
                torch.testing.assert_close(q.norm(dim=1), k.norm(dim=1))
                torch.testing.assert_close(v.norm(dim=1), m["blocks.1.attn.proj.weight"].norm(dim=0))
                torch.testing.assert_close(m["blocks.1.norm1.bias"], torch.zeros_like(q[0]))
            torch.testing.assert_close(s, split(fixture()) if public else fixture())

    def test_search(self):
        def encode(s):
            return torch.cat([v.flatten() for v in s.values()])
        for public in (False, True):
            s = split(fixture()) if public else fixture()
            query = encode(s)
            bank = torch.stack([query, query.roll(8), query.roll(8)])
            new, path = self.d.optimize(s, encode, bank, 0, 1, 3, public=public)
            self.assertEqual(len(path), 4)
            self.assertEqual(path[0]["rank"], 2)
            self.assertGreater(path[-1]["cosine"], path[0]["cosine"])
            self.assertAlmostEqual(path[-1]["cosine"], float(torch.cosine_similarity(
                encode(new), bank[1], dim=0)), places=6)
            self.assertFalse(any(v.requires_grad for v in new.values()))
            with self.assertRaises(ValueError):
                self.d.optimize(s, encode, bank, 1, 0, 1, public=public)
            with self.assertRaises(ValueError):
                self.d.optimize(s, encode, bank, 0, 0, 1, public=public)
            with self.assertRaises(ValueError):
                self.d.optimize(s, encode, bank*0, 0, 1, 1, public=public)

    def test_windows(self):
        class Auto:
            @torch.inference_mode()
            def batch_encode(self, tokens, positions, batch_size, signals):
                return [tokens[0]*signals[0] + positions[0]]
        layout = [SimpleNamespace(tokens=torch.zeros(2, 2), mask=torch.tensor([[1, 1], [i, 0]]),
                                  signals=2+i, pos=10*i) for i in (1, 0)]
        pipe = SimpleNamespace(model=SimpleNamespace(autoencoder=Auto()),
                               tokenizer=SimpleNamespace(tokenize=lambda s: (s["x"], None, None)),
                               prepare_state=lambda s, lape: layout)
        x = torch.ones(3, 2, dtype=torch.float64, requires_grad=True)
        embed = self.d.theta_encoder(pipe, {"x": x})
        value = embed({"x": x})
        torch.testing.assert_close(value, torch.full((2,), 28/3))
        value.sum().backward()
        torch.testing.assert_close(x.grad, torch.tensor([[1., 1.], [1., 1.], [2/3, 2/3]], dtype=x.dtype))
        with self.assertRaises(ValueError):
            embed({"x": x[:2]})
        with self.assertRaises(ValueError):
            embed({"y": x})

    def test_layout(self):
        for state, public in ((fixture(), False), (split(fixture()), True)):
            state.pop(next(k for k in state if "qkv.bias" in k or "query.bias" in k))
            with self.assertRaises(ValueError):
                self.d.Orbit(state, public=public)

    def test_invalid_vectors(self):
        state = fixture()
        bank = torch.eye(2)
        for output in (torch.zeros(2), torch.ones(3), torch.tensor([math.inf, 0.])):
            with self.assertRaises(ValueError):
                self.d.optimize(state, lambda s: output, bank, 0, 1, 1)
        with self.assertRaises(ValueError):
            self.d.optimize(state, lambda s: bank[0], bank, 0, 1, 1)
        with self.assertRaises(ValueError):
            self.d.canonical_public(split({k: v*0 for k, v in state.items()}))
        with self.assertRaises(ValueError):
            self.d.Orbit(state, public=True)

    def test_unrelated_bank_row(self):
        state = fixture()
        def encode(s):
            return torch.cat([v.flatten() for v in s.values()])
        query = encode(state)
        bank = torch.stack([query, query.roll(8), query*0])
        with self.assertRaises(ValueError):
            self.d.optimize(state, encode, bank, 0, 1, 1)
