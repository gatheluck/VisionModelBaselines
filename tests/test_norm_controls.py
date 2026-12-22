"""Verify final-normalization controls and their paired score population."""
import unittest

try:
    import torch
    import numpy
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "requires PyTorch and NumPy")
class NormControls(unittest.TestCase):
    def setUp(self):
        from downstream import norm_controls
        self.nc = norm_controls
        self.layer = torch.nn.LayerNorm(2, eps=.5)
        with torch.no_grad():
            self.layer.weight.copy_(torch.tensor([0., 3.]))
            self.layer.bias.copy_(torch.tensor([2., -1.]))

    def test_remove_terms_and_swap(self):
        x = torch.tensor([[1., -1.]])
        z = x / 1.5**.5
        g, b = self.layer.weight, self.layer.bias
        donor = torch.nn.LayerNorm(2, eps=.001)
        with torch.no_grad():
            donor.weight.fill_(5.)
            donor.bias.fill_(4.)
        for mode, expected in (("native", g*z+b), ("noaffine", z),
                               ("nogamma", z+b), ("nobeta", g*z)):
            with self.subTest(mode=mode):
                got = self.nc.control(x, self.layer, mode)
                torch.testing.assert_close(got, expected)
                self.assertFalse(got.requires_grad)
        torch.testing.assert_close(self.nc.control(x, self.layer, "swap", donor), 5*z+4)
        for mode, src in (("swap", None), ("swap", torch.nn.LayerNorm(3)),
                          ("native", donor), ("missing", None)):
            with self.assertRaises(ValueError):
                self.nc.control(x, self.layer, mode, src)

    def test_verified_patches_and_hook_cleanup(self):
        x = torch.tensor([[[1., -1.]]]).expand(1, 197, 2).clone()
        x[:, 0] = 0

        def run(batch):
            self.layer(batch[:, 0])
            return self.layer(batch)[:, 1:].transpose(1, 2).reshape(1, 2, 14, 14)

        z = self.nc.patch_inputs(run, self.layer, x)
        torch.testing.assert_close(z, x[:, 1:].reshape(1, 14, 14, 2))
        for invalid in (lambda t: run(t) + 1, lambda t: (run(t), run(t))[1]):
            with self.assertRaises(ValueError):
                self.nc.patch_inputs(invalid, self.layer, x)
        self.assertFalse(self.layer._forward_hooks)

    def test_population_for_correlations(self):
        names = ["DINO", "SwAV"] + [str(i) for i in range(28)]
        rows = []
        for method, label in enumerate(names + ["SplitBrain", "CMC"]):
            for recipe in ("", "_std", "_noaffine", "_nobeta", "_nogamma",
                           "_affine17", "_affine23", "_native"):
                reference = recipe in ("", "_std")
                if label not in names and not reference:
                    continue
                value = 30-method if recipe in ("_std", "_affine17") else method
                rows.append(dict(epoch="300", seed="0", task="ade", method=label,
                                 recipe="A_truth"+recipe, value=str(value),
                                 set="v3" if reference else "gauge"))
        result = self.nc.norm_summary(reversed(rows), "ade20k")
        self.assertAlmostEqual(result["SwAV"]["raw"], -1)
        self.assertAlmostEqual(result["DINO"]["standardized"], -1)
        self.assertEqual(len(result["noaffine"]["scores"]), 30)
        for broken in (rows + [rows[0]], rows[1:], rows[0:3]+rows[4:]):
            with self.assertRaises(ValueError):
                self.nc.norm_summary(broken, "ade20k")

    def test_video_pools_before_affine(self):
        x = torch.arange(4 * 196 * 2.).reshape(1, 4, 14, 14, 2)
        z = self.nc.control(x, self.layer, "noaffine")
        expected = z.mean((2, 3)).mean(1) * self.layer.weight + self.layer.bias
        torch.testing.assert_close(self.nc.video_control(x, self.layer, "native"), expected)
        with self.assertRaises(ValueError):
            self.nc.video_control(x[:, :3], self.layer, "native")
