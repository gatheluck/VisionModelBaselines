"""Independent checks for public weight summaries and cross-size retrieval."""
import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("numpy"), "requires NumPy")
class Public(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
    def test_descriptor(self):
        import numpy as np
        import torch
        from downstream import copy_comparisons as c
        self.assertTrue(hasattr(c, "norm_descriptor"))
        state = dict(x=torch.tensor([[3.,4.]]), y=torch.ones(1,1,3),
                     b=torch.zeros(2), a=torch.full((3,), -2.), count=torch.tensor([999]),
                     scalar=torch.tensor(99.))
        expected = np.r_[np.linspace(0, np.log(12.5)/2, 21),
                         np.linspace(np.log(1e-12), np.log(2), 21), np.log([11,28])]
        np.testing.assert_allclose(c.norm_descriptor(state), expected, atol=1e-12)
        for bad in (dict(x=state["x"]), dict(b=state["a"]), dict(x=torch.zeros(2,2),b=state["a"]),
                    dict(state,x=torch.full((2,2),float("nan")))):
            with self.assertRaises(ValueError):
                c.norm_descriptor(bad)

    def test_families(self):
        import numpy as np
        from downstream import copy_comparisons as c
        self.assertTrue(hasattr(c, "norm_report"))
        rng = np.random.default_rng(12)
        x = rng.normal(size=(36,44)) * np.arange(1,45)**2 + 12
        standard = (x-x.mean(0))/x.std(0)
        fam = np.arange(36)//4
        z = standard[:,:42]
        similarity = np.corrcoef(np.column_stack([z, -z]))
        np.fill_diagonal(similarity,-np.inf)
        expected = np.mean(fam[similarity.argmax(1)]==fam)
        self.assertLess(expected,1.)
        banks = {"200M":z, "1B":standard, "3B":rng.normal(size=(36,9))}
        report = c.norm_report(x, fam, banks)
        self.assertEqual(report["quantiles"]["family_hit"],expected)
        self.assertAlmostEqual(report["quantiles"]["200M"],1.)
        self.assertAlmostEqual(report["extended"]["1B"],1.)
        self.assertLess(report["extended"]["200M"],.999)
        self.assertLess(abs(report["extended"]["3B"]),.2)
        for bad, groups, other in [(x[:35],fam,banks),(x,fam[:-1],banks),
                                   (x,fam,{}),(x,fam,dict(banks, **{"1B":z[:-1]})),
                                   (x*0,fam,banks),(x,fam,dict(banks, **{"3B":z*0}))]:
            with self.assertRaises(ValueError):
                c.norm_report(bad,groups,other)

    def test_metrics(self):
        from downstream import copy_comparisons as c
        self.assertTrue(hasattr(c, "retrieval"))
        bank = [[1,0],[0,2],[0,1],[-1,0]]
        row = c.retrieval([0,1],bank,0,1)
        self.assertEqual(row,dict(target=1.,source=0.,nearest=1,rank=1,
                                  norm_ratio=.5, relative_l2=.5, l2_rank=2))
        for q, b, t in [([0,0],bank,1),([1,1],bank+[[0,0]],1),([1,1],bank,0),
                        ([1,1],bank,-1),([1,2,3],bank,3)]:
            with self.assertRaises(ValueError):
                c.retrieval(q,b,0,t)

    def test_transfer(self):
        from downstream import copy_comparisons as c
        self.assertTrue(hasattr(c, "transfer"))
        rows = c.transfer()
        self.assertEqual(len(rows),30)
        for pair in ("different","earlier"):
            main = [r for r in rows if r["query"]=="primary" and r["target"]==pair]
            self.assertEqual(len(main),9)
            same = [r for r in main if r["trained"]==r["evaluated"]]
            self.assertEqual([r["rank"] for r in same],[1]*3)
            if pair=="different":
                self.assertEqual(sum(r["source_nearest"] for r in main),6)
            else:
                self.assertEqual(sorted(r["l2_rank"] for r in same),[4,5,47])
                self.assertEqual(sum(r["rank"]==1 for r in main),5)
        self.assertEqual(sum(r["pool"]==73 for r in rows),6)

    def test_invalid_transfer(self):
        from downstream import copy_comparisons as c
        from downstream.arxiv54 import DATA
        import tempfile
        from pathlib import Path
        lines = (DATA / "transfer.csv").read_text().splitlines()
        with tempfile.TemporaryDirectory() as folder:
            for key,value in [("pool","73"),("target","earlier"),("rank","0"),
                              ("l2_rank","73"),("norm_ratio","0"),("relative_l2","nan")]:
                row = lines[1].split(",")
                row[lines[0].split(",").index(key)] = value
                (Path(folder)/"transfer.csv").write_text("\n".join([lines[0], ",".join(row), *lines[2:]]))
                with self.assertRaises(ValueError):
                    c.transfer(Path(folder))
