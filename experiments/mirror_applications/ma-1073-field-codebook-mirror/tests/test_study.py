import json
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"source"))
from panels import P,ARCH,NAMES,PANELS,BASES,Sample,windows,init
from data import parse,stamp
from tables import Predictor,encode,decode,geometry,layout,address_stats,native_size,apply_pair
from scoring import development_selection
from study import fit


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        init()
        cls.sample = Sample(torch.tensor([[2,2],[2,9],[4,10],[1,4],[1,5],[6,7]],dtype=torch.int32),
                            torch.tensor([0.,1.,1.,0.,1.,1.]),np.arange(6))
        cls.test = torch.tensor([[1,2],[2,4],[100,2],[4,16],[0,0],[2,2]],dtype=torch.int32)

    def test_time_and_user_guard_before_parsing_rating(self):
        for w in PANELS:
            t = stamp(w["audit"])
            line = f'{w["remainder"]},3,not-a-label,{t}'.encode()
            self.assertIsNone(parse(line,windows(),False))
            with self.assertRaises(ValueError):
                parse(line,windows(),True)
            self.assertIsNone(parse(f'12,4,unknown,{t}'.encode(),windows(),True))
            name,part,row = parse(f'{w["remainder"]},3,4,{t}'.encode(),windows(),True)
            self.assertEqual((name,part,row[-1]),(w["name"],"audit",1))

    def test_physical_slots_and_alias(self):
        for name in NAMES:
            if name in BASES:
                continue
            m = Predictor.build(name,self.sample)
            a = address_stats(m)
            self.assertEqual(a["common_pairs"],4 if name.startswith("alias.") else 0)
            self.assertEqual(a["within_field_collisions"],0)
            if name.startswith("partial."):
                self.assertEqual(a["common_q"],0)

    def test_size_search_and_namespaces(self):
        for n,k in ((7,10),(173,1011),(3,30),(33,21)):
            for kind in ARCH["layouts"]:
                options = [(m+layout(kind,n,k,m)[0],m) for m in range(1,min(n,k)+1)]
                choices = [x for x in options if x[0]<=native_size(n)+native_size(k)]
                if not choices:
                    with self.assertRaises(AssertionError):
                        geometry(kind,"matched",n,k)
                    continue
                for budget,f in (("compact",min),("matched",max)):
                    a = geometry(kind,budget,n,k)
                    self.assertEqual((a["physical_rows"],a["m"]),f(choices))

    def test_all_exports_exact_after_fit(self):
        for name in NAMES:
            m,_ = fit(name,123,self.sample,0 if name=="prior" else 2)
            blob = encode(m)
            other = decode(blob)
            self.assertEqual(encode(other),blob)
            for field in (None,0,1):
                self.assertTrue(torch.equal(m(self.test,field),other(self.test,field)))
            with self.assertRaises(AssertionError):
                decode(blob+b"0")

    def test_field_rotations_share_the_initial_predictor(self):
        for layout in ARCH["layouts"]:
            models = []
            for op in ARCH["heads"]:
                torch.manual_seed(3)
                m = Predictor.build(layout+".matched."+op,self.sample)
                m.refresh()
                models.append(m)
            for m in models:
                self.assertTrue(torch.equal(m.book.q.weight,models[0].book.q.weight))
                torch.testing.assert_close(m(self.test),models[0](self.test),atol=1e-7,rtol=1e-6)
            dims = [sum(x.numel() for x in m.parameters()) for m in models]
            self.assertEqual(dims[0]+16,dims[-1])
            self.assertEqual(dims[-1],dims[-2])
            self.assertEqual(dims[-1],dims[1])

    def test_block_identity_and_fallback(self):
        torch.manual_seed(7)
        m = Predictor.build("alias.compact.rotate",self.sample)
        m.refresh()
        with torch.no_grad():
            m.view.normal_(0,2.)
        m.eval()
        block = decode(encode(m.fold()))
        for field in (0,1,None):
            torch.testing.assert_close(m(self.test,field),block(self.test,field),atol=1e-6,rtol=1e-5)
        self.assertTrue(torch.equal(m(self.test)[2:3],m(self.test,0)[2:3]))
        self.assertTrue(torch.equal(m(self.test)[3:4],m(self.test,1)[3:4]))

    def test_pair_energy_and_nonzero_grads(self):
        x = torch.randn(15,16)
        a = torch.randn(8,requires_grad=True)
        y = apply_pair(x,a)
        torch.testing.assert_close(x.view(-1,8,2).square().sum(2),y.view(-1,8,2).square().sum(2))
        (y*torch.randn_like(y)).sum().backward()
        self.assertTrue((a.grad!=0).all())

    def test_allocation_from_development_only(self):
        def fake(name):
            eps = [0] if name=="prior" else [2,5,10]
            return {str(ep):dict(loss=abs(ep-4),auc=.9 if name=="offset.matched.rotate" else .6) for ep in eps}
        rows = [dict(panel=w["name"],seed=seed,name=name,history=fake(name))
                for w in PANELS for seed in P["development"]["worlds_or_seeds"] for name in NAMES]
        choice = development_selection(rows)
        self.assertEqual((choice["selection"],choice["epochs"]["full"]),("offset.matched.rotate",5))
        rows[0]["seed"]=P["fresh"]["worlds_or_seeds"][0]
        with self.assertRaises(AssertionError):
            development_selection(rows)


if __name__=="__main__":
    unittest.main()
