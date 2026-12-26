import math
from pathlib import Path
import sys
import unittest

import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"source"))
import data
import model


class Architecture(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(315)
        self.items = torch.arange(10001,10131,dtype=torch.int32)
        self.x = torch.tensor([[1001+i,10008+i,int(i==0),int(i==1),int(i==2),0,1,0,0,1]
                               for i in range(3)],dtype=torch.int32)

    def make(self,method):
        torch.manual_seed(100)
        return model.Restaurant(method,self.items)

    def test_shared_start_and_payload(self):
        y = self.make("native")(self.x)
        for method in model.METHODS:
            m = self.make(method)
            blob = model.encode(m)
            restored = model.decode(blob)
            self.assertEqual(model.encode(restored),blob)
            self.assertTrue(torch.equal(restored(self.x),m(self.x)))
            with self.assertRaises(AssertionError):
                model.decode(blob+b"trailing")
            if method != "uniform":
                torch.testing.assert_close(m(self.x),y,atol=2e-7,rtol=1.e-6)

    def test_unseen_pair_fallback_and_full_references(self):
        with torch.no_grad():
            for method in ("cart6","cart9_full","independent_full"):
                m = self.make(method)
                m.out.zero_()
                m.offset[:,0] = torch.arange(len(m.offset)).float()
                actual = m(self.x)
                for t in range(3):
                    for r in range(3):
                        combos = model.pairs(method)
                        if r==t and method=="cart6":
                            expected = 2*t + .5
                        else:
                            expected = combos.index((t,r))
                        self.assertEqual(float(actual[r,t]),expected)

    def test_native_direct_and_independent_gradients(self):
        m = self.make("native")
        z = torch.cat([m.users[0,0], m.places[0,7], self.x[0,2:].float()])
        expert = F.linear(z,m.w[0],m.b[0]).reshape(6,8).relu()
        for t in range(3):
            gate = F.linear(z,m.gw[t],m.gb[t]).softmax(0)
            h = F.linear(gate @ expert,m.tw[t],m.tb[t]).relu()
            target = F.linear(h,m.out[t],m.offset[t])
            torch.testing.assert_close(m(self.x)[0,t],target[0])
        p = self.make("independent_full")
        p(self.x)[1,2].backward()
        self.assertGreater(float(p.w.grad[7].abs().sum()),0)
        self.assertEqual(float(p.w.grad[torch.arange(9)!=7].abs().sum()),0)

    def test_intervention_and_noncommutation(self):
        m = self.make("mirror")
        plain = m(self.x)
        with torch.no_grad():
            m.code.normal_()
        torch.testing.assert_close(plain,m(self.x,"both"))
        y,g = m(self.x,inspect=True)
        torch.testing.assert_close(g.sum(-1),torch.ones(3,3))
        for name in ("both","region","task"):
            self.assertGreater(float((y-m(self.x,name)).abs().max().detach()),1.e-6)
        raw = torch.tensor([[[1.,0.,0.,0.,0.,-1.]]]).expand(1,3,-1)
        c = torch.zeros(2,3,3)
        c[:,:,0]=math.pi/2
        rot = model.factor(raw,c,torch.tensor([0]),"mirror","none")
        torch.testing.assert_close(rot[0,0],torch.tensor([0.,0.,1.,0.,0.,-1.]),atol=1e-6,rtol=0)
        reverse = model.paired(model.paired(raw.roll(-1,-1),c[1][0],True).roll(1,-1), c[0],True)
        self.assertFalse(torch.allclose(rot,reverse))

    def test_absorb_bias(self):
        m = self.make("bias")
        n = self.make("native")
        with torch.no_grad():
            m.code.normal_()
            n.gw[:,:,8:11] += m.code.T
        torch.testing.assert_close(m(self.x),n(self.x),atol=1e-6,rtol=1e-6)


class Splits(unittest.TestCase):
    def test_split_determinism(self):
        keys=[(str(i),str(j)) for i in range(20) for j in range(3)]
        locations={str(j):j for j in range(3)}
        a=data.partition(keys,locations)
        b=data.partition(keys[::-1],locations)
        self.assertEqual(a,b)
        self.assertEqual(sum(v=="train" for v in a.values()),36)
        self.assertEqual(sum(v=="dev" for v in a.values()),9)
        with self.assertRaises(AssertionError):
            data.partition(keys+keys[:1],locations)

    def test_mask_before_conversion(self):
        row=dict(zip(data.TASKS,["2","forbidden","1"]))
        self.assertEqual(data.outcomes(row,1,"train"),[1,-1,0])
        with self.assertRaises(PermissionError):
            data.read("audit")
        with self.assertRaises(PermissionError):
            data.read("train",full=True)
        with self.assertRaises(ValueError):
            data.outcomes(row,1,"dev",full=True)
        self.assertEqual([data.band(v) for v in [18.9,20.5,22.1,23.,23.8]],[0,1,1,2,2])


if __name__=="__main__":
    unittest.main()
