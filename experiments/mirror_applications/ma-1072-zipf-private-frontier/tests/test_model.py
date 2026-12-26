import math
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"source"))
import data
import model


class ModelChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(172)
        torch.set_num_threads(1)
        self.x = torch.tensor([[10+j%5,31+j] for j in range(29)],dtype=torch.int32)
        self.train = data.Sample(self.x,torch.arange(29).float()%2,np.arange(29))

    def test_codec_and_fallbacks(self):
        x=torch.cat([self.x,torch.tensor([[7,3],[120,1000]],dtype=torch.int32)])
        for method in model.BASES:
            m=model.Base.build(method,self.train).eval()
            m.refresh()
            raw=model.encode(m)
            n=model.decode(raw)
            self.assertTrue(torch.equal(m(x),n(x)))
            self.assertEqual(raw,model.encode(n))
            with self.assertRaises(AssertionError):
                model.decode(raw+b"x")
            if method not in ("dhe","prior"):
                torch.testing.assert_close(n.items(x[-2:,1]),n.items.emb(torch.arange(29)).mean(0).expand(2,-1))

    def test_correct_tt_rows(self):
        for rank in (4,8):
            m=model.TT(29,rank)
            dense=torch.einsum("air,brjs,csk->abcijk",m.left,m.mid.reshape(m.b,rank,2,rank),m.right)
            torch.testing.assert_close(m(torch.arange(29)),dense.reshape(-1,16)[:29],rtol=1.e-5,atol=1e-6)

    def test_complementary_partition(self):
        for kind in ("qr_add","qr_mul"):
            p=model.QR(29,kind)
            z=torch.arange(29)
            index=torch.stack([z//p.base,z%p.base],dim=1)
            self.assertEqual(len(index.unique(dim=0)),29)
            expected=[(p.q.weight[i//6]+p.r.weight[i%6] if p.add else
                       p.q.weight[i//6]*p.r.weight[i%6]) for i in z]
            torch.testing.assert_close(p(z),torch.stack(expected))

    def test_private_only_on_paid_rows(self):
        base=model.Base("dhe").eval()
        old=base(self.x)
        keys=self.x[:10,1].contiguous()
        for method in model.SIZES:
            m=model.Private(base,method,keys)
            torch.testing.assert_close(m(self.x),old)
            with torch.no_grad():
                m.code.normal_()
            n=model.decode(model.encode(m))
            self.assertTrue(torch.equal(m(self.x),n(self.x)))
            self.assertTrue(torch.equal(n(self.x)[10:],old[10:]))
            self.assertGreater(float((n(self.x)[:10]-old[:10]).abs().max().detach()),1.e-7)

    def test_angle_preserves_pair_norm_and_residual_span(self):
        y=torch.randn(23,16)
        code=torch.randn(23,24)
        rotated=model.transformed(y,code,"rotate")
        norm=lambda v:v.reshape(-1,8,2).square().sum(2)
        torch.testing.assert_close(norm(y),norm(rotated))
        target=model.transformed(y,code,"rotate_res")
        torch.testing.assert_close(target,model.transformed(y,target-y,"residual"))

    def test_phase_boundary(self):
        rules={0:("A",(10,20,30,40))}
        self.assertIsNone(data.parse(b"12,15,forbidden,30",rules,False))
        self.assertIsNone(data.parse(b"13,15,forbidden,17",rules,True))
        self.assertEqual(data.parse(b"12,15,5.0,30",rules,True),("A","audit",(30,12,15,1)))
        self.assertEqual(data.parse(b"12,15,3.5,20",rules,False),("A","dev",(20,12,15,0)))
        self.assertIsNone(data.parse(b"12,15,forbidden,40",rules,True))

    def test_prospective_singletons(self):
        scores=data.prospective(self.train,14)
        np.testing.assert_array_equal(scores,np.zeros_like(scores))
        # More evidence at the beginning of the time series creates a real, signed gain.
        x=self.x.clone()
        x[14:,1]=x[:15,1]
        p=data.Sample(x,self.train.y,self.train.time)
        self.assertGreater(float(data.prospective(p,14)[31]),0)


if __name__=="__main__":
    unittest.main()
