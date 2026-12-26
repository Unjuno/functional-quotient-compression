from pathlib import Path
import sys
import unittest
import torch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"source"))

import fallback
from panel import classify
from trial import bootstrap,compute
from model import Base
from data import Sample


class Check(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(90)
        torch.set_num_threads(1)
        self.x=torch.tensor([[2,61],[98,62],[110,63],[110,65],[20138,60]],dtype=torch.int32)
        self.train=Sample(self.x,torch.tensor([1.,1.,0.,0.,0.]),np.arange(5))
        self.m=Base("dhe").eval()
        self.batch=torch.tensor([[2,62],[98,62],[97,62],[3,62],[20138,62],[72002,62]],dtype=torch.int32)

    def test_bit_membership_and_codec(self):
        a=fallback.build(self.m,self.train,"packed",2)
        b=fallback.build(self.m,self.train,"lookup",2)
        self.assertTrue(torch.equal(a(self.batch),b(self.batch)))
        self.assertEqual(a.known(self.batch[:,0]).tolist(),[True,True,False,False,True,False])
        for policy in fallback.POLICIES:
            m=fallback.build(self.m,self.train,policy,2)
            raw=fallback.write(m)
            restored=fallback.read(raw)
            self.assertTrue(torch.equal(m(self.batch),restored(self.batch)))
            self.assertEqual(fallback.write(restored),raw)
            with self.assertRaises(AssertionError):
                fallback.read(raw+b"trailing")

    def test_zero_and_global(self):
        a=fallback.build(self.m,self.train,"global",2)
        b=fallback.build(self.m,self.train,"zero",2)
        z=a(self.batch)
        torch.testing.assert_close(z,z[0].expand_as(z))
        torch.testing.assert_close(b(self.batch)[2],self.m.head.bias[0])
        self.assertLess(compute('dhe_global')['macs'],compute('dhe')['macs'])

    def test_paired_bootstrap(self):
        z=torch.ones(len(self.train))
        g=dict(dhe_packed=z,dhe=z,dhe_global=z,prior=z)
        result=bootstrap(self.train,[g,g,g])
        self.assertEqual(result["dhe"]["percentile95"],[0.,0.])

    def test_time_exclusion(self):
        windows={2:("C",10,20,30,40)}
        for row in [b"2,3,forbidden,20",b"14,6,forbidden,29",b"13,5,forbidden,36",
                    b"2,6,forbidden,40",b"3,8,forbidden,31"]:
            self.assertIsNone(classify(row,windows))
        self.assertEqual(classify(b"2,30,4.5,30",windows),(("C","audit"),(30,2,30,1)))
