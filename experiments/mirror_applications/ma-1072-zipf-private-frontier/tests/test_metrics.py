from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"source"))

import data
from bootstrap import weighted_auc
import fit
import metrics
from model import SIZES


class Measures(unittest.TestCase):
    def test_roc_ties_and_empty(self):
        y=np.array([1.,0.,1.,0.])
        z=np.array([0.,0.,1.,0.])
        self.assertAlmostEqual(metrics.auc(y,z),.75)
        self.assertIsNone(metrics.auc(y[:1],z[:1]))
        self.assertIsNone(metrics.summary(y[:0],z[:0])["loss"])

    def test_slices_include_cold(self):
        pairs=torch.tensor([[i+1,1] for i in range(6)] + [[8,2]],dtype=torch.int32)
        train=data.Sample(pairs,torch.ones(7),np.arange(7))
        test=data.Sample(torch.tensor([[1,1],[90,2],[13,3]],dtype=torch.int32),
                         torch.tensor([1.,0.,1.]), np.arange(3)+8)
        masks=metrics.slices(train,test)
        self.assertEqual(masks["tail"].tolist(),[False,True,True])
        self.assertEqual(masks["warm_tail"].tolist(),[False,True,False])
        self.assertEqual(masks["cold"].tolist(),[False,False,True])
        self.assertEqual(masks["middle"].tolist(),[True,False,False])
        self.assertEqual(masks["known_user"].tolist(),[True,False,False])
        q=metrics.quality(test,torch.zeros(3),masks,torch.tensor([2]))
        self.assertEqual(q["tail"]["served"],1)
        self.assertEqual(q["cold"]["served"],0)

    def test_no_singleton_last_batch(self):
        n=fit.BATCH*3+1
        batches=fit.batches(n,100,2)
        self.assertEqual(len(batches),3)
        self.assertEqual(len(batches[-1]),fit.BATCH+1)
        self.assertEqual(len(torch.unique(torch.cat(batches))),n)

    def test_selection_prefers_feasible(self):
        rows=[]
        def row(method,allocator,budget,score,size):
            return dict(name=metrics.label(method,allocator,budget),method=method,allocation=allocator,
                        panel="A",seed=12,budget=budget,bytes=size,
                        metrics=dict(tail=dict(auc=score),overall=dict(loss=.7)))
        for m in ("full","dhe"):
            rows.append(row(m,None,0,.4,10000))
        for operator in ("rotate","rotate_res"):
            for a in data.P["allocators"]:
                for k in data.P["budgets"]:
                    rows.append(row(operator,a,k,.9 if k>512 else .7,k*10))
        selected=metrics.choose(rows)
        self.assertTrue(selected["eligible"])
        self.assertEqual(selected["name"],"rotate.tail1.128")

    def test_multiplicity_auc(self):
        y=np.asarray([1,0,1,0])
        z=np.asarray([0.,0.,1.,0.])
        weights=np.asarray([[2,3,1,2],[0,0,1,1],[0,1,0,1]])
        result=weighted_auc(y,z,weights)
        for i in range(2):
            self.assertAlmostEqual(result[i],metrics.auc(np.repeat(y,weights[i]),np.repeat(z,weights[i])))
        self.assertTrue(np.isnan(result[-1]))
