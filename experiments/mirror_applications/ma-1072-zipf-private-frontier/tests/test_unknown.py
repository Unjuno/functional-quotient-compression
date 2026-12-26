from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"source"))

from data import Sample
from model import Base,Private,encode
from unknown import augment,write,restore


class UnknownUsers(unittest.TestCase):
    def test_known_identity_and_unseen_pooling(self):
        torch.manual_seed(16)
        torch.set_num_threads(1)
        sample=Sample(torch.tensor([[1,10],[2,12],[2,10]],dtype=torch.int32),
                      torch.tensor([0.,1.,1.]),np.arange(3))
        x=torch.tensor([[1,10],[3,10],[4,10],[2,12]],dtype=torch.int32)
        base=Base.build("dhe",sample).eval()
        keys=torch.tensor([10],dtype=torch.int32)
        for m in (base,Private(base,"rotate",keys),Private(base,"bias",keys)):
            if m.method!="dhe":
                with torch.no_grad():
                    m.code.fill_(.4)
            model=augment(m,sample)
            raw=write(model)
            updated=restore(raw)
            self.assertGreater(len(raw),len(encode(m))+16*4+2*4)
            self.assertEqual(len(updated.keys),2)
            self.assertTrue(torch.equal(m(x)[[0,3]],updated(x)[[0,3]]))
            self.assertTrue(torch.equal(updated(x)[1],updated(x)[2]))
            self.assertTrue(torch.equal(model(x),updated(x)))
            with self.assertRaises(AssertionError):
                restore(raw+b"overrun")
