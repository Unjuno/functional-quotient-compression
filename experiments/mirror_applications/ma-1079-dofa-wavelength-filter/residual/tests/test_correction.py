from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import unittest
import torch
from common import read
from correction import correction, restore, interval


class Correction(unittest.TestCase):
    def test_single_and_complement(self):
        w = [665,705,783]
        x = torch.zeros(3,12)
        ref = torch.arange(36).reshape(3,12).float()
        with TemporaryDirectory() as root:
            path = Path(root)/"filters.st"
            correction(path,"mirror","one",ref,x,w,3)
            y = restore(x,w,read(path))
            self.assertTrue(torch.equal(y[1],ref[1]))
            self.assertEqual(y[0].norm(),0)
            correction(path,"mirror","others",ref,x,w,3)
            self.assertTrue(torch.equal(y+restore(x,w,read(path)),ref))
            self.assertTrue(torch.equal(x,restore(x,[665,740,783],read(path))))

    def test_rank_one(self):
        x = torch.zeros(1,12)
        ref = torch.arange(3).float().repeat(4).reshape_as(x)
        with TemporaryDirectory() as root:
            path = Path(root)/"filters.st"
            correction(path,"mirror","rank1",ref,x,[705],3)
            torch.testing.assert_close(restore(x,[705],read(path)),ref)

    def test_pairs(self):
        x = np.ones((3,3),dtype=bool)
        self.assertEqual(interval(x,x,["b","a","a"]),[0.,0.])
