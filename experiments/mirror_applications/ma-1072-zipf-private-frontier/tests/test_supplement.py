import sys
from pathlib import Path
import unittest

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"source"))
import model
from supplement import reencode
from report import frontier


class Supplement(unittest.TestCase):
    def test_reencoded_vectors(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)
        x=torch.tensor([[1,1],[1,30000],[10001,100],[20001,301]],dtype=torch.int32)
        keys=torch.tensor([1,51,100,301],dtype=torch.int32)
        base=model.Base("dhe").eval()
        for op in ("rotate","rotate_res"):
            m=model.Private(base,op,keys)
            with torch.no_grad():
                m.code.normal_()
            blob=reencode(m)
            n=model.decode(blob)
            self.assertTrue(n.method=="replace")
            torch.testing.assert_close(m(x),n(x),rtol=0.,atol=1.e-5)
            self.assertEqual(len(blob)<len(model.encode(m)),op=="rotate_res")

    def test_axes(self):
        def row(name,byte,loss,qps):
            return dict(method=name,bytes=byte,tail_auc=.7,head_auc=.8,loss=loss,qps=qps)
        rows=[row("dhe",20,.3,2),row("full",40,.4,4),row("prior",40,.4,1)]
        f=frontier(rows,"all")
        self.assertEqual(f["quality_bytes"]["full"],["dhe"])
        self.assertEqual(f["quality_bytes_speed"]["full"],[])
        self.assertEqual(f["quality_bytes_speed"]["prior"],["dhe","full"])
