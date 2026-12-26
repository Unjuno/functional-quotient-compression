from pathlib import Path
import sys
import unittest

import numpy as np
from sklearn.metrics import roc_auc_score
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
from model import MMoE
import diagnostics
import fold
import verify


class Checks(unittest.TestCase):
    def test_folded_payload(self):
        torch.set_num_threads(1)
        m = MMoE("mirror")
        with torch.no_grad():
            m.code.normal_()
        x = torch.tensor([[77, 2, 1, 8, 12], [705, 4090, 14, 23, 0]])
        folded = fold.decode(fold.encode(fold.fold(m)))
        torch.testing.assert_close(folded(x), m(x), atol=1.e-6, rtol=1.e-6)

    def test_cluster_placements_with_ties(self):
        y = np.asarray([0,1,0,0,1,1,0,1])
        p = np.asarray([2.,2.,3.,0.,3.,3.,2.,4.])
        users = np.asarray([0,0,1,2,1,2,2,2])
        auc, per_user = diagnostics.placement(y,p,users)
        self.assertAlmostEqual(auc, roc_auc_score(y,p))
        ref = np.zeros_like(per_user)
        for i, v in enumerate(y):
            diff = (p[i]-p[y!=v])*(2*v-1)
            rank = (np.mean(diff > 0) + .5*np.mean(diff==0))
            ref[users[i]] += (rank-auc)/(y==v).sum()
        np.testing.assert_allclose(ref,per_user,atol=1.e-12)
        self.assertAlmostEqual(verify.rank_metrics(y,p)["auc"], auc)
