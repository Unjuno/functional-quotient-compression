import sys
from pathlib import Path
import unittest

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"source"))
from data import Panel, P
import metrics


class Measures(unittest.TestCase):
    def test_ties_and_equal_region_weights(self):
        r=torch.tensor([0,0,1,1,2,2,2,2])
        y=torch.tensor([[float(i%2)]*3 for i in range(8)])
        z=2*y-1
        z[:2]=0
        z[2:4]*=-1
        panel=Panel(torch.zeros(8,10),y,r,torch.arange(130))
        a=metrics.quality(panel,z)
        self.assertAlmostEqual(a["held"]["auc"],.5)
        self.assertAlmostEqual(a["seen"]["auc"],.5)
        exp=(np.log(2)+np.logaddexp(0,1)+np.logaddexp(0,-1))/3
        self.assertAlmostEqual(a["held"]["loss"],exp)
        self.assertIsNone(metrics.metric([1,1],[1.,0.])["auc"])
        panel.x[:,0]=torch.arange(len(r))
        diff=metrics.bootstrap(panel,{"mirror":[np.ones(8)],"native":[np.zeros(8)]})
        self.assertEqual(diff["loss"]["native"]["percentile95"],[1.,1.])

    def test_selection_uses_native_only(self):
        records=[dict(method=m,history={str(e):{"seen":{"loss":(float(e>5) if m=="native" else -e)}}
                                       for e in P["development"]["epochs"]})
                 for seed in P["development"]["seeds"] for m in ("native","mirror")]
        self.assertEqual(metrics.choose(records),2)
