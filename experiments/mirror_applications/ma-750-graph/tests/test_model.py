import unittest, bench as b, torch, numpy as np


class Check(unittest.TestCase):
    def test_distance(self):
        self.assertEqual(torch.pdist(b.book("mirror").float(), p=1).min(), 8)

    def test_single(self):
        a = b.book("mirror")
        for j in range(16):
            q = a.clone()
            q[:, j] = ~q[:, j]
            torch.testing.assert_close(b.route(q, a), torch.arange(32))

    def test_pack(self):
        a = b.book("repeat")
        torch.testing.assert_close(b.unpack(np.packbits(a.numpy()).tobytes(), 15), a)
