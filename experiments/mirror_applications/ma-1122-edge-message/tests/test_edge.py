from edge import *
import unittest


class Model(unittest.TestCase):
    def test_mask(self):
        e, r, y, _, _ = dataset(False)
        for seed in [1122, 112201, 112202, 112203]:
            mask, edges = split(y, seed)
            assert mask.sum() == 55 * 36 and t.equal(mask, mask.mT)
            assert not mask[tuple(edges.long().T)].any()
            assert len(edges) == int((y & ~mask).sum())

    def test_rotation(self):
        x = t.randn(10, 16)
        a = t.randn(10, 4)
        t.testing.assert_close(x.norm(dim=1), transform("view", x, a).norm(dim=1))
        t.testing.assert_close(transform("view", x, a * 0), transform("gain", x, a * 0))
