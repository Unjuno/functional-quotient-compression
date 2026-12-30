import unittest
from bench import *


class Tests(unittest.TestCase):
    def test_split(self):
        tr, a, b = data(1078000)
        self.assertTrue((tr[:, 1] % 10 != 0).all() and (b[:, 1] % 10 == 0).all())

    def test_ids(self):
        for m in ("tt", "dense", "dhe", "mirror", "qr", "tied"):
            self.assertEqual(Model(m)(torch.tensor([[943, 1682]])).shape, (1,))

    def test_cost(self):
        def cost(m):
            return len(pack(*Model(m).requires_grad_(False).parameters()))

        self.assertEqual(cost("mirror") - cost("tied"), 128)
