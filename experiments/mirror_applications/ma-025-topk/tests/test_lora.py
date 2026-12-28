import unittest
from lora import np, maps, teacher, fit, pack, decode


class Check(unittest.TestCase):
    def test_maps(self):
        self.assertEqual(np.linalg.matrix_rank(maps().reshape(8, -1)), 8)

    def test_recovery(self):
        a = np.eye(4, 32)
        b = a.T
        y = teacher(np.random.default_rng(25), a, b)
        for m in ["mirror", "ordinary", "dense"]:
            _, z = decode(pack(m, np.eye(32), fit(m, a, b, y)))
            np.testing.assert_allclose(z, y, atol=1e-6)

    def test_address(self):
        a = np.eye(4, 32)
        b = a.T
        y = teacher(np.random.default_rng(25), a, b)
        self.assertEqual(len(pack("mirror", np.eye(32), fit("mirror", a, b, y))), 5328)
