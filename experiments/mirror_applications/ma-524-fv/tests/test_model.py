from bench import *
import unittest


class Test(unittest.TestCase):
    v = np.random.default_rng(1).normal(size=(32, 32)).astype("f")

    def test_full(self):
        np.testing.assert_array_equal(load(pack("full", self.v, 1)), self.v)

    def test_rate(self):
        self.assertEqual(len(pack("mirror", self.v, 1)), len(pack("int8", self.v, 1)))

    def test_inverse(self):
        for m in ["hrr", "mirror", "hadamard"]:
            a = self.v.reshape(8, 4, 32)
            np.testing.assert_allclose(
                bind(m, bind(m, a, 4, 1), 4, 1, True), a, atol=1e-5
            )
