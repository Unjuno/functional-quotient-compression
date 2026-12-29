from bench import *
import unittest


class Test(unittest.TestCase):
    def setUp(self):
        self.x, self.q, self.ids = world(1, "aligned")

    def test_size(self):
        self.assertEqual(
            [len(encode(m, self.x)) for m in ["mirror", "full"]], [5248, 24704]
        )

    def test_keys(self):
        np.testing.assert_array_equal(
            decode(*load(encode("keys", self.x)))[1], self.x[:, 32:]
        )

    def test_values(self):
        np.testing.assert_array_equal(
            forward(self.q, load(encode("values", self.x)))[0],
            forward(self.q, load(encode("full", self.x)))[0],
        )
