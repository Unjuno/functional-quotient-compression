import unittest
from bench import *


class Tests(unittest.TestCase):
    def test_native(self):
        h = head(12)
        x = rand(12, 5, 32)
        torch.testing.assert_close(h(x, None, None), (x @ h.weight + h.bias).sigmoid())

    def test_heads(self):
        h = rand(12, 99)
        _, get, _ = openbank(serialize(encoder(), h, "full"))
        self.assertTrue(torch.equal(get(11).flatten(), h[11].half().float()))

    def test_coords(self):
        self.assertEqual(coords().shape, (8448, 30))
