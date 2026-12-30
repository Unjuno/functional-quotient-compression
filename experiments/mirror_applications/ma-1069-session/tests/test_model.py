import unittest
from bench import *


class Tests(unittest.TestCase):
    def test_shape(self):
        self.assertEqual(Net("dual")(dataset()[0][:4, :10]).shape, (2, 4, 1682))

    def test_common(self):
        a, b = Net("common")(dataset()[0][:5, :10])
        torch.testing.assert_close(a, b)

    def test_header(self):
        f = Net("dual").requires_grad_(False)
        self.assertEqual(len(load(pack(*f.parameters()))), 7)
