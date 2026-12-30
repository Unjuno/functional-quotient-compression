import unittest
from bench import *


class Tests(unittest.TestCase):
    def test_native(self):
        t = model(20).eval()
        x = torch.randint(20, (4, 32))
        torch.testing.assert_close(t(x)[0][:, 0], predict("native", t, t, x, []))

    def test_lazy(self):
        t = model(20).eval()
        x = torch.randint(20, (4, 32))
        p = [rand(16, 16), rand(16, 16)]
        torch.testing.assert_close(
            predict("mirror", t, t, x, p), predict("ridge", t, t, x, p)
        )

    def test_payload(self):
        self.assertEqual(len(pack(rand(16, 16), rand(16, 16))), 2176)
