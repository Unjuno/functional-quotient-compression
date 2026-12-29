import unittest
import numpy as np
from bind import codec, eye, load, export


class Test(unittest.TestCase):
    def test_inverse(self):
        a, b = codec("jointcorrelation", 9)
        x = eye.copy()
        x[:, :, 16:] = 0
        np.testing.assert_allclose(b(a(x)), x, atol=1e-4)
        enc, read = codec("tensor", 9)
        np.testing.assert_allclose(read(enc(eye)), eye, atol=1e-6)

    def test_size(self):
        for k in ("map", "hadamard", "correlation"):
            self.assertEqual(codec(k, 1)[0](eye).nbytes, eye.nbytes // 4)

    def test_full(self):
        w = eye[:, :, :32]
        np.testing.assert_equal(load(export("untied", "tensor", 8, w))[1](eye), w)
