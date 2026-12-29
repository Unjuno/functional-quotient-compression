import unittest
import numpy as np
from bind import inverse, eye, load, export


class Test(unittest.TestCase):
    def test_inverse(self):
        np.testing.assert_allclose(
            inverse("walsh", 8)(eye), inverse("hadamard", 8)(eye), atol=1e-6
        )
        for m in [
            "walsh",
            "map",
            "hadamard",
            "sign",
            "permutation",
            "complex",
            "correlation",
        ]:
            a = inverse(m, 8)(eye)
            np.testing.assert_allclose(a @ a.transpose(0, 2, 1), eye, atol=1e-6)

    def test_full(self):
        w = eye[:, :, :32]
        np.testing.assert_equal(load(export("untied", "map", 8, w))[1](eye), w)

    def test_dense(self):
        w = inverse("correlation", 9)(eye)[:, :, :32]
        np.testing.assert_allclose(
            load(export("dense", "correlation", 9, w))[1](eye), w, atol=1e-6
        )
