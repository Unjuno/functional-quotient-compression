import unittest
import numpy as np
import bits as b


class Test(unittest.TestCase):
    def test_sizes(self):
        for m, n in zip(b.modes, [384, 896, 644]):
            for k in range(2, 13):
                self.assertEqual(
                    len(b.pack(m, k, np.ones((32, 64)), np.zeros(64))), n + 256 * k
                )

    def test_grid(self):
        for k in range(2, 13):
            p = np.arange(2048).reshape(32, 64) % 2**k * b.tau / 2**k
            np.testing.assert_allclose(
                p, b.decode(b.pack("direct", k, p, np.zeros(64)))
            )

    def test_wrap(self):
        x = np.linspace(-0.05, 0.05, 2048).reshape(32, 64) % b.tau
        bias = np.linspace(-0.1, 0.1, 64)
        q = b.decode(b.pack("mirror", 8, x, bias)) + bias
        self.assertLess(abs(np.angle(np.exp(1j * (x - q)))).max(), 0.0011)
