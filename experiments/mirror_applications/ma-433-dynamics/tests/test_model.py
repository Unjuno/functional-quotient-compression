from bench import *
import unittest


class Test(unittest.TestCase):
    x = np.eye(4, dtype="f")[None]
    bank = compile_bank(
        np.eye(4) * 0.3, np.ones((1, 4, 1)) * 0.1, np.arange(4)[None, None, :] * 0.15
    )

    def pred(self, m):
        return decode(pack(m, [64, 1e-6], self.bank[m]), self.x)[0]

    def test_direct(self):
        np.testing.assert_allclose(self.pred("direct"), self.pred("private"), atol=1e-6)

    def test_fixed(self):
        np.testing.assert_allclose(self.pred("mirror"), self.pred("private"), atol=1e-6)

    def test_distinct(self):
        self.assertGreater(abs(self.pred("shared") - self.pred("private")).max(), 0.01)
