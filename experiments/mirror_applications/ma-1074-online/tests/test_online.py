import unittest
from online import Net, windows, np, t


class Check(unittest.TestCase):
    def test_ties(self):
        x = np.zeros((150, 4))
        x[:, 3] = np.arange(150) // 4
        w = windows(x)
        for a, b in zip(w, w[1:]):
            self.assertLess(a[-1, 3], b[0, 3])

    def test_diag(self):
        a, b = Net("diag"), Net("mirror")
        a.g.data.normal_()
        b.load_state_dict(a.state_dict())
        x = t.randint(1, 100, (100, 2))
        t.testing.assert_close(a(x), b(x))

    def test_hash(self):
        a = Net("full")
        x = a.encode(t.arange(100))
        self.assertTrue(x.abs().max() <= 1)
