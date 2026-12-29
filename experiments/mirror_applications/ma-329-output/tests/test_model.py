from bench import *
import unittest


class Test(unittest.TestCase):
    def test_size(self):
        f = Model("four")
        g, o = prune(f, "mirror")
        self.assertEqual([len(f.dump()), len(g.dump())], [2496, 1632])

    def test_cut(self):
        f = Model("four")
        a, _ = prune(f, "mirror")
        b, _ = prune(f, "prefix")
        self.assertLessEqual(
            (a.weights() - f.weights()).norm(), (b.weights() - f.weights()).norm()
        )

    def test_exact(self):
        f = Model("four")
        with t.no_grad():
            for j, r in enumerate(ranks["mirror"]):
                z = f.mid[j].reshape(4, 4, 4)
                z[r:] = 0
                z[:, :, r:] = 0
        g, _ = prune(f, "mirror")
        t.testing.assert_close(g.weights(), f.weights())
