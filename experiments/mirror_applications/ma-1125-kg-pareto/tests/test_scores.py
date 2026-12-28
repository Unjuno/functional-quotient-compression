import unittest
from bench import params, predict, t


class Scores(unittest.TestCase):
    def test_candidates(self):
        t.manual_seed(23)
        x = t.tensor([[1, 2, 3, 144], [2, 0, 1, 48]])
        ids = t.tensor([[3, 2], [1, 4]])
        for m in [
            "view",
            "basis",
            "rotate",
            "complex",
            "pair",
            "tucker",
            "quat",
            "kraus",
            "temporal",
        ]:
            p = params(m, 7, 3, True)
            t.testing.assert_close(
                predict(m, p, x, ids), predict(m, p, x).gather(1, ids)
            )

    def test_time(self):
        p = params("view", 7, 3, True)
        x = t.tensor([[1, 2, 3, 0], [1, 2, 3, 168], [1, 2, 3, 24]])
        a, b, c = predict("view", p, x)
        t.testing.assert_close(a, b)
        self.assertFalse(t.allclose(a, c))

    def test_channel(self):
        p = params("kraus", 7, 3, False)
        s = predict("kraus", p, t.tensor([[1, 2, 3, 0]]))
        self.assertTrue((s >= 0).all() and (s <= 8.00001).all())
