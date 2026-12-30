import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_dense(self):
        d = b.rand(32, 6)
        x = b.rand(3, 12, 32)
        y = b.rand(3, 12, 1)

        def get(m):
            return b.predict(b.load(b.fit(d, x, y, m)), x, m)

        torch.testing.assert_close(get("full"), get("mirror"), atol=1e-5, rtol=1e-5)

    def test_noise(self):
        x = torch.zeros(2, 12, 32)
        u, v = b.predict(
            b.load(b.fit(b.rand(32, 6), x, b.rand(2, 12, 1), "mirror")), x, "mirror"
        )
        torch.testing.assert_close(v, torch.full_like(v, 0.09))

    def test_interval(self):
        self.assertEqual(
            b.score(torch.tensor([0.0, 2.0]), torch.zeros(2), torch.ones(2))[1], 0.5
        )
