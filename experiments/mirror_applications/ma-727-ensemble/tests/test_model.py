import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_flat(self):
        m = torch.nn.Sequential(
            torch.nn.Linear(16, 32), torch.nn.Tanh(), torch.nn.Linear(32, 6)
        )
        x = b.rand(8, 16)
        torch.testing.assert_close(
            m(x).softmax(-1),
            b.predict(torch.nn.utils.parameters_to_vector(m.parameters())[None], x)[0],
        )

    def test_swag(self):
        p = b.load(b.encode(b.rand(16, 742), "swag"))
        self.assertTrue(torch.equal(b.decode(p, "swag"), b.decode(p, "swag")))

    def test_rank(self):
        w = b.rand(16, 4) @ b.rand(4, 742)
        torch.testing.assert_close(
            b.decode(b.load(b.encode(w, "mirror")), "mirror"), w, atol=3e-5, rtol=1e-5
        )
