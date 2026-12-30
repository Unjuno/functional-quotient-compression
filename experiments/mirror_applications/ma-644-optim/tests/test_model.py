import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_basis(self):
        q, r = b.project(b.rand(8, 48, 16), "mirror")
        z = q @ r
        torch.testing.assert_close(z.mT @ z, torch.eye(4).expand(8, 4, 4))

    def test_resume(self):
        t = b.rand(8, 48, 16)
        w, s = b.step(t * 0, t, "mirror", b.init("mirror"))
        self.assertTrue(
            torch.equal(
                b.step(w, t, "mirror", s)[0],
                b.step(w, t, "mirror", b.load(b.pack(*s)))[0],
            )
        )

    def test_size(self):
        self.assertEqual(len(b.pack(torch.zeros(8, 48, 16))), 24704)
