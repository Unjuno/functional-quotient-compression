import unittest
import tournament as q
import torch as t


class Test(unittest.TestCase):
    def test_norm(self):
        p = q.probs(t.randn(7, 2), t.randn(4, 8))
        t.testing.assert_close(p.sum(-1), t.ones(4, 7))

    def test_product(self):
        self.assertTrue(t.equal(q.signs[0] * q.signs[1], q.signs[2]))

    def test_payload(self):
        a = t.randn(1, 8)
        m, w, s = q.decode(q.pack("mirror", [a]))
        self.assertTrue(t.equal(a, w) and t.equal(s, q.signs))
