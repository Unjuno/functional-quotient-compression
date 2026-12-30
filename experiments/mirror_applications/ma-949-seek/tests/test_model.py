import unittest
from bench import *


class Tests(unittest.TestCase):
    def test_record(self):
        x = rand(12, 16)
        self.assertTrue(torch.equal(loadcode(encode(x), 12)(11), x[11].half().float()))

    def test_seek(self):
        f = net()
        p = rand(11, 16)
        get = loadcode(encode(rand(12, 16)), 12)
        self.assertTrue(
            torch.equal(
                *[
                    seek("mirror", f, get, p, [131, 130, 0, 131], w)
                    for w in [True, False]
                ]
            )
        )

    def test_joint(self):
        z = rand(1, 176)
        self.assertTrue(
            torch.equal(phase("joint", torch.tensor([10]), z, None), z[:, -16:])
        )
