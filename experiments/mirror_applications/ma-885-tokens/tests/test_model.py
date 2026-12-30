import unittest
from bench import *


class Tests(unittest.TestCase):
    def test_roundtrip(self):
        x = torch.randint(65, 81, (3, 96)).byte()
        self.assertTrue(torch.equal(parse(provenance(x))[0], x))

    def test_mass(self):
        _, s, t = parse(provenance(torch.zeros(1, 96).byte()))
        torch.testing.assert_close(overlap(s, t).sum(1), torch.ones(32))

    def test_cross(self):
        _, s, t = parse(provenance(torch.zeros(1, 96).byte()))
        torch.testing.assert_close(overlap(s, t)[1, 1:3], torch.tensor([1 / 3, 2 / 3]))
