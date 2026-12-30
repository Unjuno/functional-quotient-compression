import unittest
from bench import *


class Tests(unittest.TestCase):
    def test_cost(self):
        self.assertEqual(play("mean", [], torch.arange(3), rand(3, 16, 8))[1], 576)

    def test_route(self):
        w = rand(3, 16)
        torch.testing.assert_close(
            plan("mirror", [w], torch.arange(3)), w.topk(4).indices
        )

    def test_constant(self):
        y = play("all", [torch.ones(3, 16)], torch.arange(3), torch.ones(3, 16, 8))[0]
        self.assertTrue(torch.equal(y, torch.ones_like(y)))
