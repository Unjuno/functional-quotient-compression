import unittest
from bench import *


class Tests(unittest.TestCase):
    def test_split(self):
        x = rand(12, 96)
        a, b = split(x).chunk(2, 1)
        torch.testing.assert_close(a + b, x)

    def test_windows(self):
        w = windows(torch.arange(14400)[:, None], 11520, 14400)
        self.assertEqual((w[0, 96], w[-1, -1]), (11520, 14399))

    def test_header(self):
        f = Patch().requires_grad_(False)
        self.assertEqual(
            len(load(pack(*f.parameters(), rand(3, 96)))), len(list(f.parameters())) + 1
        )
