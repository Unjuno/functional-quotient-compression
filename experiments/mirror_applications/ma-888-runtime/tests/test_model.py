import unittest
from bench import *


class Tests(unittest.TestCase):
    def test_identity(self):
        x = rand(32, 32)
        args = (
            x,
            rand(16, 16),
            16,
            rand(4, 32, 32),
            torch.zeros(4, 4, 32, 32),
            torch.eye(32).repeat(4, 1, 1),
            [pack(torch.eye(32))] * 4,
        )
        torch.testing.assert_close(play("native", *args), play("mirror", *args))

    def test_map(self):
        self.assertEqual(len(pack(torch.eye(32))), 4224)

    def test_read(self):
        self.assertEqual(read(rand(4, 16), rand(20, 32)).shape, (4, 16))
