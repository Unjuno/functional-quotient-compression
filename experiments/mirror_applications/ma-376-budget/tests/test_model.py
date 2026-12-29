from bench import *
import unittest


class Test(unittest.TestCase):
    def test_width(self):
        self.assertEqual([width(i / 6) for i in range(7)], widths)

    def test_size(self):
        self.assertEqual(
            [len(Model(m).dump()) for m in ["mirror", "table"]], [22016, 22144]
        )

    def test_interpolation(self):
        f = Model("table")
        with t.no_grad():
            f.film.normal_()
        t.testing.assert_close(f.correction(0.5), f.film[1:3].mean(0))
