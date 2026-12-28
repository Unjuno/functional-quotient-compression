import tempfile, unittest
from pathlib import Path
from check import candidates


class Test(unittest.TestCase):
    def test_inventory(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "MZI.h5"
            f.touch()
            self.assertEqual(candidates(d), [str(f)])
