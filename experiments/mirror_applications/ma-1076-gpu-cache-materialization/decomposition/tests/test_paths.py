from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
from paths import paths, encode_path, decode_path, NAMES
from serving import Base, Private, materialize
from cohorts import init


class Paths(unittest.TestCase):
    @torch.inference_mode()
    def test_conversions(self):
        init()
        torch.manual_seed(123)
        m = Base("dhe").eval()
        keys = torch.tensor([1, 5, 7], dtype=torch.int32)
        v = Private(m, "rotate", keys).eval()
        v.code.uniform_(-3, 3)
        models = paths({"dhe": m, "rotate.3": v, "stored.dhe.3": materialize(m, keys)[0],
                        "stored.rotate.3": materialize(v, keys)[0]}, 3)
        self.assertEqual(list(models), NAMES)
        x = torch.tensor([[5, 7], [6, 6], [3, 7], [2, 10]], dtype=torch.int32)
        for name, server in models.items():
            pair = v if name.startswith("rotate") else m
            raw = encode_path(server)
            other = decode_path(raw)
            self.assertEqual(encode_path(other), raw)
            self.assertTrue(torch.equal(other(x), server(x)))
            torch.testing.assert_close(pair(x), other(x), rtol=0, atol=2e-5)


if __name__ == "__main__":
    unittest.main()
