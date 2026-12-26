from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
from pack import KEYS, MODES, Server, Index, block, check_index, pack, unpack, unpack_gaps
from panels import Sample, NAMES, init
from tables import Predictor, encode


class CodecTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        init()

    def test_edges_and_widths(self):
        for keys in [[1], [3, 15, 27], [1, 2, 64, 65, 66, 129, 65537],
                     [4, 5, 67, 68, 123456], np.arange(1, 70000)]:
            values = np.array(keys, dtype="<i4")
            for mode in MODES[1:]:
                for normalize in (False, True):
                    meta, raw = block(values, mode, normalize)
                    decoder = Index(mode, meta, raw)
                    np.testing.assert_array_equal(values, decoder.recover())
                    if mode != "gaps":
                        self.assertGreater(check_index(decoder, values), len(values))

    def test_rejection(self):
        with self.assertRaises(AssertionError):
            unpack_gaps(b"\x80")
        with self.assertRaises(AssertionError):
            block(np.array([2, 2]), "offsets")
        with self.assertRaises(AssertionError):
            Index("bitset", dict(first=1, step=0, length=0, n=1, maximum=1), b"")

    @torch.inference_mode()
    def test_complete_forward(self):
        train = Sample(torch.tensor([[4, 3], [4, 65200], [16, 6], [28, 70007], [40, 4], [40, 7]],
                                    dtype=torch.int32), torch.tensor([1., 0., 0., 0., 1., 1.]), np.arange(6))
        x = torch.tensor([[1, 7], [16, 6], [1, 1], [28, 2], [40, 70007], [17, 65200]], dtype=torch.int32)
        for name in NAMES:
            m = Predictor.build(name, train).eval()
            m.refresh()
            if hasattr(m, "view"):
                m.view.uniform_(-1, 1)
            raw = encode(m)
            for mode in MODES:
                paid = pack(raw, mode)
                self.assertEqual(unpack(paid)[1], raw)
                server = Server(paid, raw)
                self.assertTrue(torch.equal(m(x), server(x)), (name, mode))
                if server.direct:
                    self.assertFalse(set(server.model.state_dict()) & KEYS)
                if mode == "gaps":
                    self.assertEqual(server.resident, Server(raw).resident)
                if mode != "native":
                    with self.assertRaises(AssertionError):
                        unpack(paid[:-1])

    def test_encoding_length_without_sample_stride(self):
        keys = np.array([4, 16, 64, 16384, 200008], dtype="<i4")
        a, bits = block(keys, "bitset", True)
        b, sparse = block(keys, "bitset", False)
        self.assertGreater(a["step"], b["step"])
        self.assertGreater(len(sparse), len(bits))
        self.assertEqual(b["step"], 1)


if __name__ == "__main__":
    unittest.main()
