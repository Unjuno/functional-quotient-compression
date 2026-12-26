from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
from cohorts import PANELS, OPS, rules, hot, init, Sample
from data import stamp, parse
from serving import Stored, Base, Private, dump, restore, materialize, stats, resident, NAMES
from speed import schedule, reduce_times


class CacheCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        init()
        torch.manual_seed(92)
        cls.base = Base("dhe").eval()
        cls.keys = torch.tensor([3, 19, 44], dtype=torch.int32)
        cls.x = torch.tensor([[2, 1], [3, 3], [6, 20], [4, 19], [7, 44],
                              [7, 19], [19, 100]], dtype=torch.int32)

    def test_guard_and_disjoint_dates(self):
        r = rules()
        for w in PANELS:
            event = f'{w["remainder"]},1,not-a-rating,{stamp(w["audit"])}'.encode()
            self.assertIsNone(parse(event, r, False))
            with self.assertRaises(ValueError):
                parse(event, r, True)

    def test_frequency_tie(self):
        ids = torch.cat((torch.arange(1, 1060), torch.tensor([1059, 1058]))).to(torch.int32)
        train = Sample(torch.stack((ids, ids), 1), torch.ones(len(ids)), np.arange(len(ids)))
        for k, keys in hot(train).items():
            self.assertEqual(keys.tolist(), [*range(1, k-1), 1058, 1059])

    def test_mixed_miss_hit_serve(self):
        for op in ["dhe", *OPS]:
            m = self.base if op == "dhe" else Private(self.base, op, self.keys).eval()
            if op != "dhe":
                with torch.no_grad():
                    m.code.normal_()
            cache, _ = materialize(m, self.keys)
            other = restore(dump(cache))
            self.assertEqual(dump(other), dump(cache))
            self.assertNotIn("code", other.state_dict())
            self.assertLess(resident(other), len(dump(other)))
            for rows in ([0, 2, 6], [1, 3, 4, 5], [1], [6], list(range(len(self.x)))):
                x = self.x[rows]
                torch.testing.assert_close(other(x), m(x), atol=2e-5, rtol=0)
                self.assertTrue(torch.equal(cache(x), other(x)))
            with self.assertRaises(AssertionError):
                restore(dump(cache) + b"!")

    def test_number_of_decoder_rows(self):
        m, _ = materialize(self.base, self.keys)
        seen = []
        hook = m.base.decoder.register_forward_pre_hook(lambda _, args: seen.append(len(args[0])))
        try:
            m(self.x)
        finally:
            hook.remove()
        info = stats(m, 7, 4)
        self.assertEqual(seen, [10])
        self.assertEqual(info["decoder_rows"], 10)
        self.assertAlmostEqual(info["macs"] * 7, 10 * 8448 + 16 * 7)

    def test_equal_packed_bytes(self):
        payloads = {}
        for op in OPS:
            m = Private(self.base, op, self.keys)
            cache, _ = materialize(m, self.keys)
            payloads[op] = dump(cache)
        self.assertEqual(len(payloads["rotate"]), len(payloads["replace"]))
        self.assertEqual(payloads["gain"], payloads["rotate"])
        self.assertGreater(len(payloads["bias"]), len(payloads["rotate"]))

    def test_stale_keys_and_repeated_keys(self):
        m = Private(self.base, "rotate", self.keys)
        with self.assertRaises(AssertionError):
            materialize(m, self.keys + 1)
        with self.assertRaises(AssertionError):
            Stored(self.base, self.keys * 0, torch.zeros(3, 16))

    def test_schedule(self):
        for batch in (1, 64, 512):
            starts, perms = schedule(1452, 107620, batch)
            self.assertEqual((len(starts), len(perms)), (192, 208))
            self.assertEqual((starts[0], starts[-1]), (0, 1452 - batch))
            self.assertTrue(all(sorted(p) == list(range(len(NAMES))) for p in perms))
            self.assertEqual(reduce_times([1000000] * 192, batch)["qps"], batch * 1000)


if __name__ == "__main__":
    unittest.main()
