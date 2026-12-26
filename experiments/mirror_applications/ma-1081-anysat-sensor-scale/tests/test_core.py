import tempfile
from pathlib import Path
from unittest import TestCase, mock

import contract
import numpy as np
import torch
from contract import TAGS, VIEWS
from geography import index
from heads import ALT, Head, address, highpass, restore_head, save_head
from sampling import block, middle, normalize, relabel
from score import counts, summarize


class Split(TestCase):
    def test_closed(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            mock.patch.object(contract, "OPEN", Path(folder) / "missing"),
        ):
            with self.assertRaises(RuntimeError):
                contract.allowed("test", "s1", 1)
            for split in ("train", "dev"):
                for s, r in [("spot", 1), ("s1", 2), ("s2", 4)]:
                    with self.assertRaises(ValueError):
                        contract.allowed(split, s, r)
                contract.allowed(split, "s1", 3)

    def test_index(self):
        doc = index()
        ids = set()
        for k, n, areas, folds in [
            ("train", 72, {"t30uxv", "t31tfm"}, {1, 2, 3}),
            ("dev", 20, {"t30uxv", "t31tfm"}, {4}),
            ("test", 64, {"t31tfj", "t32ulu"}, {5}),
        ]:
            rows = doc["sites"][k]
            self.assertEqual(len(rows), n)
            self.assertEqual({r["tile"] for r in rows}, areas)
            self.assertEqual({r["fold"] for r in rows}, folds)
            for r in rows:
                self.assertNotIn(r["patch"], ids)
                ids.add(r["patch"])
                self.assertEqual("spot" in r["objects"], k == "test")
                for s in ["s1", "s2"]:
                    ts = r["objects"][s]
                    self.assertEqual(len(set(ts["index"])), 4)
                    self.assertTrue(all(0 <= i < ts["frames"] for i in ts["index"]))
        self.assertGreater(doc["min_distances_m"]["train_test"], 120000)

    def test_center_and_labels(self):
        x = np.arange(128**2).reshape(128, 128)
        self.assertEqual(middle(x, 24)[0, 0], x[52, 52])
        self.assertEqual(middle(x, 24)[-1, -1], x[75, 75])
        self.assertEqual(
            relabel(np.arange(20)).tolist(),
            [0, 1, 2, 3, 2, 4, 2, 4, 4, 4, 2, 2, 4, 4, 4, 4, 4, 2, 4, -1],
        )

    def test_coarsening(self):
        t = torch.arange(12 * 12).reshape(1, 1, 12, 12).float()
        for r in range(1, 5):
            z = block(t, r)
            torch.testing.assert_close(z.mean(), t.mean())
            self.assertTrue((z[0, 0, :r, :r] == t[0, 0, :r, :r].mean()).all())
            self.assertTrue(torch.equal(z, block(t.unsqueeze(0), r).squeeze(0)))

    def test_no_cross_site_statistics(self):
        x = torch.randn(2, 4, 3, 12, 12)
        x[0, :, 1, :, :] = 0
        y = normalize(x, 3)
        self.assertEqual(float(y[0, :, 1, :, :].abs().sum()), 0)
        self.assertTrue(torch.isfinite(y).all())
        torch.testing.assert_close(normalize(x[:1], 3), y[:1])
        x[1] *= 1000
        torch.testing.assert_close(normalize(x, 3)[0], y[0])


class Views(TestCase):
    def test_replicated_boundary(self):
        x = torch.zeros(1, 3, 3, 1)
        x[:, 0, 0] = 9
        self.assertEqual(
            highpass(x).flatten().tolist(), [5.0, -2.0, 0.0, -2.0, -1.0, 0.0, 0.0, 0.0, 0.0]
        )
        self.assertTrue(torch.equal(highpass(x + 4), highpass(x)))

    def test_anchors(self):
        self.assertEqual(address("s1", 1, "view"), (0, 0))
        self.assertEqual(address("spot", 3, "view"), (1, 1))
        self.assertEqual(address("s2", 4, "swap"), (0, 1.5))
        self.assertEqual(address("s2", 2, "view"), (1, 0.5))
        self.assertEqual(address("s1", 2, "fixed"), (0, 1))
        self.assertEqual(address("s1", 2, "zero"), (0, 0))

    def test_equal_start(self):
        x = torch.randn(3, 4, 4, 1536)
        ref = Head("native", 2)(x, "s2", 1)
        for tag in TAGS:
            h = Head(tag, 2)
            for s in ["s1", "s2"]:
                for r in [1, 3]:
                    self.assertTrue(torch.equal(h(x, s, r), ref))

    def test_interpolation(self):
        h = Head("private", 42)
        with torch.no_grad():
            h.weight.zero_()
            h.bias.copy_(torch.arange(4).float()[:, None].expand(-1, 5))
        x = torch.zeros(1, 1, 1, 1536)
        self.assertEqual(h(x, "s1", 2).flatten()[0], 0)
        self.assertEqual(h(x, "spot", 4).flatten()[0], 3)
        self.assertEqual(h(x, "spot", 4, "interpolate").flatten()[0], 3.5)
        self.assertEqual(h(x, "s1", 2, "interpolate").flatten()[0], 0.5)

    def test_live_coordinate(self):
        x = torch.randn(1, 8, 8, 1536)
        h = Head("view", 23)
        with torch.no_grad():
            h.gain[0].fill_(1)
        exact = h(x, "s1", 1)
        self.assertTrue(torch.equal(h(x, "s2", 3), exact))
        self.assertTrue(torch.equal(h(x, "s1", 3, "swap"), exact))
        self.assertFalse(torch.equal(h(x, "s1", 3), exact))
        torch.testing.assert_close(
            h(x, "s1", 2), 0.5 * (exact + h(x, "s1", 3)), atol=2e-6, rtol=1e-5
        )

    def test_serialization(self):
        x = torch.randn(2, 2, 2, 1536)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)
            for tag in VIEWS:
                orig = Head(ALT.get(tag, tag), 2)
                with torch.no_grad():
                    for p in orig.parameters():
                        p.normal_()
                record = save_head(orig, tag, 1, path)
                decoded, k = restore_head(record, path)
                self.assertEqual(k, tag)
                self.assertTrue(torch.equal(orig(x, "spot", 4, tag), decoded(x, "spot", 4, tag)))
                self.assertEqual(record, save_head(decoded, tag, 1, path))
                f = path / record["file"]
                f.write_bytes(f.read_bytes()[:-1])
                with self.assertRaises(ValueError):
                    restore_head(record, path)

    def test_confusion_valid_pixels_and_empty_classes(self):
        labels = torch.tensor([[[-1, 1], [0, 1]], [[2, 2], [2, 2]]])
        pred = torch.tensor([[[4, 1], [1, 1]], [[2, 2], [2, 2]]])
        cm = counts(pred, labels)
        self.assertEqual(cm.sum(), 7)
        self.assertEqual(cm[0, 0, 1], 1)
        iou, f1, per = summarize(cm)
        np.testing.assert_allclose(iou, [1 / 3, 1])
        np.testing.assert_allclose(f1, [0.4, 1])
        np.testing.assert_allclose(per[0], [0, 2 / 3, 0, 0, 0])
