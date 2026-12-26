import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import common
from common import P, METHODS, wavelengths
from factors import contexts, maps, right_atoms, fit_coeff, compile_catalog
from gates import bootstrap
from model import D, Generator, pack, interpolation
from probe import fit, metrics, scores
from spatial import bucket, cell, cartesian, standardize
from timing import macs


class Checks(unittest.TestCase):
    def test_band_purity(self):
        held = set(P["data"]["held_nm"])
        self.assertFalse(held.intersection(wavelengths("train") + wavelengths("val")))
        self.assertEqual(held.intersection(wavelengths("A")+wavelengths("B")), held)
        self.assertEqual(len(contexts()), 96)
        self.assertTrue(all(abs(v-h)>15 for row in contexts() for v in row for h in held))

    def test_tiff_order(self):
        raw = torch.arange(13).repeat(2, 64, 64, 1).permute(0, 3, 1, 2)
        x = standardize(raw, ["B8A", "B04", "B01"], torch.stack([torch.zeros(13), torch.ones(13)]))
        self.assertEqual(x[0, :, 0, 0].tolist(), [12, 3, 0])

    def test_spatial(self):
        a, b = cartesian(50, 0), cartesian(51, 0)
        self.assertAlmostEqual(np.linalg.norm(a-b), 111.19, places=2)
        self.assertEqual(cell(-1.02, 42.2), "-3_84")
        self.assertEqual(bucket(cell(2.13, 47.33)), bucket(cell(2.0, 47.21)))

    def test_gram_matches_explicit(self):
        g = torch.Generator().manual_seed(1)
        x = torch.randn(100, 9, dtype=torch.double, generator=g)
        w = torch.randn(9, 40, dtype=torch.double, generator=g)
        atoms, s = right_atoms(x, w, 5)
        _, truth, vt = torch.linalg.svd(x@w/10, full_matrices=False)
        torch.testing.assert_close(s, truth[:len(s)])
        torch.testing.assert_close(atoms.T@atoms, vt[:5].T@vt[:5])

    def test_map_recovers_rotation(self):
        x = torch.randn(4, 6, 5, dtype=torch.double)
        q = torch.linalg.qr(torch.randn(5, 5, dtype=torch.double)).Q
        a = torch.cat([x, x@q.T]).flatten(1)
        rot, free = maps(a, torch.ones(8, dtype=torch.double), 4, 5)
        torch.testing.assert_close(rot, q)
        torch.testing.assert_close(free, q)

    def test_decode_matches_full_span(self):
        x = torch.randn(3, 30, dtype=torch.double)
        q = torch.linalg.qr(torch.randn(5, 5, dtype=torch.double)).Q
        y = (x.reshape(-1, 5)@q.T).reshape_as(x)
        w = torch.randn(4, 6, dtype=torch.double) @ torch.cat([x, y])
        s = fit_coeff(w, x, q)
        coeff = torch.cat([s["code"].T, s["offset"][None]])
        torch.testing.assert_close(coeff @ torch.cat([x, y]).float(), w.float())

    def test_interpolate(self):
        ans = interpolation([0, 100, 150, 300], torch.tensor([100, 200]), torch.tensor([[1.], [3.]]))
        self.assertEqual(ans.flatten().tolist(), [1., 1., 2., 3.])

    def test_catalog(self):
        with tempfile.TemporaryDirectory() as tmp:
            table = {"one": [123], "two": [456, 321]}
            def dummy(nm):
                return torch.tensor(nm), torch.tensor(1.)
            meta, _ = compile_catalog(Path(tmp), dummy, table)
            gen = Generator(Path(tmp) / meta["file"])
            self.assertEqual(gen([456, 321])[0].tolist(), [456, 321])
            with self.assertRaises(ValueError):
                gen([321, 456])

    def test_matched_control_cost(self):
        self.assertEqual(macs("mirror", 8), macs("ls_map", 8))
        self.assertEqual(8*256*D + D*D, 11*256*D)
        self.assertGreater(macs("mirror", 8), macs("rank_equal", 8))

    def test_clustering(self):
        q = {m: np.zeros((3, 7)) for m in METHODS}
        q["mirror"][:] = 1
        v = bootstrap(q, ["a"]*5+["b"]*2, 1)
        self.assertEqual(v["mirror"], [0., 0.])
        self.assertEqual(v["native"], [1., 1.])

    def test_ridge_and_recall(self):
        labels = torch.arange(10).repeat(6)
        x = torch.eye(10)[labels]
        head, facts = fit(x, labels, .01, 123)
        self.assertEqual(facts["examples"], 40)
        out = metrics(scores(x, head), labels)
        self.assertEqual(out["macro_f1"], 1)
        self.assertEqual(out["recall"], [1.]*10)

    def test_audit_marker_cannot_be_reopened(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(common, "RUNS", Path(tmp)), patch.object(common, "frozen"), \
                    patch.object(common, "git", return_value="dummy"), patch.object(common, "digest", return_value="x"):
                common.open_audit()
                with self.assertRaises(FileExistsError):
                    common.open_audit()

    def test_retire_changed_freeze(self):
        with patch.object(common, "get", return_value={"hashes": {}}):
            with self.assertRaises(RuntimeError):
                common.frozen()
