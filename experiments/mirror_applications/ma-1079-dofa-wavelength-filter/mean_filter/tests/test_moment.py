from unittest.mock import patch
import unittest
import torch
import numpy as np
from scipy.spatial import cKDTree

import fresh
from moment import (coefficient, spatial_direction, factorize, add_moment, load_models,
                    TARGET, LOG, NAMES, get)
from study import generator_macs
from outcome import paired


class Moments(unittest.TestCase):
    def test_orthogonal_control(self):
        dc=spatial_direction("dc")
        ac=spatial_direction("ac")
        self.assertEqual(float(dc@ac),0)
        self.assertEqual(float(dc.norm()),float(ac.norm()))
        with self.assertRaises(ValueError):
            spatial_direction("bad")

    def test_decomposition(self):
        for tag in ("dc","ac"):
            sign=spatial_direction(tag,4)
            W=torch.randn(16*8,5)
            atoms=torch.randn(3,16*8)
            bank,proj=factorize(W,atoms,sign,8)
            coords=torch.randn(2,5)
            rendered=add_moment(torch.randn(2,3)@bank,coords@proj.T,sign)
            def moment(x):
                return coefficient(x.reshape(-1,16,8),sign)
            torch.testing.assert_close(moment(rendered),moment(coords@W.T))
            torch.testing.assert_close(moment(bank),torch.zeros(3,8),atol=2e-7,rtol=1e-5)

    def test_direction_commutes_with_channel_map(self):
        x=torch.randn(3,16,5,dtype=torch.double)
        t=torch.randn(5,5,dtype=torch.double)
        d=spatial_direction("ac",4)
        torch.testing.assert_close(coefficient(x@t,d),coefficient(x,d)@t)

    def test_spatial_exclusion(self):
        train=cKDTree([[0.,0.]])
        earlier=cKDTree([[7.,0.]])
        self.assertFalse(fresh.eligible([4.,0.],train,earlier))
        self.assertFalse(fresh.eligible([7.4,0.],train,earlier))
        self.assertTrue(fresh.eligible([5.1,0.],train,earlier))

    def test_guard(self):
        with patch.object(fresh,"sealed",side_effect=RuntimeError("frozen")), \
             patch.object(fresh,"panels",side_effect=AssertionError("premature")):
            with self.assertRaisesRegex(RuntimeError,"frozen"):
                fresh.reserve()

    def test_paired_intervals(self):
        c={k:np.zeros((3,4)) for k in NAMES}
        c["rank8_dc"]+=1
        ci=paired(c,["a","b","a","a"],2)
        self.assertEqual(ci["rank8_dc"]["rank9"],[1.,1.])

    def test_same_bytes_and_macs(self):
        files=get(LOG/"PREPARED.json")["files"]
        self.assertEqual(files["rank8_dc"]["bytes"], files["rank8_ac"]["bytes"])
        self.assertEqual(generator_macs("rank8_ac",9),generator_macs("rank8_dc",9))
        self.assertEqual(files["mirror_dc"]["bytes"],files["free_dc"]["bytes"])

    @torch.inference_mode()
    def test_new_wavelengths_without_a_list_table(self):
        import os
        if not (TARGET/"rank8_dc.st").is_file():
            self.skipTest("requires calibrated local artifacts")
        models=load_models(get(LOG/"PREPARED.json")["files"],TARGET)
        waves=[521,515,1211]
        expected,bias=models["native"](waves)
        for name in ("rank8_dc","rank8_ac","mirror_dc","free_dc"):
            gen=models[name]
            self.assertNotIn("catalog",gen.spec)
            kernel,b=gen(waves)
            self.assertTrue(torch.equal(b,bias))
            diff=(kernel-expected).double().reshape(len(waves),256,768)
            self.assertLess(float(coefficient(diff,gen.sign).abs().max()),1e-6)
