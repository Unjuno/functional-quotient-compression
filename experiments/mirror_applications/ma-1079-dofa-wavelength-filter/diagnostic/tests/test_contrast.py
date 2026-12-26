import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))

import unittest
import numpy as np
import torch

from contrast import config, kernel, effects, CONFIGS


class ContrastTests(unittest.TestCase):
    def test_images_and_filter(self):
        a = config("A")
        b = config("A_image")
        c = config("A_filter")
        d = config("A_both")
        self.assertEqual(a["image"], c["image"])
        self.assertEqual(b["image"], d["image"])
        self.assertEqual(a["image"][3], "B05")
        self.assertEqual(b["image"][3], "B06")
        def generator(nm):
            return torch.tensor(nm)[:, None], torch.tensor(sum(nm))
        w, bias = kernel(generator, a)
        img, _ = kernel(generator, b)
        filt, alt_bias = kernel(generator, c)
        self.assertTrue(torch.equal(w, img))
        self.assertEqual(int(alt_bias), int(bias))
        self.assertEqual((filt-w).ravel().tolist(), [0, 0, 0, 35, 0, 0])

    def test_paired_interaction(self):
        scores = {k: np.zeros((3, 4)) for k in CONFIGS}
        scores["A_both"] += 1
        effects_table = effects(scores, ["a", "a", "b", "b"])
        self.assertEqual(effects_table["interaction"], 1)
        self.assertEqual(effects_table["other_context"]["point"], -1)
        self.assertEqual(effects_table["both"]["ci95"], [1, 1])
