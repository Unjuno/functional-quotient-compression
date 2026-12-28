import argparse, csv, json, time
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parents[1]
PAIRS = [(i, j) for i in range(4) for j in range(4)]
HOLD = {(i, i) for i in range(4)}
TRAIN = [p for p in PAIRS if p not in HOLD]


def run(seed):
    rng = np.random.default_rng(seed)
    d = 32
    w0 = rng.normal(0, 0.1, (d, d)).astype(np.float32)
    u, _ = np.linalg.qr(rng.normal(size=(d, 2)))
    pfull, _ = np.linalg.qr(np.column_stack([u, rng.normal(size=(d, d - 2))]))
    pfull = pfull[:, 2:]
    a = rng.normal(size=4)
    b = rng.normal(size=4)
    rows = []
    for truep in [0, 2, 4, 8, 16]:
        z = {pair: rng.normal(0, 0.2, truep) for pair in PAIRS}
        target = {
            pair: u @ np.array([a[pair[0]], b[pair[1]]])
            + (pfull[:, :truep] @ z[pair] if truep else 0)
            for pair in PAIRS
        }
        yield truep, w0, np.stack([target[x] for x in PAIRS])
