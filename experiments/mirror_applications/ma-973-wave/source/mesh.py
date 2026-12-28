import numpy as np
from pathlib import Path

tau = 2 * np.pi


def mesh(p, db=0):
    a = np.tile(np.eye(8, dtype=complex), (len(p), 1, 1))
    j = 0
    for layer in range(8):
        for i in range(layer % 2, 7, 2):
            th = p[:, j, None] / 2
            ph = np.exp(1j * p[:, j + 1, None])
            j += 2
            u = a[:, i] * ph
            v = a[:, i + 1].copy()
            scale = 10 ** (-db / 20) * np.exp(1j * th)
            a[:, i] = (np.cos(th) * u - np.sin(th) * v) * scale
            a[:, i + 1] = (np.sin(th) * u + np.cos(th) * v) * scale
    assert j == 56
    return a * np.exp(1j * p[:, 56:, None])
