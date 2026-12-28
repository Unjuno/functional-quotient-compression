import numpy as np
import time
from scipy.io.wavfile import read
from pathlib import Path

MODES = "direct dense pruned gain mirror rank1".split()
F = np.arange(1, 65) * 25


def basis(pos, receivers):
    r = np.linalg.norm(receivers[:, None] - pos[None], axis=2)
    return np.exp((-2j * np.pi / 343) * F[:, None, None] * r) / r


def positions(z, s):
    return np.vstack([s, s - 2 * np.diag(s), s + 2 * np.diag(z[:3] - s)]).astype("<f4")


def solve(pos, x, y):
    a = basis(pos, x)
    h = a.conj().transpose(0, 2, 1)
    return np.linalg.solve(h @ a + 0.01 * np.eye(len(pos)), h @ y[:, :, None])[:, :, 0]


def prune(pos, x, y):
    w = solve(pos, x, y)
    keep = np.r_[0, np.argsort(np.linalg.norm(w[:, 1:], axis=0))[-2:] + 1]
    return keep, solve(pos[keep], x, y)


def spectrum(p):
    rate, x = read(p)
    assert rate == 16000
    x = x.astype(float)
    return np.fft.rfft(x / np.linalg.norm(x))[F]


def pack(m, pos, w, extra=None):
    return (
        bytes([1, MODES.index(m), len(pos)])
        + pos.astype("<f4").tobytes()
        + w.astype("<c8").tobytes()
        + (b"" if extra is None else extra.astype("<c8").tobytes())
    )


def restore(p):
    version, i, n = p[:3]
    assert version == 1
    pos = np.frombuffer(p, "<f4", n * 3, 3).reshape(n, 3)
    w = np.frombuffer(p, "<c8", offset=3 + n * 12)
    if MODES[i] == "rank1":
        w = w[:64, None] * w[None, 64:]
    elif MODES[i] in ("gain", "mirror"):
        w = w[: 64 * n].reshape(64, n) * w[None, 64 * n :]
    else:
        w = w.reshape(64, n)
    return lambda x: (basis(pos, x) * w[:, None]).sum(2)


def fit(m, pos, x, y, bank):
    if m == "direct":
        return pack(m, pos[:1], solve(pos[:1], x, y))
    if m == "dense":
        return pack(m, pos, solve(pos, x, y))
    keep, w = prune(pos, x, y)
    if m == "pruned":
        return pack(m, pos[keep], w)
    if m == "rank1":
        u, s, v = np.linalg.svd(w, full_matrices=False)
        return pack(m, pos[keep], u[:, 0] * s[0], v[0])
    a = bank[:, keep]
    design = basis(pos[keep], x) * a[:, None]
    if m == "gain":
        design = design.sum(2, keepdims=True)
    g = np.linalg.lstsq(design.reshape(-1, design.shape[2]), y.ravel(), rcond=None)[0]
    return bytes(keep.astype("u1")) + pack(m, pos[keep], np.array([]), g)
