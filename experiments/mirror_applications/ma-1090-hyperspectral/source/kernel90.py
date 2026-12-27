import csv
from pathlib import Path

import torch
from common import WORK
from factors import right_atoms
from model import Context, Generator, interpolation

indices = [2, 6, 10, 14, 18, 22, 28, 32, 36, 40, 44, 48]
bands = {
    int(r["release_index"]): float(r["wavelength_nm"])
    for r in csv.DictReader(Path("bands.csv").read_text().splitlines())
    if r["kept"] == "1"
}


def nm(offset):
    return [bands[i + offset] for i in indices]


def rotate(a, q):
    return torch.einsum("nbi,bij->nbj", a.reshape(-1, 48, 16), q).reshape_as(a)


def solve(x, y, free):
    a, b = [t.reshape(-1, 48, 16).transpose(0, 1) for t in (x, y)]
    h = a.mT @ b
    if free:
        return torch.linalg.solve(a.mT @ a + 1e-12 * torch.eye(16), h)
    u, _, v = torch.linalg.svd(h)
    return u @ v


def coeff(mat, d):
    return mat @ d.T @ torch.linalg.pinv(d @ d.T, hermitian=True, rtol=1e-12)


def fit():
    native = Generator(WORK / "native.st")
    ctx = {"ctx." + k: v for k, v in native.ctx.state_dict().items()}
    hs = torch.cat([native.ctx(nm(i))[0] for i in [-2, 0, 2]]).double()
    h = torch.cat([hs, hs.new_ones(len(hs), 1)], 1)
    mat = (
        torch.cat([native.s["weight"], native.s["bias"][:, None]], 1).T.double() * 0.01
    )
    a, s = right_atoms(h, mat, 16)
    result = {}
    for n in (8, 9, 16):
        result["rank" + str(n)] = dict(
            ctx, atom=a[:n].float(), coef=coeff(mat, a[:n]).float()
        )
    for k in ["free", "view"]:
        x = a[:8]
        q = solve(x * s[:8, None], a[8:] * s[8:16, None], k == "free")
        for _ in range(3):
            c = coeff(mat, torch.cat([x, rotate(x, q)]))
            u, v = (h @ c).chunk(2, 1)
            q = solve(v @ x, h @ mat - u @ x, k == "free")
        result[k] = dict(
            ctx,
            atom=x.float(),
            coef=coeff(mat, torch.cat([x, rotate(x, q)])).float(),
            q=q.float(),
        )
    result["transpose"] = result["view"]
    anchors = [native(nm(i)) for i in [-2, 0, 2]]
    grid = torch.tensor(sum([nm(i) for i in [-2, 0, 2]], []))
    g, inv = grid.unique(sorted=True, return_inverse=True)
    w = torch.cat([r[0] for r in anchors])
    avg = (
        torch.zeros(len(g), w.shape[1]).index_add_(0, inv, w) / inv.bincount()[:, None]
    )
    result["linear"] = result["nearest"] = {
        "grid": g,
        "atom": avg,
        "bias": anchors[1][1],
    }
    return native, result


def predict(k, d, wl):
    if k in ("linear", "nearest"):
        if k == "linear":
            w = interpolation(wl, d["grid"], d["atom"])
        else:
            w = d["atom"][(torch.tensor(wl)[:, None] - d["grid"]).abs().argmin(1)]
        return w, d["bias"]
    ctx = Context({n[4:]: v for n, v in d.items() if n.startswith("ctx.")})
    h, b = ctx(wl)
    c = torch.cat([h, h.new_ones(len(h), 1)], 1) @ d["coef"]
    w = c[:, :8] @ d["atom"] if "q" in d else c @ d["atom"]
    if "q" in d:
        w += rotate(c[:, 8:] @ d["atom"], d["q"].mT if k == "transpose" else d["q"])
    return w, b
