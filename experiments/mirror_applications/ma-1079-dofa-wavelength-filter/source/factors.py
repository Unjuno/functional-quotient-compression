"""FP64 calibration in the small hidden Gram space, FP32 inference."""
from hashlib import sha256
from time import perf_counter

import numpy as np
import torch

from common import P, compact, wavelengths, WORK, read
from model import D, Context, Generator, pack


def contexts():
    rng = np.random.default_rng(P["calibration"]["seed"])
    train = wavelengths("train")
    held = P["data"]["held_nm"]
    bank = sorted({n for n in range(420, 2251, 5) if min(abs(n-v) for v in held) > 15} | set(train))
    result = [train]
    for i in range(1, 96):
        result.append(train if i % 5 == 0 else
                      rng.choice(bank, size=int(rng.integers(3, 11)), replace=False).tolist())
    assert all(abs(x-y) > 15 for row in result for x in row for y in held)
    return result


def relative(x, y):
    a, b = x.double(), y.double()
    return float((a-b).norm()/b.norm().clamp_min(1e-20))


def right_atoms(hidden, matrix, count):
    # The columns of matrix are the 768 outputs at each of 256 patch positions.
    # sqrt(E[hh^T]) W has the same right Gram as the tall response matrix / sqrt(n).
    c = hidden.T @ hidden / len(hidden)
    s, v = torch.linalg.eigh(c)
    a = s.clamp_min(0).sqrt()[:, None] * (v.T @ matrix)
    s2, u = torch.linalg.eigh(a @ a.T)
    s = s2.flip(0).clamp_min(0).sqrt()
    if s[count-1] <= 1e-10:
        raise RuntimeError("insufficient calibration rank")
    atoms = (u.flip(1)[:, :count].T @ a) / s[:count, None]
    return atoms, s


def maps(atoms, singular, rank, dim=D):
    x = atoms[:rank].reshape(-1, dim)
    y = atoms[rank:2*rank].reshape(-1, dim)
    weight = singular[rank:2*rank, None, None]
    X = (x.reshape(rank, -1, dim)*weight).reshape(-1, dim)
    Y = (y.reshape(rank, -1, dim)*weight).reshape(-1, dim)
    cross = Y.T @ X
    u, _, vt = torch.linalg.svd(cross, full_matrices=False)
    # Least-squares solution via small normal matrix and pseudoinverse.
    free = cross @ torch.linalg.pinv(X.T @ X, hermitian=True, rtol=1e-12)
    return u @ vt, free


def fit_coeff(matrix, atoms, q=None):
    design = atoms
    if q is not None:
        viewed = (atoms.reshape(-1, len(q)) @ q.T).reshape_as(atoms)
        design = torch.cat([atoms, viewed])
    coeff = (matrix @ design.T) @ torch.linalg.pinv(design @ design.T, hermitian=True, rtol=1e-12)
    state = dict(atom=atoms.float(), code=coeff[:-1].T.float(), offset=coeff[-1].float())
    if q is not None:
        state["map"] = q.float()
    return state


def kernel_stats(generator, reference, nm):
    k, b = generator(nm)
    ref, rb = reference(nm)
    return {"relative": relative(k, ref), "bias": relative(b, rb),
            "band_relative": {str(n): relative(w, v) for n, w, v in zip(nm, k, ref)}}


class Calibrator:
    def __init__(self, native_path):
        start = perf_counter()
        self.native = native = Generator(native_path)
        self.ctx = native.ctx.state_dict()
        self.grid = sorted(wavelengths("train"))
        wtr, self.bias = native(wavelengths("train"))
        self.train = wtr[torch.tensor(wavelengths("train")).argsort()]
        self.lists = contexts()
        hs = torch.cat([native.ctx(w)[0] for w in self.lists]).double()
        h = torch.cat([hs, hs.new_ones(len(hs), 1)], 1)
        self.mat = torch.cat([native.s["weight"], native.s["bias"][:, None]], 1).T.double()*0.01
        self.atoms, self.s = right_atoms(h, self.mat, 2*max(P["calibration"]["ranks"]))
        self.facts = {"contexts": len(self.lists), "bands": len(h),
                      "sha256": sha256(compact(self.lists).encode()).hexdigest(),
                      "singular_energy": (self.s.square()/self.s.square().sum()).tolist(),
                      "shared_fit_wall_s": perf_counter()-start}

    def pair(self, rank):
        q, free = maps(self.atoms, self.s, rank)
        return q, free

    def view(self, rank, q):
        return fit_coeff(self.mat, self.atoms[:rank], q)

    def select(self, path):
        nm = wavelengths("val")
        grid = {}
        for r in P["calibration"]["ranks"]:
            start = perf_counter()
            q, _ = self.pair(r)
            measure = pack(path, "mirror", self.view(r, q), self.ctx, rank=r)
            stats = kernel_stats(Generator(path), self.native, nm)
            grid[str(r)] = {**stats, "wall_s": perf_counter()-start, "bytes": measure["bytes"]}
        chosen = min((int(r) for r in grid if grid[r]["relative"] <= 0.08), default=max(map(int, grid)))
        return chosen, grid

    def export(self, dest, r):
        export = {}
        def save(name, state, context=True, **kw):
            export[name] = pack(dest / (name + ".st"), name, state,
                                self.ctx if context else None, **kw)

        start = perf_counter()
        save("constant", dict(atom=self.train.mean(0, keepdim=True), bias=self.bias), False)
        save("linear_nm", dict(atom=self.train, bias=self.bias, nm=torch.tensor(self.grid)), False)
        for key, rank in (("rank_r", r), ("rank_equal", r+3), ("rank_2r", 2*r)):
            save(key, fit_coeff(self.mat, self.atoms[:rank]), rank=rank)
        projected = Generator(dest / "rank_r.st")(self.grid)[0]
        resid = self.train - projected
        pick = resid.norm(dim=1).argsort(descending=True)[:3]
        save("private", dict(**fit_coeff(self.mat, self.atoms[:r]),
                             delta=resid[pick], nm=torch.tensor(self.grid)[pick]), rank=r)
        rotation, unrestricted = self.pair(r)
        save("mirror", self.view(r, rotation), rank=r)
        save("ls_map", self.view(r, unrestricted), rank=r)
        stats = dict(wall_s=perf_counter()-start, exception_nm=torch.tensor(self.grid)[pick].tolist(),
                     orthogonality_max=float((rotation.T @ rotation-torch.eye(D)).abs().max()),
                     ls_condition=float(torch.linalg.cond(unrestricted)),
                     ls_norm=float(unrestricted.norm()))
        return export, stats


def compile_catalog(dest, native, lists):
    data = {}
    start = perf_counter()
    for key, nm in lists.items():
        w, b = native(nm)
        data[key+".w"] = w
        data[key+".b"] = b
    generation_s = perf_counter()-start
    row = pack(dest / "compiled.st", "compiled", data, catalog=lists)
    return row, generation_s
