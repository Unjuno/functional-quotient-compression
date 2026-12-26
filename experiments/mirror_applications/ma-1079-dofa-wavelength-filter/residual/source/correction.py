"""Paid rank-limited and exact per-list filter exceptions."""
from pathlib import Path
from time import perf_counter
import numpy as np
import torch

from common import ROOT, WORK, dump, read, check, get, digest
from shared import TRACE, DEST, LISTS, PAID, paid, verify_freeze
from model import Generator

OUT = ROOT/"residual"
CACHE = WORK/"residual"
MODES = ["rank1","rank4","rank16","one","others"]
BASES = ["mirror","rank_r","rank_equal","ls_map"]


def manifests():
    verify_freeze()
    a = get(TRACE/"AUDIT.json")
    verify = get(TRACE/"AUDIT_OPENED.json")
    assert a["tracker"] == verify
    return a


def matched_heads(report):
    return {s: read(check(DEST / h["C"]["file"], h["C"]["sha256"]))[0]
            for s,h in report["heads"].items()}


def baseline(name, report):
    if name == "compiled":
        v = report["generators"][name]
        return Generator(check(DEST/v["file"],v["sha256"]))
    return Generator(paid(PAID["generators"][name]))


def correction(path, method, mode, ref, original, wavelengths, dim=768):
    where = wavelengths.index(705)
    spec = dict(base=method, mode=mode, centers_nm=wavelengths, dim=dim, version=1)
    if mode in ("one","others"):
        idx = [i for i in range(len(wavelengths)) if (i == where) == (mode == "one")]
        return dump(path, dict(filters=ref[idx]), indices=idx, **spec)
    if mode not in ("rank1","rank4","rank16"):
        raise ValueError("unsupported residual mode")
    rank = int(mode[4:])
    delta = (ref[where].double()-original[where].double()).reshape(-1, dim)
    u,s,v = torch.linalg.svd(delta,full_matrices=False)
    return dump(path, dict(left=(u[:,:rank]*s[:rank]).float(),right=v[:rank].float()),
                indices=[where], **spec)


def restore(x, waves, entry):
    tensors, spec = entry
    if list(waves) != spec["centers_nm"]:
        return x
    z = x.clone()
    if spec["mode"] in ("one","others"):
        z[spec["indices"]] = tensors["filters"]
    else:
        z[spec["indices"][0]] += (tensors["left"]@tensors["right"]).flatten()
    return z


def interval(hits, original, cells):
    unique, ix = np.unique(cells,return_inverse=True)
    ix = ix.flatten()
    d = (hits.astype(float)-original.astype(float)).mean(0)
    changes = np.bincount(ix,weights=d)
    sizes = np.bincount(ix)
    n = len(unique)
    boot = np.random.default_rng(107995).multinomial(n,np.full(n,1/n),size=2000)
    return np.quantile((boot@changes)/(boot@sizes),[.025,.975]).tolist()
