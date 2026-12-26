"""Factorized and direct one-logit classifiers and a no-training fold."""

import torch
import torch.nn.functional as F
from bundle import load, store
from frozen import ALL, ALT, TAGS, WORK
from heads import highpass
from torch import nn

GAIN = {"view", "scalar", "common", "spatial", "gate"}
LOCAL = {"view", "scalar", "common", "spatial", "direct", "independent"}
DIM = 1536


def dispatch(tag, policy, sensor, r):
    if tag != ALT.get(policy, policy) and not (tag == "direct" and policy == "folded"):
        raise ValueError("bad intervention")
    if sensor not in ["s1", "s2"] or r not in range(1, 5):
        raise ValueError("bad address")
    t = int(sensor == "s2")
    if policy == "swap":
        t = 1 - t
    a = (r - 1) * 0.5
    if policy in {"spatial", "fixed"}:
        a = 1.0
    if policy == "zero":
        a = 0.0
    return t, a


class Probe(nn.Module):
    def __init__(self, tag, seed):
        super().__init__()
        if tag not in TAGS:
            raise ValueError(tag)
        self.tag = tag
        g = torch.Generator().manual_seed(seed)
        w = torch.randn((1, DIM), generator=g) * 0.01
        n = 4 if tag == "private" else 1
        self.weight = nn.Parameter(w.repeat(n, 1))
        self.bias = nn.Parameter(torch.zeros(n))
        if tag in GAIN:
            self.gain = nn.Parameter(
                torch.zeros(1 if tag == "common" else 2, 1 if tag == "scalar" else DIM)
            )
        elif tag in ["linear", "direct"]:
            self.c = nn.Parameter(torch.zeros(2, DIM))
        elif tag == "independent":
            self.c = nn.Parameter(torch.zeros(4, DIM))
            self.d = nn.Parameter(torch.zeros(4))

    def forward(self, x, s, r, policy=None, dx=None):
        k = self.tag
        name = policy or k
        t, a = dispatch(k, name, s, r)

        def affine(x, w, i, b=None):
            return F.linear(x, w[i : i + 1], None if b is None else b[i : i + 1]).squeeze(-1)

        if k == "private":
            i = 2 * t
            if name == "interpolate":
                y = affine(x, self.weight, i, self.bias)
                return y + a * (affine(x, self.weight, i + 1, self.bias) - y)
            return affine(x, self.weight, i + int(r > 2), self.bias)
        if k in LOCAL:
            dx = highpass(x) if dx is None else dx
        if k in GAIN:
            v = self.gain[0 if k == "common" else t] * a
            x = x + (x if k == "gate" else dx) * v
        z = affine(x, self.weight, 0, self.bias)
        if k in {"linear", "direct"}:
            return z + a * affine(x if k == "linear" else dx, self.c, t)
        if k == "independent":
            left = affine(dx, self.c, 2 * t, self.d)
            right = affine(dx, self.c, 2 * t + 1, self.d)
            return z + (left + a * (right - left))
        if name == "folded":
            raise ValueError("fold into a direct head before serving")
        return z


def fold(head):
    assert head.tag == "view"
    new = Probe("direct", 0)
    with torch.no_grad():
        new.weight.copy_(head.weight)
        new.bias.copy_(head.bias)
        new.c.copy_(head.weight * head.gain)
    return new.eval()


def schema(policy):
    if policy not in ALL:
        raise ValueError(policy)
    kind = "direct" if policy == "folded" else ALT.get(policy, policy)
    meta = {
        "schema": 1,
        "model": kind,
        "policy": policy,
        "address": {"s1": 0, "s2": 1},
        "alpha": "(r-1)/2",
        "d": DIM,
        "anchors": [1, 3],
    }
    if kind in LOCAL:
        meta["local"] = "x-mean3x3, replicate boundary"
    if kind in {"private", "independent"}:
        meta["routing"] = "nearest tie low" if policy == "private" else "linear extrapolation"
        meta["bank"] = ["s1-1", "s1-3", "s2-1", "s2-3"]
    return meta


def save_policy(net, policy, seed, dest=WORK):
    if policy == "folded" and net.tag == "view":
        net = fold(net)
    meta = schema(policy)
    assert meta["model"] == net.tag
    return store(dest / f"{policy}-{seed}.st", net.state_dict(), **meta)


def restore_policy(rec, dest=WORK):
    tensors, meta = load(rec, dest)
    assert schema(meta["policy"]) == meta
    net = Probe(meta["model"], 0)
    net.load_state_dict(tensors, strict=True)
    return net.eval(), meta["policy"]


def optimizer(head):
    groups = [{"params": [v for k, v in head.named_parameters() if k != "gain"], "lr": 0.002}]
    if head.tag in GAIN:
        groups.append({"params": [head.gain], "lr": 0.02})
    return torch.optim.AdamW(groups, weight_decay=0.01, eps=1e-8, betas=(0.9, 0.999))
