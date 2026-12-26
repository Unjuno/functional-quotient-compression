"""Common pointwise classifier, three spatial baselines and two-coordinate contrast control."""

import torch
import torch.nn.functional as F
from bundle import load, store
from contract import ALL, TAGS, WORK, D
from torch import nn

CHANNELS = 1536
CLASSES = 5
LOCAL = {"scalar", "common", "spatial", "free", "view"}
ALT = {"interpolate": "private", "zero": "view", "swap": "view", "fixed": "view"}
FAMILY = {s: int(D["sensors"][s]["family"] == "optical") for s in ALL}


def highpass(x):
    nchw = x.movedim(-1, 1)
    avg = F.avg_pool2d(F.pad(nchw, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
    return x - avg.movedim(1, -1)


def address(sensor, r, policy):
    t = FAMILY[sensor]
    if policy == "swap":
        t = 1 - t
    alpha = (r - 1) * 0.5
    if policy in {"fixed", "spatial"}:
        alpha = 1.0
    if policy == "zero":
        alpha = 0.0
    return t, alpha


class Head(nn.Module):
    def __init__(self, tag, seed):
        super().__init__()
        if tag not in TAGS:
            raise ValueError(tag)
        self.tag = tag
        n = 4 if tag == "private" else 1
        gen = torch.Generator().manual_seed(seed)
        w = torch.randn((CLASSES, CHANNELS), generator=gen) * 0.01
        self.weight = nn.Parameter(w.unsqueeze(0).repeat(n, 1, 1))
        self.bias = nn.Parameter(torch.zeros(n, CLASSES))
        if tag in {"gate", "scalar", "common", "spatial", "view"}:
            self.gain = nn.Parameter(
                torch.zeros(1 if tag == "common" else 2, 1 if tag == "scalar" else CHANNELS)
            )
        if tag == "rank1":
            self.u = nn.Parameter(torch.zeros(2, CHANNELS))
            self.v = nn.Parameter(torch.randn((2, CLASSES), generator=gen) * 0.01)
        if tag == "free":
            self.delta = nn.Parameter(torch.zeros(2, CLASSES, CHANNELS))
            self.offset = nn.Parameter(torch.zeros(2, CLASSES))

    def forward(self, x, sensor, r, policy=None, residual=None):
        policy = policy or self.tag
        if ALT.get(policy, policy) != self.tag:
            raise ValueError(policy)
        t, alpha = address(sensor, r, policy)
        if self.tag == "private":
            i = 2 * t
            if policy == "interpolate":
                a = F.linear(x, self.weight[i], self.bias[i])
                b = F.linear(x, self.weight[i + 1], self.bias[i + 1])
                return a + (b - a) * alpha
            i += int(r > 2)
            return F.linear(x, self.weight[i], self.bias[i])
        if self.tag in LOCAL:
            detail = highpass(x) if residual is None else residual
        if self.tag == "free":
            y = F.linear(x, self.weight[0], self.bias[0])
            return y + alpha * F.linear(detail, self.delta[t], self.offset[t])
        if self.tag == "rank1":
            y = F.linear(x, self.weight[0], self.bias[0])
            rank = F.linear(x, self.u[t : t + 1])
            return y + rank * (alpha * self.v[t])
        if hasattr(self, "gain"):
            term = x if self.tag == "gate" else detail
            x = x + term * (self.gain[0 if self.tag == "common" else t] * alpha)
        return F.linear(x, self.weight[0], self.bias[0])


def schema(policy):
    kind = ALT.get(policy, policy)
    schema = {
        "policy": policy,
        "model": kind,
        "address": FAMILY,
        "anchors": [1, 3],
        "coefficient": "(ratio - 1) / 2",
        "groups": ["radar", "optical"],
        "format": 1,
    }
    if kind in LOCAL:
        schema["contrast"] = {"window": 3, "padding": "replicate", "operator": "x-boxmean"}
    if kind == "private":
        schema["bank_order"] = ["radar1", "radar3", "optical1", "optical3"]
        schema["dispatch"] = "lerp_extrapolate" if policy == "interpolate" else "nearest_tie_low"
    return schema


def save_head(head, policy, seed, dest=WORK):
    assert head.tag == ALT.get(policy, policy)
    return store(dest / f"{policy}-{seed}.st", head.state_dict(), **schema(policy))


def restore_head(record, dest=WORK):
    w, meta = load(record, dest)
    name = meta["policy"]
    assert meta == schema(name)
    head = Head(meta["model"], 0)
    head.load_state_dict(w, strict=True)
    return head.eval(), name


def optimizer(head):
    main = [v for k, v in head.named_parameters() if k != "gain"]
    groups = [{"params": main, "lr": 0.002}]
    if hasattr(head, "gain"):
        groups.append({"params": [head.gain], "lr": 0.02})
    return torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
