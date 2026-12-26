"""Shared MMoE controls, task views and inference codec for MA-1070."""
import copy
import json
import struct

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

METHODS = ("uniform", "native", "gain", "film", "rank1", "mirror", "private")
SCHEMA = {
    "format": "MA1070-F32LE-v1",
    "fields": ["user_id", "video_id%4096", "tab", "hourmin//100",
               "min(23,floor(log2(1+duration_ms)))"],
    "targets": ["is_click", "is_like"],
    "cards": [1000, 4096, 15, 24, 24], "dims": [8, 8, 4, 2, 2],
    "architecture": "6 affine 24x32, view, ReLU, softmax mixture, 32x16 ReLU, 16x1 logit",
}


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.fields = nn.ModuleList(nn.Embedding(n, d) for n, d in
                                    zip(SCHEMA["cards"], SCHEMA["dims"]))

    def forward(self, x):
        return torch.cat([emb(x[:, j]) for j, emb in enumerate(self.fields)], dim=1)


class MMoE(nn.Module):
    def __init__(self, method):
        super().__init__()
        if method not in METHODS:
            raise ValueError(method)
        self.method = method
        self.encoder = Encoder()
        self.experts = nn.Linear(24, 6 * 32)
        gates = nn.ModuleList(nn.Linear(24, 6) for _ in range(2))
        if method != "uniform":
            self.gates = gates
        self.towers = nn.ModuleList(nn.Sequential(nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))
                                    for _ in range(2))
        if method == "private":
            self.encoder2 = copy.deepcopy(self.encoder)
            self.experts2 = copy.deepcopy(self.experts)
        elif method in ("gain", "mirror"):
            self.code = nn.Parameter(torch.zeros(2, 6, 16))
        elif method == "film":
            self.code = nn.Parameter(torch.zeros(2, 6, 64))
        elif method == "rank1":
            self.code = nn.Parameter(torch.ones(2, 6, 56))

    def task_view(self, h, task, intervention):
        if self.method == "film":
            gain, shift = self.code[task].chunk(2, dim=-1)
            return h * (1 + gain) + shift
        if self.method not in ("gain", "mirror") or intervention == "zero":
            return h
        code = self.code[1 - task if intervention == "swap" else task]
        if self.method == "gain":
            return h * (1 + code.repeat_interleave(2, dim=-1))
        a, b = h[..., ::2], h[..., 1::2]
        c, s = code.cos(), code.sin()
        return torch.stack((c * a - s * b, s * a + c * b), -1).flatten(-2)

    def forward(self, x, intervention="normal", return_gate=False):
        shared = self.encoder(x)
        if self.method != "rank1":
            pre = self.experts(shared).view(-1, 6, 32)
        results, routing = [], []
        for task in range(2):
            z = self.encoder2(x) if self.method == "private" and task == 1 else shared
            if self.method == "rank1":
                r, s = self.code[task].split([24, 32], dim=-1)
                # Equivalent to W_e * (s_e r_e^T). Scale the bias with s_e as well.
                weight = self.experts.weight.view(6, 32, 24) * r[:, None, :] * s[:, :, None]
                bias = self.experts.bias.view(6, 32) * s
                h = F.linear(z, weight.reshape(-1, 24), bias.flatten()).view(-1, 6, 32)
            elif self.method == "private" and task == 1:
                h = self.experts2(z).view(-1, 6, 32)
            else:
                h = self.task_view(pre, task, intervention)
            if self.method == "uniform":
                gate = z.new_full((len(x), 6), 1 / 6)
            else:
                gate = self.gates[task](z).softmax(dim=1)
            routing.append(gate)
            mixture = torch.bmm(gate[:, None, :], h.relu()).squeeze(1)
            results.append(self.towers[task](mixture))
        logits = torch.cat(results, dim=1)
        return (logits, torch.stack(routing, dim=1)) if return_gate else logits


def payload(model):
    parts, layout = [], []
    for key, value in model.state_dict().items():
        if value.dtype != torch.float32:
            raise ValueError("codec expects FP32")
        parts.append(value.detach().contiguous().numpy().astype("<f4", copy=False).tobytes())
        layout.append([key, list(value.shape)])
    header = json.dumps(dict(SCHEMA, method=model.method, layout=layout),
                        sort_keys=True, separators=(",", ":")).encode()
    return struct.pack("<I", len(header)) + header + b"".join(parts)


def restore(blob):
    size, = struct.unpack("<I", blob[:4])
    header = json.loads(blob[4:4 + size])
    if any(header[k] != v for k, v in SCHEMA.items()):
        raise ValueError("bad inference schema")
    state, pos = {}, 4 + size
    for name, shape in header["layout"]:
        n = int(np.prod(shape))
        state[name] = torch.from_numpy(np.frombuffer(blob, "<f4", count=n, offset=pos)
                                      .copy().reshape(shape))
        pos += 4 * n
    if pos != len(blob):
        raise ValueError("trailing bytes")
    model = MMoE(header["method"])
    model.load_state_dict(state, strict=True)
    if payload(model) != blob:
        raise ValueError("noncanonical roundtrip")
    return model.eval()


def cost(method):
    # Per event, both target logits. Report dense MACs and affine view arithmetic separately.
    banks = 2 if method in ("rank1", "private") else 1
    dense = banks * 24 * 6 * 32 + (0 if method == "uniform" else 2 * 24 * 6)
    dense += 2 * (6 * 32 + 32 * 16 + 16)
    return dict(dense_macs=dense,
                view_ops_per_row={"gain": 384, "film": 768, "mirror": 1152}.get(method, 0),
                view_ops_per_batch={"gain": 192, "film": 384, "rank1": 2 * (2 * 4608 + 192)}.get(method, 0),
                sin_cos_per_batch=384 if method == "mirror" else 0)
