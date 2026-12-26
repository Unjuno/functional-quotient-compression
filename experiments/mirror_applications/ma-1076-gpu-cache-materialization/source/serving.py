"""Compact hot deployment. All cold items and all users still use DHE."""
import json
import math
import struct
import time

import numpy as np
import torch
from torch import nn

from cohorts import OPS, BUDGETS, BASES
from model import D, SCHEMA, DTYPES, Base, Private, encode, decode, lookup, transformed, cost


def direct(op, k):
    return op if op == "dhe" else f"{op}.{k}"


def cached(op, k):
    return f"stored.{op}.{k}"


NAMES = BASES + [direct(op, k) for k in BUDGETS for op in OPS] + [
    cached(op, k) for k in BUDGETS for op in ["dhe", *OPS]]
assert len(NAMES) == len(set(NAMES)) == 34


class Stored(nn.Module):
    """Only final item vectors on hits. No mutable hit counter in service state."""
    def __init__(self, base, keys, table, bias=None):
        super().__init__()
        assert base.method == "dhe" and len(keys) > 0
        assert keys.dtype == torch.int32 and keys.ndim == 1 and torch.all(keys[1:] > keys[:-1])
        assert table.shape == (len(keys), D) and table.dtype == torch.float32
        assert bias is None or (bias.shape == (len(keys),) and bias.dtype == torch.float32)
        self.base = base.eval().requires_grad_(False)
        self.register_buffer("keys", keys)
        self.register_buffer("table", table)
        self.register_buffer("bias", bias)

    def forward(self, x):
        pos, hit = lookup(self.keys, x[:, 1])
        miss = torch.where(~hit)[0]
        codes = torch.cat((x[:, 0], x[miss, 1] + 400000))
        decoded = self.base.decoder(codes)
        values = self.table[pos]
        values[miss] = decoded[len(x):]
        z = self.base.head(decoded[:len(x)] * values).flatten()
        if self.bias is not None:
            z = z + self.bias[pos] * hit
        return z


@torch.no_grad()
def materialize(model, keys):
    start = time.perf_counter()
    if isinstance(model, Private):
        assert torch.equal(model.keys, keys)
        base = model.base
    else:
        assert model.method == "dhe"
        base = model
    bias = None
    y = base.decoder(keys + 400000)
    if model.method == "bias":
        bias = model.code[:, 0].detach().clone()
    elif model.method != "dhe":
        y = transformed(y, model.code, model.method)
    m = Stored(base, keys.clone(), y.detach().clone(), bias).eval()
    return m, time.perf_counter() - start


INFO = dict(SCHEMA, codec="ma1076-stored-v1",
            cache="sorted movie int32 to FP32 terminal vector and optional logit bias. All misses raw DHE.",
            execution="encode users and movie misses only. Restore original order before GMF.")


def dump(m):
    if not isinstance(m, Stored):
        return encode(m)
    arrays, layout = [], []
    for key, t in m.state_dict().items():
        dtype = DTYPES[t.dtype]
        layout.append([key, list(t.shape), dtype])
        arrays.append(t.detach().cpu().numpy().astype(dtype, copy=False).tobytes())
    h = json.dumps(dict(INFO, layout=layout), separators=(",", ":"), sort_keys=True).encode()
    return struct.pack("<I", len(h)) + h + b"".join(arrays)


def restore(raw):
    size, = struct.unpack_from("<I", raw)
    h = json.loads(raw[4:4 + size])
    if h["codec"] == SCHEMA["codec"]:
        return decode(raw)
    assert all(h.get(k) == v for k, v in INFO.items())
    pos, state = 4 + size, {}
    for key, shape, dtype in h["layout"]:
        assert dtype in DTYPES.values() and key not in state
        n = math.prod(shape)
        arr = np.frombuffer(raw, dtype=dtype, count=n, offset=pos)
        pos += n * np.dtype(dtype).itemsize
        state[key] = torch.from_numpy(arr.copy().reshape(shape))
    assert pos == len(raw)
    m = Stored(Base("dhe"), state["keys"], state["table"], state.get("bias"))
    m.load_state_dict(state, strict=True)
    assert dump(m) == raw
    return m.eval()


def stats(m, n, hits):
    if not isinstance(m, Stored):
        return dict(**cost(m.method), decoder_rows=2 * n if m.method in [*OPS, "dhe"] else 0)
    assert 0 <= hits <= n
    return dict(macs=16 + (2 - hits / n) * 8448, decoder_rows=2 * n - hits,
                extra="Sorted key lookup, gather, miss compaction, scatter, 64 hashes and 144 BN/Mish "
                      "per decoded row, 16 Hadamard products" + (", bias lookup and add" if m.bias is not None else ""))


def resident(m):
    return sum(t.numel() * t.element_size() for t in m.state_dict().values())
