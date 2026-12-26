"""Same four parent files and two additional deployment formats for AM-01."""
import json
import struct
import sys
from pathlib import Path
import torch
from torch import nn

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / "source"))
from cohorts import CACHE
from serving import Stored, dump, restore
from model import lookup

CONFIG = HERE / "PROTOCOL.json"
P = json.loads(CONFIG.read_text())
NAMES = list(P["methods"])
BATCHES = [1, 8, 32, 64, 128, 256, 512]
TARGET = CACHE / "decomposition"
PREFIX = b"MA1076D1"
EXTENSIONS = {
    "gather": "All users and all movies via DHE. For members use final vectors in table via where, then GMF.",
    "precomputed": "DHE on all, table = 8 cosine values then 8 sine values per item, Givens CCW then mask and GMF."}


class Dense(nn.Module):
    def __init__(self, m, op):
        super().__init__()
        self.cache = m
        self.op = op
        assert m.bias is None and op in EXTENSIONS

    def forward(self, x):
        m = self.cache
        user, item = m.base.embed(x)
        ix, active = lookup(m.keys, x[:, 1])
        t = m.table[ix]
        if self.op == "precomputed":
            c, s = t.chunk(2, dim=1)
            a, b = item[:, ::2], item[:, 1::2]
            t = torch.stack((c * a - s * b, s * a + c * b), dim=-1).flatten(1)
        y = torch.where(active[:, None], t, item)
        return m.base.head(user * y).flatten()


@torch.no_grad()
def paths(models, k=1024):
    orig = models["rotate." + str(k)]
    codes = torch.cat([orig.code.cos(), orig.code.sin()], dim=1)
    pre = Stored(orig.base, orig.keys.clone(), codes)
    d, r = models["stored.dhe." + str(k)], models["stored.rotate." + str(k)]
    return {"dhe.direct": models["dhe"], "dhe.gather": Dense(d, "gather"),
            "dhe.stored": d, "rotate.lazy": orig, "rotate.precomputed": Dense(pre, "precomputed"),
            "rotate.gather": Dense(r, "gather"), "rotate.stored": r}


def encode_path(m):
    if not isinstance(m, Dense):
        return dump(m)
    head = json.dumps(dict(op=m.op, rule=EXTENSIONS[m.op], layout="MA-1076 carrier. Override table semantics."),
                      sort_keys=True, separators=(",", ":")).encode()
    return PREFIX + struct.pack("<I", len(head)) + head + dump(m.cache)


def decode_path(raw):
    if not raw.startswith(PREFIX):
        return restore(raw)
    n, = struct.unpack_from("<I", raw, len(PREFIX))
    start = len(PREFIX) + 4
    header = json.loads(raw[start:start + n])
    assert header["rule"] == EXTENSIONS[header["op"]]
    m = Dense(restore(raw[start + n:]), header["op"]).eval()
    assert encode_path(m) == raw
    return m
