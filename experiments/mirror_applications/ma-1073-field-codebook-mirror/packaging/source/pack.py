"""Lossless alternative ID encodings. No access to outcomes is needed."""
import ctypes
from functools import lru_cache
import json
import math
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
import torch

THIS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(THIS.parent / "source"))
from panels import CACHE, ROOT, sha
from tables import decode, encode

assert sys.byteorder == "little"
CPP = Path(__file__).with_name("ranks.cpp")
TARGET = CACHE / "packed"
MODES = ("native", "offsets", "bitset", "gaps")
KEYS = {"users.keys", "movies.keys", "u", "i"}
DETAIL = {
    "offsets": "Sorted unsigned (key-first)/step. Search for exact membership.",
    "bitset": "Rank of (key-first)/step in uint64 LSB bitmap plus unsigned prefix per word.",
    "gaps": "Unsigned LEB128 of differences in sorted (key-first)/step, starting with zero."
}


@lru_cache(maxsize=1)
def compiled():
    assert not TARGET.resolve().is_relative_to(ROOT.parents[2])
    path = TARGET / ("ranks-" + sha(CPP)[:16] + ".so")
    path.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
    if not path.exists():
        subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-O3", "-mpopcnt",
                        "-shared", "-fPIC", str(CPP), "-o", str(path)], check=True)
    lib = ctypes.CDLL(str(path))
    fn = lib.lookup
    pointer, i64 = ctypes.c_void_p, ctypes.c_int64
    fn.argtypes = [pointer, i64, i64, i64, i64, ctypes.c_uint32, i64, pointer, pointer,
                   ctypes.c_int, pointer, pointer]
    fn.restype = None
    return fn


def gap_bytes(z):
    out = bytearray()
    for d in np.diff(z, prepend=np.int64(0)):
        k = int(d)
        assert k >= 0
        while k >= 128:
            out.append(128 | (k & 127))
            k >>= 7
        out.append(k)
    return bytes(out)


def unpack_gaps(buf):
    vals, state, shift, pos = [], 0, 0, 0
    for b in buf:
        state |= (int(b) & 127) << shift
        if b >= 128:
            shift += 7
            assert shift <= 28
        else:
            pos += state
            vals.append(pos)
            state, shift = 0, 0
    assert shift == 0
    return np.array(vals, dtype=np.int64)


def block(keys, mode, normalize=True):
    k = keys.astype(np.int64)
    assert len(k) and k.ndim == 1 and np.all(np.diff(k) > 0)
    base = int(k[0])
    step = int(np.gcd.reduce(np.diff(k))) if normalize and len(k) > 1 else 1
    z = (k - base) // step
    hi = int(z[-1])
    width = 2 if (len(k) if mode == "bitset" else hi) <= 65535 else 4
    dtype = "<u" + str(width)
    if mode == "gaps":
        data = gap_bytes(z)
        width = 1
    elif mode == "offsets":
        data = z.astype(dtype).tobytes()
    else:
        assert mode == "bitset"
        bits = np.zeros(1 + hi // 64, dtype="<u8")
        np.bitwise_or.at(bits, z // 64, np.left_shift(np.uint64(1), (z % 64).astype(np.uint64)))
        counts = np.bitwise_count(bits)
        prefix = np.cumsum(counts, dtype=np.uint64) - counts
        assert int(counts.sum()) == len(k)
        data = bits.tobytes() + prefix.astype(dtype).tobytes()
    meta = dict(first=base, step=step, maximum=hi, width=width, n=len(k), length=len(data))
    return meta, data


class Index:
    def __init__(self, mode, meta, raw):
        self.meta = meta
        self.mode = mode
        m = meta
        assert m["step"] > 0 and m["n"] > 0 and len(raw) == m["length"]
        assert 0 <= m["maximum"] <= 2**32 - 1
        self.lookup = None if mode == "gaps" else compiled()
        self.prefix = None
        dt = "<u" + str(meta["width"])
        if mode == "bitset":
            words = 1 + m["maximum"] // 64
            assert m["width"] in (2, 4) and len(raw) == words * (8 + m["width"])
            self.data = np.frombuffer(raw, dtype="<u8", count=words).copy()
            self.prefix = np.frombuffer(raw, dtype=dt, offset=words * 8).copy()
            expected = np.cumsum(np.bitwise_count(self.data), dtype=np.uint64)
            assert int(expected[-1]) == m["n"] and self.prefix[0] == 0
            assert np.array_equal(self.prefix[1:], expected[:-1])
        elif mode == "offsets":
            assert m["width"] in (2, 4) and len(raw) == m["n"] * m["width"]
            self.data = np.frombuffer(raw, dtype=dt).copy()
        else:
            assert mode == "gaps" and m["width"] == 1
            self.data = unpack_gaps(raw)
        self.ptr = self.data.ctypes.data
        self.before = self.prefix.ctypes.data if self.prefix is not None else None

    def recover(self):
        if self.mode == "bitset":
            z = np.flatnonzero(np.unpackbits(self.data.view("u1"), bitorder="little"))
        else:
            z = self.data.astype(np.int64)
        assert len(z) == self.meta["n"] and z[0] == 0 and z[-1] == self.meta["maximum"]
        assert np.all(np.diff(z) > 0)
        values = self.meta["first"] + self.meta["step"] * z
        assert 0 < values[0] and values[-1] <= 2**31 - 1
        return values.astype("<i4")

    def __call__(self, ids):
        assert ids.dtype == torch.int32 and ids.device.type == "cpu" and ids.ndim == 1
        pos = torch.empty(len(ids), dtype=torch.int64)
        ok = torch.empty(len(ids), dtype=torch.bool)
        m = self.meta
        self.lookup(ids.data_ptr(), ids.stride(0), len(ids), m["first"], m["step"], m["maximum"],
                    m["n"], self.ptr, self.before, m["width"], pos.data_ptr(), ok.data_ptr())
        return pos, ok

    @property
    def resident(self):
        return self.data.nbytes + (0 if self.prefix is None else self.prefix.nbytes)


def split(raw):
    size, = struct.unpack_from("<I", raw)
    assert 0 < size <= len(raw) - 4
    return json.loads(raw[4:4 + size]), raw[4 + size:]


def join(head, data):
    buf = json.dumps(head, sort_keys=True, separators=(",", ":")).encode()
    return struct.pack("<I", len(buf)) + buf + b"".join(data)


def pack(original, mode, normalize=True):
    assert mode in MODES
    if mode == "native":
        return original
    h, raw = split(original)
    index, parts, cursor = {}, [], 0
    for name, shape, dtype in h["layout"]:
        n = np.dtype(dtype).itemsize * math.prod(shape)
        data = raw[cursor:cursor + n]
        cursor += n
        if name in KEYS:
            assert np.dtype(dtype) == np.dtype("<i4") and len(shape) == 1
            index[name], data = block(np.frombuffer(data, dtype=dtype), mode, normalize)
        parts.append(data)
    assert cursor == len(raw) and len(index) in (1, 2)
    h["index"] = dict(mode=mode, description=DETAIL[mode], fields=index,
                      rule="Reject off-grid or absent keys. Layout describes decoded arrays.")
    return join(h, parts)


def unpack(raw):
    h, body = split(raw)
    if "index" not in h:
        return "native", raw, {}
    encoding = h.pop("index")
    mode = encoding["mode"]
    assert encoding["description"] == DETAIL[mode]
    meta = encoding["fields"]
    index, out, start = {}, [], 0
    for name, shape, dtype in h["layout"]:
        if name in KEYS:
            m = meta[name]
            size = m["length"]
            assert shape == [m["n"]]
            key = Index(mode, m, body[start:start + size])
            out.append(key.recover().tobytes())
            index[name] = key
        else:
            size = np.dtype(dtype).itemsize * math.prod(shape)
            out.append(body[start:start + size])
        start += size
    assert start == len(body) and set(index) == set(meta)
    return mode, join(h, out), index


class Server:
    """Verify by transient expansion. Keep only the paid rank tables in direct modes."""
    def __init__(self, raw, original=None):
        mode, recovered, index = unpack(raw)
        if original is not None:
            assert original == recovered
        assert pack(recovered, mode) == raw
        self.model = m = decode(recovered)
        self.mode = mode
        self.direct = mode in ("offsets", "bitset")
        assert encode(m) == recovered
        self.index = {}
        if self.direct:
            self.index = index
            for field in index:
                path, _, name = field.rpartition(".")
                delattr(m.get_submodule(path), name)
            assert not (set(m.state_dict()) & KEYS)
        self.resident = sum(v.element_size() * v.numel() for v in m.state_dict().values())
        self.resident += sum(v.resident for v in self.index.values())
        self.index_resident = (sum(v.resident for v in self.index.values()) if self.direct else
                               sum(v.element_size() * v.numel() for k, v in m.state_dict().items() if k in KEYS))
        self.index_storage = sum(v.meta["length"] for v in index.values()) if index else self.index_resident
        self.header = 4 + struct.unpack_from("<I", raw)[0]
        assert len(raw) == self.resident - self.index_resident + self.index_storage + self.header

    def __call__(self, x):
        m = self.model
        if not self.direct:
            return m(x)
        if m.name == "prior":
            j, known = self.index["i"](x[:, 1])
            return torch.where(known, m.values[j], m.default)
        if hasattr(m, "users"):
            u, known = self.index["users.keys"](x[:, 0])
            i, seen = self.index["movies.keys"](x[:, 1])
            first = torch.where(known[:, None], m.users.emb(u), m.users.fallback)
            second = torch.where(seen[:, None], m.movies.emb(i), m.movies.fallback)
        else:
            u, known = self.index["u"](x[:, 0])
            i, seen = self.index["i"](x[:, 1])
            if m.name == "dhe":
                a, b = m.decoder(torch.cat((x[:, 0], x[:, 1] + 400000))).chunk(2)
            else:
                a, b = m.book(u, 0), m.book(i, 1)
            first = torch.where(known[:, None], a, m.means[0])
            second = torch.where(seen[:, None], b, m.means[1])
        return m.interact(first, second)


def check_index(index, keys):
    # Every train key, its adjacent integers, and out-of-domain integer limits.
    probes = np.unique(np.concatenate((keys, keys - 1, keys + 1,
                                       np.array([-2147483648, -1, 0, 2147483647], dtype="<i4"))))
    assert np.array_equal(index.recover(), keys)
    pairs = torch.zeros((len(probes), 2), dtype=torch.int32)
    pairs[:, 1] = torch.from_numpy(probes)
    pos, ok = index(pairs[:, 1])
    seen = np.isin(probes, keys)
    assert np.array_equal(seen, ok.numpy())
    assert np.array_equal(pos.numpy()[seen], np.searchsorted(keys, probes[seen]))
    assert np.all(pos.numpy()[~seen] == 0)
    return len(probes)
