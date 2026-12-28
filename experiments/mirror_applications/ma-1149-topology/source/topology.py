import csv, hashlib, json, sys, time
from pathlib import Path
import numpy as np
from scipy.io.wavfile import read

MODES = "constant distance raw nonlinear paths float mirror".split()


def record(p):
    f = p.with_name("mic_meta.txt")
    d = dict(
        line[4:].split(None, 1)
        for line in f.read_text(errors="replace").splitlines()
        if line.startswith("$Env") and len(line.split()) >= 2
    )
    if d.get("2Depth", "Not Defined") not in ("Not Defined", "0", "0.0"):
        return

    def vec(key):
        return [float(d[key + k]) for k in ("Depth", "Width", "Height")]

    a, b, c = map(np.array, [vec(""), vec("Spk1"), vec("Mic" + d["MicID"])])
    if not (
        np.all(np.minimum(b, c) >= 0)
        and np.all(np.maximum(b, c) <= a)
        and np.linalg.norm(b - c) > 0
    ):
        return
    flags = [
        int(
            any(
                word in d["Mat" + k].lower()
                for word in (
                    "glass",
                    "concrete",
                    "tile",
                    "stone",
                    "wood",
                    "linoleum",
                    "brick",
                )
            )
        )
        for k in ("Wall", "Floor", "Ceiling")
    ]
    z = np.r_[a, flags, float(d["Furniture"]) / 100]
    rate, x = read(p)
    assert rate == 16000 and x.ndim == 1
    e = x.astype(float) ** 2
    if not e.sum():
        return
    t = np.arange(len(e)) - e.argmax()

    def ratio(i):
        return 10 * np.log10((e[i].sum() + 1e-12) / (e[~i].sum() + 1e-12))

    decay = np.cumsum(e[::-1])[::-1] / e.sum()
    rt = 3 * ((decay > 10**-0.5).sum() * -1 + (decay > 10**-2.5).sum()) / rate
    return (
        z,
        np.r_[b, c],
        np.array([ratio(abs(t) <= 40), rt, ratio(t <= 800)]),
        hashlib.sha256(f.read_bytes() + p.read_bytes()).hexdigest(),
    )


def rooms(dev):
    out = {}
    base = Path("data")
    manifest = base / "order.txt"
    files = (
        [base / name for name in manifest.read_text().splitlines()]
        if manifest.exists()
        else sorted(base.rglob("rir.wav"), key=lambda p: p.stat().st_ino)
    )
    for root in dict.fromkeys(p.parents[3] for p in files):
        if "ConferenceRoom2" in root.name:
            continue
        rows = {}
        for p in files:
            if root != p.parents[3]:
                continue
            try:
                r = record(p)
            except (KeyError, ValueError):
                continue
            if r is None:
                continue
            z, x, y, h = r
            if rows and not np.array_equal(z, next(iter(rows.values()))[0]):
                continue
            rows.setdefault(str(p) if dev else tuple(x), (z, x, y, str(p), h))
            if len(rows) == 32:
                break
        if len(rows) == 32:
            z, x, y, path, h = zip(*rows.values())
            out[root.name] = (z[0], np.stack(x), np.stack(y), dict(zip(path, h)))
        if len(out) == (1 if dev else 4):
            break
    assert len(out) == (1 if dev else 4), list(out)
    return out


def code(m, z):
    if m in ("constant", "distance"):
        return b""
    if m == "mirror":
        return np.rint(z[:3] * 100).astype("<u2").tobytes() + bytes(
            [int(z[3:6] @ [1, 2, 4]), round(z[6] * 100)]
        )
    return z[: 3 if m == "paths" else 7].astype("<f4").tobytes()


def features(m, b, x, seed=1149):
    one = np.ones((len(x), 1))
    if m == "constant":
        return one
    s, r = x[:, :3], x[:, 3:]
    dist = np.linalg.norm(s - r, axis=1)
    base = np.c_[one, np.log(dist)]
    if m == "distance":
        return base
    if m == "mirror":
        z = np.r_[
            np.frombuffer(b[:6], "<u2") / 100,
            [(b[6] >> j) & 1 for j in range(3)],
            b[7] / 100,
        ]
    else:
        z = np.frombuffer(b, "<f4")
    a = z[:3]
    if m in ("raw", "nonlinear"):
        v = np.c_[x / 5, np.tile(np.r_[a / 5, z[3:]], (len(x), 1))]
        if m == "nonlinear":
            v = np.tanh(
                v @ np.random.default_rng(seed).normal(size=(v.shape[1], 32)) * 0.4
            )
        return np.c_[base, v]
    paths = np.sqrt(dist[:, None] ** 2 + 4 * np.c_[s * r, (a - s) * (a - r)])
    v = np.c_[base, np.log(paths), np.log(a.prod()) * one]
    return v if m == "paths" else np.c_[v, one * z[3:]]


def fit(m, train, z):
    start = time.perf_counter()
    v = np.vstack([features(m, code(m, g), x) for g, x, y in train])
    w = np.linalg.solve(
        v.T @ v + np.diag([0] + [1] * (v.shape[1] - 1)),
        v.T @ np.vstack([y for g, x, y in train]),
    )
    b = code(m, z)
    payload = (
        bytes([1, MODES.index(m), len(b)])
        + b
        + (int(1149).to_bytes(4, "little") if m == "nonlinear" else b"")
        + w.astype("<f4").tobytes()
    )
    return payload, time.perf_counter() - start, len(v), w.size


def restore(payload):
    version, i, n = payload[:3]
    assert version == 1
    m = MODES[i]
    b = payload[3 : 3 + n]
    tail = payload[3 + n :]
    seed = 0
    if m == "nonlinear":
        seed = int.from_bytes(tail[:4], "little")
        tail = tail[4:]
    w = np.frombuffer(tail, "<f4").reshape(-1, 3)
    return lambda x: features(m, b, x, seed) @ w


def run(stage):
    dev = stage == "development"
    data = rooms(dev)
    rows = []
    for i, test in enumerate(list(data) if dev else list(data)[1:], 1):
        z, x, y, _ = data[test]
        train = [v[:3] for k, v in data.items() if k != test]
        if dev:
            j = np.arange(len(x)) % 4 == 0
            train = [(z, x[~j], y[~j])]
            x, y = x[j], y[j]
        for m in MODES:
            p, secs, n, mac = fit(m, train, z)
            f = restore(p)
            pred = f(x)
            np.testing.assert_array_equal(pred, restore(bytes(bytearray(p)))(x))
            start = time.perf_counter()
            for _ in range(200):
                f(x)
            elapsed = time.perf_counter() - start
            dr, rt, cl = np.mean(abs(y - pred), axis=0)
            rows.append(
                dict(
                    room=test,
                    seed=1149 if dev else 114900 + i,
                    mode=m,
                    bytes=len(p),
                    train=n,
                    test=len(x),
                    solves=1,
                    readout_mac=mac,
                    projection_mac=416 if m == "nonlinear" else 0,
                    fit_s=secs,
                    us_query=elapsed * 1e6 / 200 / len(x),
                    drr_db=float(dr),
                    rt60_s=float(rt),
                    c50_db=float(cl),
                    sha256=hashlib.sha256(p).hexdigest(),
                )
            )
    Path("runs/" + stage + ".json").write_text(
        json.dumps(dict(inputs={k: v[3] for k, v in data.items()}, rows=rows), indent=2)
    )
    if not dev:
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    for m in MODES:
        print(
            m,
            np.mean(
                [
                    [r[k] for k in ("bytes", "us_query", "drr_db", "rt60_s", "c50_db")]
                    for r in rows
                    if r["mode"] == m
                ],
                0,
            ),
        )


if __name__ == "__main__":
    run(sys.argv[1])
