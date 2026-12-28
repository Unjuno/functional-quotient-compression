import numpy as np
import csv, time, sys, json, hashlib
from pathlib import Path

MODES = "table dense cached_table cached_offset serial mirror".split()


def world(seed):
    r = np.random.default_rng(seed)
    return (
        (r.normal(size=(64, 64)) * 0.08).astype("f4"),
        r.normal(size=(8, 64)).astype("f4"),
        r.integers(0, 8, 32, dtype="u1"),
        r.normal(size=(256, 32, 64)).astype("f4"),
    )


def pack(m, w, b, o):
    p = (
        bytes([1, MODES.index(m)])
        + w.astype("<f4").tobytes()
        + b.astype("<f4").tobytes()
    )
    return p + (
        b[(np.arange(8)[:, None] + o) % 8].astype("<f4").tobytes()
        if "table" in m
        else o.tobytes()
    )


def restore(p):
    m = MODES[p[1]]
    w = np.frombuffer(p, "<f4", 4096, 2).reshape(64, 64)
    b = np.frombuffer(p, "<f4", 512, 16386).reshape(8, 64)
    if "table" in m:
        d = np.frombuffer(p, "<f4", offset=18434).reshape(8, 32, 64)
    else:
        d = np.frombuffer(p, "u1", offset=18434)

    def run(x, n):
        out = np.empty_like(x)
        if m == "serial":
            for j in range(32):
                h = np.zeros(64, "f4")
                for i in range(256):
                    h = np.tanh(
                        h @ w + x[i, j] + b[(i + (int(d[j]) if i >= n else 0)) % 8]
                    )
                    out[i, j] = h
            return out
        start = n if m in ("cached_table", "cached_offset", "mirror") else 0
        h = np.zeros((1, 64), "f4")
        for i in range(start):
            h = np.tanh(h @ w + x[i, :1] + b[i % 8])
            out[i] = h
        h = np.broadcast_to(h, (32, 64)).copy()
        if m == "mirror":
            schedule = b[(np.arange(8)[:, None] + d) % 8]
        for i in range(start, 256):
            if i < n:
                v = b[i % 8]
            elif m == "mirror":
                v = schedule[i % 8]
            elif "table" in m:
                v = d[i % 8]
            else:
                v = b[(i % 8 + d) % 8]
            h = np.tanh(h @ w + x[i] + v)
            out[i] = h
        return out

    return run


def main(stage):
    dev = stage == "development"
    rows = []
    for seed in [681] if dev else [68101, 68102, 68103]:
        w, b, o, raw = world(seed)
        for n in [0, 128, 224]:
            x = raw.copy()
            x[:n] = x[:n, :1]
            p = {m: pack(m, w, b, o) for m in MODES}
            fs = {m: restore(p[m]) for m in MODES}
            ref = fs["serial"](x, n)
            test = x.copy()
            test[240:, -1] += 2
            times = {m: [] for m in MODES}
            for i in range(7):
                for m in MODES[i % 6 :] + MODES[: i % 6]:
                    start = time.perf_counter()
                    fs[m](x, n)
                    times[m].append(time.perf_counter() - start)
            for m, f in fs.items():
                z = f(x, n)
                a = f(test, n)
                np.testing.assert_array_equal(z, restore(bytes(bytearray(p[m])))(x, n))
                used = n if m.startswith("cached") or m == "mirror" else 0
                rows.append(
                    dict(
                        seed=seed,
                        prefix=n,
                        mode=m,
                        bytes=len(p[m]),
                        schedule_B=65536 if m == "mirror" else 0,
                        state_B=8192 if m != "serial" else 256,
                        mac=(used + (256 - used) * 32) * 4096,
                        train=0,
                        updates=0,
                        steps=8192,
                        seconds=np.median(times[m]),
                        throughput=8192 / np.median(times[m]),
                        error=np.linalg.norm(z - ref) / np.linalg.norm(ref),
                        leak=max(
                            abs(z[:240] - a[:240]).max(),
                            abs(z[:, :-1] - a[:, :-1]).max(),
                        ),
                        sha256=hashlib.sha256(p[m]).hexdigest(),
                    )
                )
    for r in rows:
        r.update(error=float(r["error"]), leak=float(r["leak"]))
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if not dev:
        with open("RESULTS_CORE.csv", "w") as f:
            wr = csv.DictWriter(f, fieldnames=rows[0])
            wr.writeheader()
            wr.writerows(rows)
    for m in MODES:
        print(
            m,
            len(p[m]),
            *[
                round(
                    np.mean(
                        [
                            r["throughput"]
                            for r in rows
                            if r["mode"] == m and r["prefix"] == n
                        ]
                    )
                )
                for n in [0, 128, 224]
            ],
        )
    print(max(r["error"] for r in rows), max(r["leak"] for r in rows))


if __name__ == "__main__":
    main(sys.argv[1])
