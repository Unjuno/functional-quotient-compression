import numpy as np
import csv, json, sys, time, hashlib
from pathlib import Path

MODES = "sequential cached additive independent mirror".split()


def simplify(seq, native=False):
    if native:
        a = list(seq)
        while True:
            j = next((i for i in range(len(a) - 1) if a[i] == -a[i + 1]), None)
            if j is None:
                return a
            del a[j : j + 2]
    a = []
    for v in seq:
        if a and a[-1] == -v:
            a.pop()
        else:
            a.append(v)
    return a


def world(seed, k):
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 0.05, (8, 16, 16)).astype("<f4")
    x = rng.normal(size=(64, 32, 32)).astype("<f4")

    def atom():
        return int(rng.choice([-1, 1]) * rng.integers(1, 9))

    rows = []
    for _ in range(64):
        a = [atom() for _ in range(12 - 2 * k)]
        for _ in range(k):
            j = rng.integers(len(a) + 1)
            v = atom()
            a[j:j] = [v, -v]
        rows.append(a)
    return w, x, rows


def pack(m, w, rows):
    if m in ("mirror", "cached"):
        rows = [simplify(a, m == "cached") for a in rows]
    codes = np.array(sum(rows, []), "i1")
    if m == "independent":
        w = w[abs(codes) - 1]
    return (
        bytes([1, MODES.index(m), len(rows)])
        + bytes(map(len, rows))
        + codes.tobytes()
        + w.tobytes()
    )


def restore(p):
    m = MODES[p[1]]
    n = p[2]
    sizes = p[3 : 3 + n]
    k = sum(sizes)
    codes = np.frombuffer(p, "i1", k, 3 + n).tolist()
    w = np.frombuffer(p, "<f4", offset=3 + n + k).reshape(-1, 16, 16)
    rows = []
    j = 0
    for size in sizes:
        a = []
        for i in range(size):
            c = codes[j]
            idx = abs(c) - 1
            a.append((idx % 2, 1 if c > 0 else -1, w[j if m == "independent" else idx]))
            j += 1
        rows.append(a)
    return rows, m == "additive"


def render(rows, x, add=False, inv=False):
    y = x.copy()
    for a, z, orig in zip(rows, y, x):
        v = [z[:, :16], z[:, 16:]]
        src = [orig[:, :16], orig[:, 16:]] if add else v
        for side, s, w in reversed(a) if inv else a:
            delta = np.tanh(src[side] @ w)
            if (s > 0) != inv:
                v[1 - side] += delta
            else:
                v[1 - side] -= delta
    return y


def main(stage):
    dev = stage == "development"
    results = []
    for seed in [773] if dev else [77301, 77302, 77303]:
        for k in [0, 2, 4]:
            w, x, seq = world(seed, k)
            ref = render(restore(pack("sequential", w, seq))[0], x.astype(float))
            for m in MODES:
                start = time.perf_counter()
                p = pack(m, w, seq)
                compile_s = time.perf_counter() - start
                a, add = restore(p)
                y = render(a, x, add)
                np.testing.assert_array_equal(
                    y, render(restore(bytes(bytearray(p)))[0], x, add)
                )
                times = []
                for _ in range(5):
                    start = time.perf_counter()
                    z = render(a, render(a, x, add), add, True)
                    times.append(time.perf_counter() - start)
                steps = sum(map(len, a))
                results.append(
                    dict(
                        seed=seed,
                        pairs=k,
                        mode=m,
                        bytes=len(p),
                        steps=steps,
                        mac=steps * 32 * 256 * 2,
                        train=0,
                        updates=0,
                        test=2048,
                        compile_s=compile_s,
                        ms=np.median(times) * 1000,
                        error=np.linalg.norm(y - ref) / np.linalg.norm(ref),
                        cycle=float(np.linalg.norm(z - x) / np.linalg.norm(x)),
                        sha256=hashlib.sha256(p).hexdigest(),
                    )
                )
    Path("runs/" + stage + ".json").write_text(json.dumps(results, indent=2))
    if not dev:
        with open("RESULTS_CORE.csv", "w") as f:
            wr = csv.DictWriter(f, fieldnames=results[0])
            wr.writeheader()
            wr.writerows(results)
    for m in MODES:
        print(
            m,
            *[
                np.mean(
                    [
                        [r[j] for j in ("bytes", "steps", "ms", "error", "cycle")]
                        for r in results
                        if r["mode"] == m and r["pairs"] == k
                    ],
                    0,
                )
                .round(8)
                .tolist()
                for k in [0, 2, 4]
            ],
        )


if __name__ == "__main__":
    main(sys.argv[1])
