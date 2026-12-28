import csv, sys, json, hashlib, time
from pathlib import Path
import numpy as np

sys.path.insert(0, "../ma-1149-topology/source")
from topology import record
from poles import MODES, fit, restore, positions, spectrum, solve


def groups(room, limit):
    old = json.load(open("../ma-1149-topology/runs/fresh.json"))["inputs"][
        "VUT_FIT_" + room
    ]
    seen = {tuple(record(Path(p))[1]) for p in old}
    g = {}
    for p in sorted((Path("data") / ("VUT_FIT_" + room)).rglob("rir.wav")):
        r = record(p)
        if not r:
            continue
        z, x, _, h = r
        if tuple(x) in seen:
            continue
        seen.add(tuple(x))
        g.setdefault(tuple(x[:3]), []).append((z, x, p, h))
    result = []
    for rows in g.values():
        if len(rows) < 16:
            continue
        z, x, p, h = zip(*rows[:16])
        result.append(
            (
                positions(z[0], x[0][:3]),
                np.stack(x)[:, 3:],
                np.stack(list(map(spectrum, p)), 1),
                dict(zip(map(str, p), h)),
            )
        )
        if len(result) == limit:
            break
    assert len(result) == limit
    return result


def bundle(m, bank, parts):
    return (
        bytes([1, MODES.index(m), len(parts)])
        + (bank.astype("<c8").tobytes() if m in ("mirror", "gain") else b"")
        + b"".join(len(p).to_bytes(2, "little") + p for p in parts)
    )


def decode(b):
    m = MODES[b[1]]
    n = b[2]
    b = b[3:]
    shared = m in ("mirror", "gain")
    if shared:
        bank = np.frombuffer(b, "<c8", 448).reshape(64, 7)
        b = b[3584:]
    for _ in range(n):
        k = int.from_bytes(b[:2], "little")
        p, b = b[2 : 2 + k], b[2 + k :]
        if shared:
            a = bank[:, list(p[:3])]
            p = p[3:42] + a.tobytes() + p[42:]
        yield restore(p)
    assert not b


def run(stage):
    dev = stage == "development"
    cal = groups("L207", 3)
    start = time.perf_counter()
    bank = np.mean([solve(pos, x, y) for pos, x, y, _ in cal], axis=0)
    bank_s = time.perf_counter() - start
    names = ["E112", "D105", "L212"]
    data = cal if dev else [groups(k, 1)[0] for k in names]
    rows = []
    for m in MODES:
        parts = []
        tests = []
        start = time.perf_counter()
        for i, (pos, x, y, _) in enumerate(data):
            seed = 1150 if dev else 115001 + i
            idx = np.random.default_rng(seed).permutation(16)
            tr, q = idx[:10], idx[10:]
            parts.append(fit(m, pos, x[tr], y[:, tr], bank))
            tests.append((x[q], y[:, q], seed))
        p = bundle(m, bank, parts)
        elapsed = time.perf_counter() - start
        for i, (f, g, (x, y, seed)) in enumerate(
            zip(list(decode(p)), list(decode(bytes(bytearray(p)))), tests, strict=True)
        ):
            pred = f(x)
            np.testing.assert_array_equal(pred, g(x))
            start = time.perf_counter()
            for _ in range(200):
                f(x)
            us = (time.perf_counter() - start) * 1e6 / 1200
            err = 20 * np.log10(np.maximum(abs(pred), 1e-6) / np.maximum(abs(y), 1e-6))
            shared = m in ("mirror", "gain")
            rows.append(
                dict(
                    mode=m,
                    room="L207" if dev else names[i],
                    seed=seed,
                    total_bytes=len(p),
                    fit_s_total=elapsed + (bank_s if shared else 0),
                    train_total=30 + 48 * shared,
                    test=6,
                    fit_stages_total=3
                    * (
                        1
                        if m in ("dense", "direct")
                        else 3
                        if m == "rank1"
                        else 4
                        if shared
                        else 2
                    ),
                    terms_query=64 * dict(direct=1, dense=7).get(m, 3),
                    us=us,
                    lsd=float(np.sqrt((err**2).mean(0)).mean()),
                    nmse=float(np.sum(abs(pred - y) ** 2) / np.sum(abs(y) ** 2)),
                    sha256=hashlib.sha256(p).hexdigest(),
                )
            )
        print(
            m, len(p), np.mean([[r["lsd"], r["nmse"], r["us"]] for r in rows[-3:]], 0)
        )
    Path("runs/" + stage + ".json").write_text(
        json.dumps(dict(inputs=[g[3] for g in cal + data], rows=rows), indent=2)
    )
    if not dev:
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    run(sys.argv[1])
