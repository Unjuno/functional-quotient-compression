import numpy as np, time, sys, json, csv, hashlib
from pathlib import Path

I = np.eye(2)
X = I[::-1]
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1])
H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
C = np.eye(4)[[0, 1, 3, 2]]
B = [I, H, H @ np.diag([1, -1j])]
U = [np.kron(b, b) for b in B] + [np.kron(H, I) @ C]
tasks = dict(
    local=[(Z, I), (I, Z), (Z, Z)],
    bell=[(X, X), (Z, Z), (Y, Y)],
    incompatible=[(X, I), (Y, I), (Z, I)],
)
modes = ["independent", "local", "clifford", "mirror"]


def state(a, dev):
    def r(p, x):
        return np.cos(x / 2) * I - 1j * np.sin(x / 2) * p

    v = np.kron(r(X, a[2]), r(X, a[3])) @ C @ np.kron(r(Y, a[0]), r(Y, a[1]))[:, 0]
    return v if dev else v[[0, 3, 2, 1]]


def program(m, k):
    if k == "local":
        return [(0, 2, 1), (0, 1, 1), (0, 3, 1)]
    if k == "incompatible":
        return [(1, 2, 1), (2, 2, 1), (0, 2, 1)]
    if m in ("clifford", "mirror"):
        return [(3, 2, 1), (3, 1, 1), (3, 3, -1)]
    return [(1, 3, 1), (0, 3, 1), (2, 3, 1)]


def pack(m, k, a, dev):
    return (
        json.dumps([m, k, dev, 32]).encode().ljust(96)
        + a.astype("<f4").tobytes()
        + np.array(program(m, k), "i1").tobytes()
    )


def decode(b):
    m, k, dev, _ = json.loads(b[:96])
    a = np.frombuffer(b[96:608], "<f4").reshape(32, 4)
    v = np.stack([state(x.astype(float), dev) for x in a])
    return m, k, v, np.frombuffer(b[608:], "i1").reshape(3, 3)


def run(stage):
    rows = []
    dev = stage == "development"
    for seed in [1022] if dev else [102201, 102202, 102203]:
        a = np.random.default_rng(seed).uniform(-3, 3, (32, 4))
        for k in tasks:
            for m in modes:
                b = pack(m, k, a, dev)
                start = time.perf_counter()
                n, kind, v, p = decode(b)
                assert np.array_equal(p, program(m, k)) and n == m and kind == k
                rng = np.random.default_rng(seed + 100)
                cache = {}
                errors = []
                variance = []
                for j, ((u, mask, s), (x, y)) in enumerate(zip(p, tasks[k])):
                    key = j if m == "independent" else int(u)
                    if key not in cache:
                        prob = abs(v @ U[u].T) ** 2
                        cache[key] = np.stack(
                            [rng.multinomial(256, z, size=64) for z in prob]
                        )
                    signs = s * np.array(
                        [(-1) ** ((i & int(mask)).bit_count()) for i in range(4)]
                    )
                    pred = cache[key] @ signs / 256
                    ref = ((v @ np.kron(x, y).T) * v.conj()).sum(1).real
                    errors.append(pred - ref[:, None])
                    variance.append((1 - ref**2) / 256)
                wall = time.perf_counter() - start
                shots = 32 * 64 * 256 * len(cache)
                rows.append(
                    dict(
                        seed=seed,
                        task=k,
                        mode=m,
                        bytes=len(b),
                        readout_bytes=9,
                        shots=shots,
                        cnot=shots * ((1 if dev else 2) + int(3 in p[:, 0])),
                        rms=float(np.sqrt(np.mean(np.square(errors)))),
                        variance=float(np.mean(variance)),
                        sum_rms=float(np.sqrt(np.mean(np.sum(errors, 0) ** 2))),
                        wall_s=wall,
                        updates=0,
                        states=32,
                        sha256=hashlib.sha256(b).hexdigest(),
                    )
                )
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if not dev:
        with open("RESULTS_CORE.csv", "w") as out:
            wr = csv.DictWriter(out, fieldnames=rows[0])
            wr.writeheader()
            wr.writerows(rows)
    for k in tasks:
        for m in modes:
            print(
                k,
                m,
                np.mean(
                    [
                        [
                            r[h]
                            for h in ["shots", "rms", "variance", "sum_rms", "wall_s"]
                        ]
                        for r in rows
                        if r["mode"] == m and r["task"] == k
                    ],
                    0,
                )
                .round(6)
                .tolist(),
            )


if __name__ == "__main__":
    run(sys.argv[1])
