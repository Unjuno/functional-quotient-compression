import numpy as np, sys, time, json, csv, hashlib
from pathlib import Path

P = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
modes = ["fixed", "ordered", "independent", "coherent", "mirror"]


def rot(i, x):
    return np.cos(x / 2) * np.eye(2) - 1j * np.sin(x / 2) * P[i]


def gate(a, b, reverse):
    return rot(0, a) @ rot(1, b) if reverse else rot(1, b) @ rot(0, a)


def fit(a, b, rev):
    c, s = np.cos(a / 2), np.sin(a / 2)
    d, t = np.cos(b / 2), np.sin(b / 2)
    u, _, v = np.linalg.svd([[c * d, c * t], [s * d, (-1 if rev else 1) * s * t]])
    return 2 * np.array([np.arctan2(u[1, 0], u[0, 0]), np.arctan2(v[0, 1], v[0, 0])])


def pack(m, x):
    h = json.dumps([m, 8, 4, 256]).encode().ljust(96)
    if m == "fixed":
        return (
            h
            + np.array(
                [fit(a * r, b, j) for a, b in x for r, j in [(1, 1), (-1, 0)]], "<f2"
            ).tobytes()
        )
    if m in ("ordered", "mirror"):
        return h + bytes([0, 1, 2, 3]) + x.astype("<f4").tobytes()
    return h + b"".join(
        bytes([j]) + np.array([a * r, b], "<f4").tobytes()
        for a, b in x
        for r, j in [(1, 0), (1, 1), (-1, 0), (-1, 1)]
    )


def decode(b):
    m = json.loads(b[:96])[0]
    if m == "fixed":
        return np.stack(
            [
                gate(float(a), float(c), 0)
                for a, c in np.frombuffer(b[96:], "<f2").reshape(-1, 2)
            ]
        )
    if m in ("ordered", "mirror"):
        x = np.frombuffer(b[100:], "<f4").reshape(-1, 2).astype(float)
        if m == "ordered":
            return np.stack(
                [
                    u
                    for a, c in x
                    for u in [rot(0, a) @ rot(1, c), rot(1, c) @ rot(0, -a)]
                ]
            )
        return np.stack(
            [gate(a * (-1) ** (j // 2), c, j % 2) for a, c in x for j in b[97:99]]
        )
    g = np.stack(
        [
            gate(*np.frombuffer(b[i + 1 : i + 9], "<f4").astype(float), b[i])
            for i in range(96, len(b), 9)
        ]
    ).reshape(8, 4, 2, 2)
    if m == "coherent":
        h = np.kron(np.array([[1, 1], [1, -1]]), np.array([[1, 1], [1, -1]])) / 2
        state = np.kron(h[:, 0, None], np.eye(2))
        g = np.stack(
            [
                (np.einsum("ij,ikl->ikjl", np.eye(4), u).reshape(8, 8) @ state).reshape(
                    4, 2, 2
                )
                for u in g
            ]
        )
        prob = (abs(g) ** 2).sum((2, 3)) / 2
        np.testing.assert_allclose(prob, 0.25)
        g = g / np.sqrt(prob[:, :, None, None])
    return g[:, 1:3].reshape(-1, 2, 2)


def expects(g):
    a = np.einsum("nij,ajk,nlk,bli->nab", g, P, g.conj(), P).real / 2
    return np.concatenate([a, -a], 1)


def run(stage):
    rows = []
    for seed in [1019] if stage == "development" else [101901, 101902, 101903]:
        rng = np.random.default_rng(seed)
        x = rng.uniform(0.3, 2.8, (8, 2))
        ref = expects(
            np.stack([gate(a * r, b, j) for a, b in x for r, j in [(1, 1), (-1, 0)]])
        )
        valid = abs(ref) >= 0.2
        for m in modes:
            start = time.perf_counter()
            b = pack(m, x)
            fit_s = time.perf_counter() - start
            start = time.perf_counter()
            e = expects(decode(b))
            us = (time.perf_counter() - start) * 1e6 / 16
            assert np.array_equal(e, expects(decode(bytes(bytearray(b)))))
            accepted = e.size * 256
            attempts = (
                accepted
                if m != "coherent"
                else int(rng.geometric(0.25, accepted).sum())
            )
            hits = np.random.default_rng(seed + 1).binomial(
                256, ((e + 1) / 2).clip(0, 1)
            )
            rows.append(
                dict(
                    seed=seed,
                    mode=m,
                    bytes=len(b),
                    accuracy=float(((hits[valid] >= 128) == (ref[valid] >= 0)).mean()),
                    mae=float(abs(e - ref).mean()),
                    alias=bool(np.array_equal(e, expects(decode(pack("ordered", x))))),
                    accepted=accepted,
                    attempts=attempts,
                    qubits=3 if m == "coherent" else 1,
                    load_bits=2304 if m == "coherent" else 0,
                    address_h=2 if m == "coherent" else 0,
                    controlled_rotations=8 if m == "coherent" else 0,
                    two_qubit=32 if m == "coherent" else 0,
                    rotations=32 if m == "coherent" else 2,
                    compile_s=fit_s,
                    us=us,
                    updates=0,
                    sha256=hashlib.sha256(b).hexdigest(),
                )
            )
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as out:
            wr = csv.DictWriter(out, fieldnames=rows[0])
            wr.writeheader()
            wr.writerows(rows)
    for m in modes:
        print(
            m,
            np.mean(
                [
                    [
                        v[h]
                        for h in ["bytes", "accuracy", "mae", "alias", "attempts", "us"]
                    ]
                    for v in rows
                    if v["mode"] == m
                ],
                0,
            ),
        )


if __name__ == "__main__":
    run(sys.argv[1])
