import numpy as np, sys, time, csv, json, hashlib
from pathlib import Path
from ase import Atoms, units
from pyscf import gto, dft

path = Path("/dev/shm/mp.model")
sha = "2ddb079cee0e131eaaf6912ba581b394551ead283e95c99cfe78c605d10b5736"
refs = ["pbe", "blyp", "pbe0", "b3lyp"]
modes = ["frozen", "shared", "private", "sparse", "mirror", "rank2"]


def reference(r, xc):
    mol = gto.M(atom=f"H 0 0 0; H 0 0 {r}", basis="sto-3g", verbose=0)
    a = dft.RKS(mol)
    a.xc = xc
    a.grids.level = 1
    e = a.kernel()
    assert a.converged
    return [
        e * units.Hartree,
        -a.nuc_grad_method().kernel()[1, 2] * units.Hartree / units.Bohr,
    ]


def features(calc, r):
    def atoms(d):
        return Atoms("H2", positions=[[0, 0, 0], [0, 0, d]], calculator=calc)

    def h(d):
        return calc.get_descriptors(atoms(d)).sum(0)[::16]

    a = atoms(r)
    return np.array([a.get_potential_energy(), a.get_forces()[1, 2]]), np.stack(
        [h(r), (h(r - 0.0001) - h(r + 0.0001)) / 0.0002]
    )


def ridge(x, y):
    return np.linalg.solve(x.T @ x + 1e-6 * np.eye(x.shape[1]), x.T @ y)


def pack(m, x, y):
    a = x[:, 0].mean(0)
    b = y[:, 0].mean(0)
    X = np.vstack([x[:, 0] - a, 0.1 * x[:, 1]])
    Y = np.vstack([y[:, 0] - b, 0.1 * y[:, 1]])
    w = ridge(X, Y)
    avg = w.mean(1)
    idx = b""
    if m == "frozen":
        parts = []
        w *= 0
    elif m == "shared":
        parts = [avg]
        w = np.tile(avg[:, None], (1, 4))
    elif m == "private":
        parts = [w]
    elif m == "sparse":
        j = np.argsort(-abs(w), axis=0)[:4]
        idx = j.astype("u1").tobytes()
        v = np.stack([ridge(X[:, i], u) for i, u in zip(j.T, Y.T)], 1)
        w *= 0
        w[j, np.arange(4)] = v
        parts = [v]
    else:
        u, s, v = np.linalg.svd(w - avg[:, None], full_matrices=False)
        k = 1 if m == "mirror" else 2
        parts = [avg, u[:, :k], s[:k, None] * v[:k]]
        w = avg[:, None] + parts[1] @ parts[2]
    h = json.dumps([m, refs, 16, 0.0001]).encode().ljust(128)
    return h + idx + b"".join(z.astype("<f8").tobytes() for z in [b - a @ w] + parts)


def decode(b):
    m = json.loads(b[:128])[0]
    v = np.frombuffer(b, "<f8", offset=144 if m == "sparse" else 128)
    o = v[:4]
    v = v[4:]
    if m == "frozen":
        w = np.zeros((16, 4))
    elif m == "shared":
        w = np.tile(v[:, None], (1, 4))
    elif m == "private":
        w = v.reshape(16, 4)
    elif m == "sparse":
        w = np.zeros((16, 4))
        w[np.frombuffer(b[128:144], "u1").reshape(4, 4), np.arange(4)] = v.reshape(4, 4)
    else:
        k = 1 if m == "mirror" else 2
        w = v[:16, None] + v[16 : 16 + 16 * k].reshape(16, k) @ v[-4 * k :].reshape(
            k, 4
        )
    return o, w


def predict(b, e, x):
    o, w = decode(b)
    z = e[:, :, None] + x @ w
    z[:, 0] += o
    return z


def run(stage):
    from mace.calculators import MACECalculator

    assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
    calc = MACECalculator(model_paths=str(path), device="cpu", default_dtype="float64")
    rows = []
    for seed in [1002] if stage == "development" else [100201, 100202, 100203]:
        r = np.random.default_rng(seed).uniform(0.65, 1.35, 20)
        start = time.perf_counter()
        y = np.array([[reference(d, f) for f in refs] for d in r]).transpose(0, 2, 1)
        ref_s = time.perf_counter() - start
        features(calc, r[0])
        start = time.perf_counter()
        e, x = map(np.array, zip(*(features(calc, d) for d in r)))
        base_us = (time.perf_counter() - start) * 5e4
        np.savez(f"runs/{seed}.npz", r=r, reference=y, base=e, features=x)
        for m in modes:
            start = time.perf_counter()
            b = pack(m, x[:10], y[:10] - e[:10, :, None])
            fit = time.perf_counter() - start
            z = predict(b, e[10:], x[10:])
            assert np.array_equal(z, predict(bytes(bytearray(b)), e[10:], x[10:]))
            start = time.perf_counter()
            for _ in range(1000):
                predict(b, e[10:], x[10:])
            us = (time.perf_counter() - start) * 100
            err = abs(z - y[10:]).mean(0)
            rows.append(
                dict(
                    seed=seed,
                    mode=m,
                    bytes=len(b) + path.stat().st_size,
                    extra=len(b),
                    energy=float(err[0].mean()),
                    force=float(err[1].mean()),
                    by_xc=json.dumps(err.tolist()),
                    train=10,
                    test=10,
                    updates=0,
                    refs=80,
                    ref_s=ref_s,
                    fit_s=fit,
                    feature_us=base_us,
                    head_us=us,
                    head_mac=128,
                    checkpoint=sha,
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
                        for h in [
                            "bytes",
                            "extra",
                            "energy",
                            "force",
                            "ref_s",
                            "feature_us",
                            "head_us",
                        ]
                    ]
                    for v in rows
                    if v["mode"] == m
                ],
                0,
            )
            .round(7)
            .tolist(),
        )


if __name__ == "__main__":
    run(sys.argv[1])
