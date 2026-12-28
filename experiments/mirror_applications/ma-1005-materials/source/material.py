import numpy as np, json, time, csv, hashlib, sys
from pathlib import Path
from ase import Atoms, units
from ase.calculators.emt import EMT
from ase.data import reference_states, atomic_numbers

path = Path("/dev/shm/mp.model")
sha = "2ddb079cee0e131eaaf6912ba581b394551ead283e95c99cfe78c605d10b5736"
modes = ["frozen", "fixed", "sparse", "scale", "mirror"]
elements = ["Cu", "Ag", "Al", "Ni", "Pd", "Pt"]


def length(s):
    return reference_states[atomic_numbers[s]]["a"] / np.sqrt(2)


def base(s):
    return (
        np.array([[0, 0, 0], [1, 1, 0], [1, 0, 1], [0, 1, 1]]) * length(s) / np.sqrt(2)
    )


def radial(x, k):
    i, j = np.triu_indices(4, 1)
    v = x[i] - x[j]
    r = np.linalg.norm(v, axis=1)
    d = k * r[:, None] - np.linspace(1.8, 4, 12)
    a = np.exp(-0.5 * (d / 0.25) ** 2)
    g = (v / r[:, None])[:, :, None] * (k * a * d / 0.25**2)[:, None, :]
    f = np.zeros((4, 3, 12))
    np.add.at(f, i, g)
    np.add.at(f, j, -g)
    return a.sum(0), f


def ridge(x, y):
    return np.linalg.solve(x.T @ x + 1e-4 * np.eye(x.shape[1]), x.T @ y)


def pack(m, data):
    h = json.dumps([m, 12, 1.8, 4, 0.25, 2.7, elements]).encode().ljust(128)
    if m == "frozen":
        return h
    y = np.concatenate([(a - b).ravel() for s, x, a, b in data])
    if m == "scale":
        v = np.concatenate([b.ravel() for s, x, a, b in data])[:, None]
    else:
        v = np.vstack(
            [
                radial(x, 2.7 / length(s) if m == "mirror" else 1)[1].reshape(-1, 12)
                for s, x, a, b in data
            ]
        )
    w = ridge(v, y)
    if m == "sparse":
        j = abs(w).argsort()[-4:]
        h += j.astype("u1").tobytes()
        w = ridge(v[:, j], y)
    if m == "mirror":
        w = np.r_[w, [length(s) for s in elements]]
    return h + w.astype("<f8").tobytes()


def decode(b):
    m = json.loads(b[:128])[0]
    w = np.frombuffer(b, "<f8", offset=132 if m == "sparse" else 128)
    if m == "sparse":
        v = np.zeros(12)
        v[list(b[128:132])] = w
        w = v
    return m, w


def correct(m, w, s, x, e, f):
    if m == "frozen":
        return e, f
    if m == "scale":
        return e * (1 + w[0]), f * (1 + w[0])
    u, v = radial(x, 2.7 / w[12 + elements.index(s)] if m == "mirror" else 1)
    return e + u @ w[:12], f + v @ w[:12]


def calc(c, s, x):
    a = Atoms(s + "4", positions=x, calculator=c)
    return a.get_potential_energy(), a.get_forces()


def rollout(c, args, s, x, mom):
    a = Atoms(s + "4", positions=x)
    a.set_momenta(mom)
    dt = 0.5 * units.fs

    def step():
        r = a.positions
        return correct(*args, s, r, *calc(c, s, r))

    e, f = step()
    start = e + a.get_kinetic_energy()
    peak = 0
    for _ in range(20):
        a.set_momenta(a.get_momenta() + 0.5 * dt * f)
        a.positions += dt * a.get_velocities()
        e, f = step()
        a.set_momenta(a.get_momenta() + 0.5 * dt * f)
        peak = max(peak, abs(e + a.get_kinetic_energy() - start) / 4)
    return peak


def run(stage):
    from mace.calculators import MACECalculator

    assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
    c = MACECalculator(model_paths=str(path), device="cpu", default_dtype="float64")
    calc(c, "Cu", base("Cu"))
    rows = []
    for seed in [1005] if stage == "development" else [100501, 100502, 100503]:
        rng = np.random.default_rng(seed)

        def examples(s):
            for x in base(s) + rng.normal(0, 0.06, (8, 4, 3)):
                yield s, x, calc(EMT(), s, x)[1], calc(c, s, x)[1]

        train = [a for s in elements[:3] for a in examples(s)]
        for s in ["Cu"] if stage == "development" else elements[3:]:
            xs = base(s) + rng.normal(0, 0.06, (8, 4, 3))
            mom = rng.normal(size=(4, 3)) * np.sqrt(
                units.kB * 100 * Atoms(s + "4").get_masses()[0]
            )
            mom -= mom.mean(0)
            ref = [calc(EMT(), s, x) for x in xs]
            r0 = calc(EMT(), s, base(s))[0]
            for m in modes:
                start = time.perf_counter()
                b = pack(m, train)
                fit = time.perf_counter() - start
                args = decode(b)
                e0 = correct(*args, s, base(s), *calc(c, s, base(s)))[0]
                start = time.perf_counter()
                pred = [correct(*args, s, x, *calc(c, s, x)) for x in xs]
                wall = time.perf_counter() - start
                assert np.array_equal(args[1], decode(bytes(bytearray(b)))[1])
                drift = rollout(c, args, s, xs[0], mom)
                rows.append(
                    dict(
                        seed=seed,
                        element=s,
                        mode=m,
                        bytes=len(b) + path.stat().st_size,
                        extra=len(b),
                        energy=float(
                            np.mean(
                                [
                                    abs(e - e0 - u + r0) / 4
                                    for (e, _), (u, _) in zip(pred, ref)
                                ]
                            )
                        ),
                        force=float(
                            np.mean([abs(f - v) for (_, f), (_, v) in zip(pred, ref)])
                        ),
                        drift=float(drift),
                        atoms_s=32 / wall,
                        wall_s=wall,
                        fit_s=fit,
                        train=24,
                        test=8,
                        updates=0,
                        md_steps=20,
                        mace_calls=30,
                        checkpoint=sha,
                        sha256=hashlib.sha256(b).hexdigest(),
                    )
                )
            print(seed, s, flush=True)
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
                    [v[h] for h in ["extra", "energy", "force", "drift", "atoms_s"]]
                    for v in rows
                    if v["mode"] == m
                ],
                0,
            )
            .round(8)
            .tolist(),
            max(v["drift"] for v in rows if v["mode"] == m),
        )


if __name__ == "__main__":
    run(sys.argv[1])
