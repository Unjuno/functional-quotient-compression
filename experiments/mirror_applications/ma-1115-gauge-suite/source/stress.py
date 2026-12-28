"""Post-hoc precision diagnostics. Replay the frozen random streams."""

from gauges import *


def diagnose(seed):
    rng = np.random.default_rng(seed)

    def rand(*s):
        return rng.standard_normal(s)

    l = rand(8, 32, 4)
    l[:, :, :2] = rand(32, 2) + 0.05 * l[:, :, :2]
    l[:, :, 2:] *= 0.15
    r = rand(8, 4, 32)
    mask = np.arange(4) < np.array(ranks)[:, None]
    l *= mask[:, None]
    r *= mask[:, :, None]
    probes = rand(32, 64)
    rows = []
    for cond in [0, 1, 100, 10000, 1000000, 100000000]:
        for trial in range(3 if cond else 1):
            if cond:
                a, b = np.linalg.qr(rand(2, 8, 4, 4))[0]
                g = (a * np.geomspace(1, cond, 4)) @ b
                left, right = l @ g, np.linalg.solve(g, r)
            else:
                left, right = l, r
            x, y = left.astype("f"), right.astype("f")
            for mode, d in [
                ("single", x @ y),
                ("promoted", x.astype(float) @ y.astype(float)),
                ("double", left @ right),
            ]:
                s = np.linalg.svd(d, compute_uv=False)
                for tol in (1e-8, 32 * np.finfo("f").eps):
                    rows.append(
                        dict(
                            seed=seed,
                            condition=cond,
                            trial=trial,
                            mode=mode,
                            tol=float(tol),
                            wrong=int(((s > tol * s.max()).sum(1) != ranks).sum()),
                            output=float(abs((d - l @ r) @ probes).max()),
                        )
                    )
    return rows


if __name__ == "__main__":
    a = [r for seed in [111501, 111502, 111503] for r in diagnose(seed)]
    with open("runs/stress.csv", "w") as f:
        w = csv.DictWriter(f, a[0], lineterminator="\n")
        w.writeheader()
        w.writerows(a)
    for c in [0, 1, 100, 10000, 1000000, 100000000]:
        for mode in ["single", "promoted"]:
            b = [r for r in a if r["condition"] == c and r["mode"] == mode]
            print(
                c,
                mode,
                sum(r["wrong"] for r in b[::2]),
                sum(r["wrong"] for r in b[1::2]),
                max(r["output"] for r in b),
            )
