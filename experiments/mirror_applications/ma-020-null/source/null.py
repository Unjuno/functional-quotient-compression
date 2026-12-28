from roles import Net, t, rot
import io, json, csv, sys, hashlib, time
from pathlib import Path


def fit(m, x, y, v, w):
    if m in ["full", "tie"]:
        return ()
    p = t.atan2(
        (x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]).view(9, -1).sum(1),
        (x[:, :2] * y[:, :2]).view(9, -1).sum(1) + (0.1 if m == "ridge" else 0),
    )
    d = rot(v, p.repeat_interleave(16)) - v
    if m == "blend":
        return p, (
            ((w - v) * d).view(9, -1).sum(1)
            / d.square().view(9, -1).sum(1).clamp_min(1e-12)
        ).clamp(0, 1)
    if m == "null":
        p = p * (
            (w - v - d).square().view(9, -1).sum(1)
            <= (w - v).square().view(9, -1).sum(1)
        )
    return (p,)


def predict(x, c):
    if not c:
        return x
    n = len(x) // 9
    z = rot(x, c[0].repeat_interleave(n))
    if len(c) == 1:
        return z
    return x + (z - x) * c[1].repeat_interleave(n)[:, None]


@t.no_grad()
def world(seed, kind):
    base = Net("tie", seed)
    teacher = Net("full", seed + 1)
    angles = t.tensor(
        [0.0] * 6 + [-0.5, 0.3, 0.7] if kind == "mixed" else [-0.5, 0.3, 0.7] * 3
    )
    for i, p in enumerate(angles):
        teacher.a[i * 4 : i * 4 + 4] = base.a
        teacher.b[i * 4 : i * 4 + 4] = rot(t.eye(16), p.expand(16)).T @ base.b

    def sample(n, noise):
        j = t.arange(9).repeat_interleave(n)
        args = t.randn(9 * n, 16), t.randn(9 * n, 4), j // 3, j % 3
        return args, teacher(*args) + noise * t.randn(9 * n, 16)

    a, y = sample(16, 0.15)
    b, w = sample(16, 0.15)
    test, target = sample(1024, 0)
    for m in ["tie", "angle", "ridge", "blend", "null", "full"]:
        model = teacher if m == "full" else base
        start = time.perf_counter()
        c = fit(m, base(*a), y, base(*b), w)
        fit_s = time.perf_counter() - start
        buf = io.BytesIO()
        t.save((m, model.state_dict(), c), buf)
        mode, state, code = t.load(io.BytesIO(buf.getvalue()), weights_only=True)
        q = Net("full" if mode == "full" else "tie", 0)
        q.load_state_dict(state)
        start = time.perf_counter()
        out = predict(q(*test), code)
        wall = time.perf_counter() - start
        assert t.equal(out, predict(model(*test), c))
        err = (out - target).square().view(9, -1).mean(1)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            mse=float(err.mean()),
            first6=float(err[:6].mean()),
            last3=float(err[6:].mean()),
            bytes=buf.tell(),
            macs=1040,
            fit_s=fit_s,
            eval_s=wall,
            updates=0,
            sha=hashlib.sha256(buf.getvalue()).hexdigest(),
        )


if __name__ == "__main__":
    stage = sys.argv[1]
    rows = []
    for seed in [20000] if stage == "development" else [20011, 20012, 20013]:
        for kind in ["mixed", "all"]:
            for r in world(seed, kind):
                rows.append(r)
                print(kind, r["mode"], r["mse"], flush=True)
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
