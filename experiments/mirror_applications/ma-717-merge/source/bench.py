import torch, time, statistics, json, sys, csv, hashlib, numpy as np
from pathlib import Path

torch.set_num_threads(1)
rand = torch.randn


def pack(*p):
    return json.dumps([list(u.shape) for u in p]).encode().ljust(128) + b"".join(
        u.numpy().tobytes() for u in p
    )


def load(raw):
    s = json.loads(raw[:128])
    z = torch.tensor(np.frombuffer(raw, "f", offset=128))
    return [v.reshape(t) for t, v in zip(s, z.split([int(np.prod(t)) for t in s]))]


def timed(fn):
    result = fn()
    ts = []
    for _ in range(7):
        start = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - start)
    return result, statistics.median(ts)


def coeff(t, s, m):
    if m == "nearest":
        return torch.nn.functional.one_hot(
            (t[:, None] - s).abs().argmin(1), len(s)
        ).float()
    if m == "affine":
        return 1 / len(s) + t[:, None] * s / s.square().sum()
    mask = torch.eye(len(s), dtype=torch.bool)
    den = (s[:, None] - s).masked_fill(mask, 1)
    return ((t[:, None, None] - s).masked_fill(mask, 1) / den).prod(-1)


def decode(p, m):
    if len(p) == 1:
        return p[0]
    w, t = p
    return coeff(t, torch.linspace(-1, 1, len(w)), m) @ w


def run(seed, kind):
    torch.manual_seed(seed)
    b = rand(5, 512)

    def teacher(t):
        return (
            torch.stack(
                [t**0, t, t**2, t**3, torch.sin(5 * t) if kind == "stress" else t * 0],
                1,
            )
            @ b
        )

    r = torch.linspace(1.05, 1.5, 8)
    t = torch.cat([torch.linspace(-0.94, 0.94, 16), r, -r])
    x = rand(32, 128, 32)
    y = x @ teacher(t).view(32, 32, 16)
    for m in ["full", "mirror", "two", "three", "nearest", "affine"]:
        n = dict(two=2, three=3).get(m, 4)
        raw = (
            pack(teacher(t))
            if m == "full"
            else pack(teacher(torch.linspace(-1, 1, n)), t)
        )
        p = load(raw)
        out, e = timed(lambda: x @ decode(p, m).view(32, 32, 16))
        err = (out - y).norm(dim=(1, 2)) / y.norm(dim=(1, 2))
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(err[:16].mean()),
            extra=float(err[16:].mean()),
            model=len(raw),
            mac=0 if m == "full" else n * 512,
            sha=hashlib.sha256(raw).hexdigest(),
            eval_s=e,
        )


if __name__ == "__main__":
    stage = sys.argv[1]
    p = json.loads(Path("PROTOCOL.json").read_text())
    rows = [
        r
        for seed in p[stage]["worlds_or_seeds"]
        for k in ("aligned", "stress")
        for r in run(seed, k)
    ]
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    for r in rows:
        if r["mode"] == "mirror":
            print(r)
