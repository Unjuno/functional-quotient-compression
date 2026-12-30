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


def policy(x, z, b, m):
    if m == "frozen":
        return x
    if m == "diag":
        return x + x * z
    if b.numel():
        return x + torch.einsum("bi,kij,bk->bj", x, b, z)
    return x + (x[:, None] @ z).squeeze(1)


def rollout(x, w, b, z, m):
    z = z.clone()
    losses = []
    for u in x[:-1]:
        err = policy(u, z, b, m) + (u[:, None] @ w).squeeze(1) - u
        losses.append(err.square().mean())
        if m in ("mirror", "random"):
            f = torch.einsum("bi,kij->bkj", u, b)
            z -= (
                0.8
                * (f @ err[..., None]).squeeze(-1)
                / (0.01 + f.square().sum((1, 2))[:, None])
            )
        if m == "full":
            z -= (
                0.8
                * u[:, :, None]
                * err[:, None]
                / (0.01 + u.square().sum(1)[:, None, None])
            )
        if m == "diag":
            z -= 0.8 * u * err / (0.01 + u.square())
    return torch.stack(losses), z


def run(seed, kind):
    torch.manual_seed(seed)
    b = rand(4, 16, 16) / 4
    r = rand(4, 16, 16) / 4
    w = (
        (rand(64, 4) @ b.flatten(1) / 2).view(64, 16, 16)
        if kind == "aligned"
        else rand(64, 16, 16) / 4
    )
    x = rand(33, 64, 16)
    for m in ["full", "mirror", "random", "frozen", "diag", "oracle"]:
        frame = pack(b if m == "mirror" else r if m == "random" else torch.empty(0))
        (a,) = load(frame)
        z = (
            -w
            if m == "oracle"
            else torch.zeros(64, 4)
            if a.numel()
            else torch.zeros(64, 16)
            if m == "diag"
            else torch.empty(0)
            if m == "frozen"
            else torch.zeros_like(w)
        )
        (loss, last), e = timed(lambda: rollout(x, w, a, z, m))
        raw = pack(last)
        (state,) = load(raw)

        def clean(s):
            return float((policy(x[-1], s, a, m) - x[-1]).square().mean())

        steps = torch.where(loss <= 0.1 * loss[0], torch.arange(1, 33), 33)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(loss.sum()),
            online_return=-float(loss.sum()),
            steps=int(steps.min()),
            retained=clean(state),
            reset=clean(state.zero_()),
            model=len(frame) + len(raw),
            mutable=len(raw),
            mac=dict(full=256, mirror=1088, random=1088, frozen=0, diag=16, oracle=256)[
                m
            ],
            sha=hashlib.sha256(frame + raw).hexdigest(),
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
