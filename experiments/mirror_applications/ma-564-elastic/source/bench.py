import torch, time, statistics, json, sys, csv, hashlib, numpy as np, itertools
from pathlib import Path

torch.set_num_threads(1)
widths = list(range(4, 33, 4))
even = [4, 12, 24, 32]


def forward(x, p, w):
    a, b, g = p
    h = (x @ a[:, :w]).relu()
    return (h * g[w] if g else h) @ b[:w]


def choose(pool, loss):
    return [min((w for w in pool if w <= limit), key=loss.get) for limit in widths]


def prune(loss):
    return min(
        ([4, a, b, 32] for a, b in itertools.combinations(widths[1:-1], 2)),
        key=lambda pool: sum(loss[w] for w in choose(pool, loss)),
    )


def pack(p, pool, s):
    a, b, g = p
    return (
        json.dumps([12, 32, len(pool), bool(g)]).encode().ljust(128)
        + bytes(pool + s)
        + b"".join(
            z.detach().numpy().tobytes()
            for z in [a, b, *([g[w] for w in pool] if g else [])]
        )
    )


def load(raw):
    d, n, k, g = json.loads(raw[:128])
    pool = list(raw[128 : 128 + k])
    s = list(raw[128 + k : 136 + k])
    a, b, *v = torch.tensor(np.frombuffer(raw, "f", offset=136 + k)).split(
        [d * n, d * n] + (pool if g else [])
    )
    return (a.reshape(d, n), b.reshape(n, d), dict(zip(pool, v))), s


def run(seed, kind):
    torch.manual_seed(seed)
    rand = torch.randn
    teacher = [rand(12, 32) / 12**0.5, rand(32, 12) / 32**0.5, {}]
    x, v, q = rand(512, 12), rand(256, 12), rand(1024, 12) + (kind == "stress")
    y, t, target = [forward(z, teacher, 32) for z in [x, v, q]]
    random = [4, *sorted((torch.randperm(6)[:2] * 4 + 8).tolist()), 32]
    for mode, pool in [("all", widths), ("direct", even), ("nested", widths)]:
        torch.manual_seed(seed + 9)
        a, b = rand(12, 32) / 12**0.5, rand(32, 12) / 32**0.5
        g = {} if mode == "nested" else {w: torch.ones(w) for w in pool}
        p = a, b, g
        opt = torch.optim.Adam(
            [u.requires_grad_() for u in [a, b, *g.values()]], lr=0.025
        )
        for _ in range(400):
            opt.zero_grad()
            loss = sum((forward(x, p, w) - y).square().mean() for w in pool) / len(pool)
            loss.backward()
            opt.step()
        val = {w: float((forward(v, p, w) - t).square().mean().detach()) for w in pool}
        for m, keep in (
            [("all", pool), ("mirror", prune(val)), ("even", even), ("random", random)]
            if mode == "all"
            else [(mode, pool)]
        ):
            raw = pack(p, keep, choose(keep, val))
            bank, s = load(raw)
            errors = []
            times = []
            for w in s:
                pred = forward(q, bank, w)
                assert torch.equal(pred, forward(q, p, w))
                errors.append(
                    float((pred - target).square().mean() / target.square().mean())
                )
                ts = []
                for _ in range(7):
                    start = time.perf_counter()
                    forward(q, bank, w)
                    ts.append(time.perf_counter() - start)
                times.append(statistics.median(ts))
            if m == "all":
                ref = errors
            yield dict(
                seed=seed,
                kind=kind,
                mode=m,
                error=statistics.mean(errors),
                coverage=sum(e <= r + 0.02 for e, r in zip(errors, ref)) / 8,
                model=len(raw),
                sha=hashlib.sha256(raw).hexdigest(),
                eval_s=statistics.mean(times),
                mac=24 * statistics.mean(s),
                pool=keep,
                selected=s,
                curve=errors,
                seconds=times,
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
