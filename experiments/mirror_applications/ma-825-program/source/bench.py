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


def execute(p, m, c, x):
    if m == "static":
        return x @ p[0]
    if m == "fast":
        return torch.bmm(x[:, None], (c @ p[0].flatten(1)).view(-1, 16, 16)).squeeze(1)
    k = c.argmax(1)
    if m == "gain":
        return (x @ p[0]) * p[1][k, None]
    if m == "full":
        return torch.bmm(x[:, None], p[0][k]).squeeze(1)
    a, b = p[-1][k].long().T
    y = torch.bmm(torch.bmm(x[:, None], p[0][a]), p[0][b]).squeeze(1)
    return y * p[1][k, None] if m == "mirror" else y


def run(seed, kind):
    torch.manual_seed(seed)
    w = rand(8, 16, 16) / 4
    edges = torch.randint(8, (16, 2), dtype=torch.uint8)
    a, b = edges.long().T
    g = torch.sign(rand(16))
    u = w[a] @ w[b]
    f = u * g[:, None, None]
    key = torch.randint(16, (128,)).repeat_interleave(8)
    c = torch.eye(16)[key] + (0.2 if kind == "aligned" else 0.6) * rand(1024, 16)
    x = rand(1024, 16)
    ref = execute([f], "full", torch.eye(16)[key], x)
    k = c.argmax(1)
    churn = (k[1:] != k[:-1]).float().mean().item()
    flip = (k != (c + 0.05 * rand(*c.shape)).argmax(1)).float().mean().item()
    for m, v in dict(
        full=[f],
        mirror=[w, g],
        route=[w],
        gain=[u.mean(0), g],
        static=[f.mean(0)],
        fast=[f],
    ).items():
        graph = m in ("mirror", "route")
        raw = pack(*v) + (edges.numpy().tobytes() if graph else b"")
        p = (
            load(raw[:-32])
            + [torch.tensor(list(raw[-32:]), dtype=torch.uint8).view(16, 2)]
            if graph
            else load(raw)
        )
        y, e = timed(lambda: execute(p, m, c, x))
        hard = m not in ("static", "fast")
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=((y - ref).norm() / ref.norm()).item(),
            model=len(raw),
            mac=256 * (2 if graph else 1) + (4096 if m == "fast" else 0),
            eval_s=e,
            churn=churn if hard else -1,
            flip=flip if hard else -1,
            sha=hashlib.sha256(raw).hexdigest(),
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
