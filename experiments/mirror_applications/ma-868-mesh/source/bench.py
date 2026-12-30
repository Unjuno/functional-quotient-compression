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


def plan(m, p, c):
    if m in ("mirror", "one"):
        return p[0][c].topk(1 if m == "one" else 4).indices
    if m == "lookup":
        return p[0][c].long()
    if m == "fixed":
        return p[1].long().expand(len(c), -1)
    return torch.arange(16).expand(len(c), -1)


def play(m, p, c, v):
    a = plan(m, p, c)
    req = torch.stack([a, c[:, None].expand_as(a)], 2).byte()
    wire = req.numpy().tobytes()
    j = torch.tensor(np.frombuffer(wire, "uint8")).reshape(req.shape)[:, :, 0].long()
    obs = v[torch.arange(len(c))[:, None], j]
    header = torch.stack([j, torch.ones_like(j)], 2).byte()
    resp = torch.cat([header, obs.view(torch.uint8)], 2).numpy().tobytes()
    msg = torch.tensor(np.frombuffer(resp, "uint8")).reshape(len(c), -1, 34)
    z = msg[:, :, 2:].contiguous().view(torch.float32)
    if m in ("mirror", "one", "lookup", "mean"):
        y = z.mean(1)
    else:
        w = p[0][c].gather(1, msg[:, :, 0].long())
        y = (z * w[:, :, None]).sum(1) / w.sum(1, True)
    return y, (len(wire) + len(resp)) / len(c), a.size(1)


def run(seed, kind):
    torch.manual_seed(seed)
    a = rand(32, 16).topk(4).indices
    w = torch.ones(32, 16).scatter_(1, a, 100.0)
    sets = torch.combinations(torch.arange(16), 4)
    best = sets[w[:, sets].sum(-1).reciprocal().mean(0).argmin()]
    c = torch.randint(32, (4096,))
    x = rand(4096, 8)
    v = (
        x[:, None]
        + rand(4096, 16, 8) / w[(c + int(kind == "stress")) % 32].sqrt()[:, :, None]
    )
    for m, q in dict(
        mirror=[w],
        all=[w],
        fixed=[w, best.float()],
        lookup=[a.float()],
        one=[w],
        mean=[torch.empty(0)],
    ).items():
        raw = pack(*q)
        p = load(raw)
        (y, wire, k), e = timed(lambda: play(m, p, c, v))
        _, s = timed(lambda: plan(m, p, c))
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=(y - x).square().mean().item(),
            model=len(raw),
            agents=k,
            wire=wire,
            program=k,
            mul=8 * k if m in ("fixed", "all") else 0,
            select_s=s,
            eval_s=e,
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
