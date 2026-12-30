import torch, time, statistics, json, sys, csv, hashlib, numpy as np
from pathlib import Path

torch.set_num_threads(1)
rand = torch.randn


def attention(kv, q, w):
    k, v = [x.reshape(-1, 16, 2, 8).transpose(1, 2) for x in kv.chunk(2, -1)]
    a = (k * q.reshape(-1, 2, 1, 8)).sum(-1) / 8**0.5
    return (v * a.softmax(-1)[..., None]).sum(2).reshape(-1, 16) @ w


def pack(p, w):
    return json.dumps([2, 8, 16, [list(v.shape) for v in [*p, w]]]).encode().ljust(
        128
    ) + b"".join(v.detach().numpy().tobytes() for v in [*p, w])


def load(raw):
    shapes = json.loads(raw[:128])[-1]
    z = torch.tensor(np.frombuffer(raw, "f", offset=128))
    *p, w = [
        u.reshape(t) for u, t in zip(z.split([int(np.prod(t)) for t in shapes]), shapes)
    ]
    return p, w


def cache(z):
    n, t, l, k = z.shape
    head = np.tile(np.array([1, t, l, k, 0, 0, 0, 0], dtype="u1"), (n, 1))
    return np.hstack(
        [head, z.detach().half().numpy().reshape(n, -1).view("u1")]
    ).tobytes()


def restore(raw):
    t, l, k = raw[1:4]
    a = np.frombuffer(raw, "u1").reshape(-1, 8 + 2 * t * l * k)
    return torch.tensor(a[:, 8:].copy().view("f2")).float().reshape(-1, t, l, k)


def init(k):
    return (
        [rand(16, 8) / 4, rand(8, k) / 8**0.5, rand(k, 32) / k**0.5]
        if k
        else [rand(16, 8) / 4, rand(8, 32) / 8**0.5]
    )


def decode(z, p):
    return z @ p[1] if len(p) == 2 else (z @ p[1]).relu() @ p[2]


def prune(p, i):
    return [p[0].clone(), p[1][:, i].contiguous(), p[2][i].contiguous()]


def run(seed, kind):
    torch.manual_seed(seed)
    teacher = init(12 if kind == "aligned" else 0)
    w = rand(16, 32) / 2
    x, q = rand(896, 16, 16), rand(896, 16)
    t = attention(decode(x @ teacher[0], teacher), q, w).softmax(-1)
    batches = torch.randint(512, (400, 32))

    def loss(p, ix):
        return (
            -(attention(decode(x[ix] @ p[0], p), q[ix], w).log_softmax(-1) * t[ix])
            .sum(-1)
            .mean()
        )

    def fit(p, indices):
        opt = torch.optim.Adam([u.requires_grad_() for u in p], lr=0.02)
        for ix in indices:
            opt.zero_grad()
            loss(p, ix).backward()
            opt.step()
        return [u.detach() for u in p]

    big = fit(init(24), batches[:250])
    ids = torch.arange(24)
    val = slice(512, 640)
    scores = torch.stack([loss(prune(big, ids[ids != j]), val) for j in ids])
    mag = big[1].norm(dim=0) * big[2].norm(dim=1)
    for m, i in [
        ("all", ids),
        ("mirror", scores.topk(8).indices),
        ("magnitude", mag.topk(8).indices),
        ("random", torch.randperm(24)[:8]),
        ("small", None),
        ("linear", None),
    ]:
        p = (
            prune(big, i)
            if i is not None
            else fit(init(8 if m == "small" else 0), batches[:250])
        )
        before = float(loss(p, val))
        p = fit(p, batches[250:])
        raw = pack(p, w)
        bank, out = load(raw)
        payload = cache((x[640:] @ bank[0])[:, None])
        z = restore(payload)[:, 0]

        def predict():
            return attention(decode(z, bank), q[640:], out)

        y = predict()
        torch.testing.assert_close(
            y, attention(decode((x[640:] @ p[0]).half().float(), p), q[640:], w)
        )
        times = []
        for _ in range(7):
            start = time.perf_counter()
            predict()
            times.append(time.perf_counter() - start)
        nll = -(y.log_softmax(-1) * t[640:]).sum(-1).mean()
        ent = -(t[640:].log() * t[640:]).sum(-1).mean()
        k = 0 if len(p) == 2 else p[1].shape[1]
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(nll - ent),
            nll=float(nll),
            val_before=before,
            val_after=float(loss(p, val)),
            model=len(raw),
            cache=len(payload) // 256,
            sha=hashlib.sha256(raw + payload).hexdigest(),
            eval_s=statistics.median(times),
            prefill_mac=2048,
            decode_mac=1024 + 16 * (40 * k if k else 256),
            kept=i.tolist() if i is not None else [],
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
