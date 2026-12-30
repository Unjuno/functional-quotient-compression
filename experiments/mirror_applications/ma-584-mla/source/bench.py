import torch, time, statistics, json, sys, csv, hashlib, numpy as np
from pathlib import Path

torch.set_num_threads(1)
rand = torch.randn


def attention(kv, q, w):
    k, v = [x.reshape(-1, 16, 2, 8).transpose(1, 2) for x in kv.chunk(2, -1)]
    a = (k * q.reshape(-1, 2, 1, 8)).sum(-1) / 8**0.5
    return (v * a.softmax(-1)[..., None]).sum(2).reshape(-1, 16) @ w


def mask(x, m):
    score = x.square().sum(2)
    if m == "random":
        score = torch.rand_like(score)
    return torch.zeros_like(score, dtype=torch.bool).scatter_(
        1, score.topk(8).indices, True
    )


def encode(x, p, s):
    a, b, *g = p
    if s is None:
        return x @ a
    return torch.cat(
        [(x @ a[:, :4]).flatten(1), (x[s] @ a[:, 4:]).reshape(len(x), 64)], 1
    )


def decode(z, p, s):
    a, b, *g = p
    if s is None:
        return z if b.numel() == 0 else z @ b
    t = z[:, :64].reshape(-1, 16, 4)
    u = z[:, 64:].reshape(-1, 8)
    if g:
        t = t * g[0][s.long()]
        u = u * g[1]
    y = t @ b[:4]
    y[s] = y[s] + u @ b[4:]
    return y


def cache(z, s):
    data = z.detach().half().numpy().reshape(len(z), -1)
    bits = (
        np.packbits(s.numpy(), axis=1)
        if s is not None
        else np.zeros((len(z), 2), dtype="u1")
    )
    head = np.tile(
        np.array([1, 16, data.shape[1] // 16, int(s is not None), 0, 0], dtype="u1"),
        (len(z), 1),
    )
    return np.hstack([head, bits, data.view("u1")]).tobytes()


def restore(raw):
    n = 8 + 32 * raw[2]
    a = np.frombuffer(raw, "u1").reshape(-1, n)
    z = torch.tensor(a[:, 8:].copy().view("f2")).float()
    if raw[3]:
        return z, torch.tensor(np.unpackbits(a[:, 6:8], axis=1)).bool()
    return z.reshape(len(z), 16, -1), None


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


def run(seed, kind):
    torch.manual_seed(seed)
    d, w = rand(16, 32) / 4, rand(16, 32) / 2
    x, q = rand(768, 16, 16), rand(768, 16)
    if kind == "aligned":
        x *= torch.where(mask(rand(768, 16, 16), "random"), 1.0, 0.15)[:, :, None]
    t = attention(x @ d, q, w).softmax(-1)
    for m in ["fixed", "adaptive", "mirror", "random", "high", "full"]:
        torch.manual_seed(seed + 20)
        s = mask(x, m) if m in ["adaptive", "mirror", "random"] else None
        torch.manual_seed(seed + 30)
        k = 8 if m == "fixed" else 12
        p = [rand(16, k) / 4, rand(k, 32) / k**0.5]
        if m == "mirror":
            p.extend([torch.ones(2, 4), torch.ones(8)])
        if m == "full":
            p = [d, torch.empty(0)]
        else:
            opt = torch.optim.Adam([v.requires_grad_() for v in p], lr=0.02)
            for _ in range(300):
                ix = torch.randint(512, (64,))
                b = None if s is None else s[ix]
                z = encode(x[ix], p, b)
                pred = attention(decode(z, p, b), q[ix], w)
                opt.zero_grad()
                loss = -(pred.log_softmax(-1) * t[ix]).sum(-1).mean()
                loss.backward()
                opt.step()
        raw = pack(p, w)
        bank, out = load(raw)
        b = None if s is None else s[512:]
        payload = cache(encode(x[512:], bank, b), b)
        z, b = restore(payload)

        def predict():
            return attention(decode(z, bank, b), q[512:], out)

        logits = predict()
        ts = []
        for _ in range(7):
            start = time.perf_counter()
            predict()
            ts.append(time.perf_counter() - start)
        nll = -(logits.log_softmax(-1) * t[512:]).sum(-1).mean()
        ent = -(t[512:].log() * t[512:]).sum(-1).mean()
        rank = z.numel() // 4096
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(nll - ent),
            nll=float(nll),
            model=len(raw),
            cache=len(payload) // 256,
            rank=rank,
            sha=hashlib.sha256(raw + payload).hexdigest(),
            eval_s=statistics.median(ts),
            prefill_mac=16 * 16 * rank,
            decode_mac=1024 + (0 if m == "full" else 16 * rank * 32),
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
