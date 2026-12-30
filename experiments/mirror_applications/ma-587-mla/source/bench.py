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


def init(m):
    p = [
        rand(4 if m == "independent" else 1, 16, 8) / 4,
        rand(4 if m in ("independent", "decoder") else 1, 8, 32) / 8**0.5,
    ]
    if m == "mirror":
        p.append(torch.ones(4, 8))
    if m == "output":
        p.append(torch.ones(4, 32))
    if m == "adapter":
        p.extend([rand(4, 8, 1) * 0.2, torch.zeros(4, 1, 32)])
    return p


def encode(x, p):
    return x[:, None] @ p[0]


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


def predict(z, p, q, w):
    d = p[1]
    if len(p) == 4:
        d = d + p[2] @ p[3]
    if len(p) == 3 and p[2].shape[-1] == 8:
        z = z * p[2][:, None]
    kv = z @ d
    if len(p) == 3 and p[2].shape[-1] == 32:
        kv = kv * p[2][:, None]
    return attention(kv.expand(-1, 4, -1, -1), q.repeat_interleave(4, 0), w).reshape(
        -1, 4, 32
    )


def run(seed, kind):
    torch.manual_seed(seed)
    teacher = init("mirror" if kind == "aligned" else "independent")
    if kind == "aligned":
        teacher[2].uniform_(0.2, 1.8)
    w = rand(16, 32) / 2
    x, q = rand(768, 16, 16), rand(768, 16)
    t = predict(encode(x, teacher), teacher, q, w).softmax(-1)
    for m in ["shared", "mirror", "output", "adapter", "decoder", "independent"]:
        torch.manual_seed(seed + 10)
        p = init(m)
        torch.manual_seed(seed + 20)
        opt = torch.optim.Adam([v.requires_grad_() for v in p], lr=0.02)
        for _ in range(350):
            ix = torch.randint(512, (32,))
            opt.zero_grad()
            loss = (
                -(predict(encode(x[ix], p), p, q[ix], w).log_softmax(-1) * t[ix])
                .sum(-1)
                .mean()
            )
            loss.backward()
            opt.step()
        raw = pack(p, w)
        bank, out = load(raw)
        payload = cache(encode(x[512:], bank))
        z = restore(payload)
        y = predict(z, bank, q[512:], out)
        torch.testing.assert_close(
            y, predict(encode(x[512:], p).half().float(), p, q[512:], w)
        )
        times = []
        for _ in range(7):
            start = time.perf_counter()
            predict(z, bank, q[512:], out)
            times.append(time.perf_counter() - start)
        nll = -(y.log_softmax(-1) * t[512:]).sum(-1).mean()
        ent = -(t[512:].log() * t[512:]).sum(-1).mean()
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(nll - ent),
            nll=float(nll),
            model=len(raw),
            cache=len(payload) // 256,
            sha=hashlib.sha256(raw + payload).hexdigest(),
            eval_s=statistics.median(times),
            prefill_mac=2048 * z.shape[1],
            decode_mac=4096
            + 4096 * (1 if m in ("shared", "output") else 4)
            + 4 * (m == "adapter"),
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
