import torch as t, numpy as np, json, csv, time, sys, hashlib
from pathlib import Path

P = json.load(open("PROTOCOL.json"))
prompt = P["title"] == "Prompt"


def turn(a):
    x, y = a[..., ::2], a[..., 1::2]
    return t.stack([-y, x], -1).flatten(-2)


def views(m, p):
    a = p[0]
    if m == "bank":
        return a
    if m == "tie":
        return a.expand(8, -1, -1)
    if m == "hyper":
        return a + (p[1] @ p[2]).reshape(8, -1, 16)
    if m == "lora":
        return a + p[1] @ p[2]
    if m == "gate":
        return a * p[1]
    c = p[1]
    if m == "free":
        return a * c[:, :, :1] + turn(a) * c[:, :, 1:]
    return a * c.cos() + turn(a) * c.sin()


def attend(z, w, x):
    q, k, v = x
    a, b = (z @ w if prompt else z.transpose(1, 2)).chunk(2, -1)
    if not prompt:
        a, b = a.transpose(1, 2), b.transpose(1, 2)
    k = t.cat([a, k], 1)
    v = t.cat([b, v], 1)
    return ((q @ k.transpose(1, 2)) / 4).softmax(-1) @ v


def init(m, a):
    if m == "bank":
        return [a.repeat(8, 1, 1)]
    p = [a.clone()]
    if m == "lora":
        p.extend([t.randn(8, a.size(1), 2) * 0.05, t.zeros(8, 2, 16)])
    if m == "hyper":
        p.extend([t.randn(8, 1, 2) * 0.05, t.zeros(2, 16 * a.size(1))])
    if m == "gate":
        p.append(t.ones(8, 1, 16))
    if m == "mirror":
        p.append(t.zeros(8, 1, 1))
    if m == "free":
        p.append(t.tensor([1.0, 0.0]).repeat(8, 1, 1))
    return p


def pack(m, p):
    return json.dumps([m, prompt, [list(a.shape) for a in p]]).encode().ljust(
        128
    ) + b"".join(a.detach().numpy().astype("<f4").tobytes() for a in p)


def unpack(blob):
    m, pr, sh = json.loads(blob[:128])
    assert pr == prompt
    i = 128
    p = []
    for d in sh:
        a = np.frombuffer(blob, "<f4", int(np.prod(d)), i).reshape(d)
        p.append(t.tensor(a))
        i += a.nbytes
    assert i == len(blob)
    return m, p


def world(seed, kind):
    t.manual_seed(seed)
    n = 4 if prompt else 8
    w = t.randn(16, 32) / 4 if prompt else t.empty(0)
    z = (
        views("mirror", [t.randn(1, n, 16), t.rand(8, 1, 1) * 4 - 2])
        if kind == "aligned"
        else t.randn(8, n, 16)
    )

    def sample(count):
        x = t.randn(8, count, 16), t.randn(8, 4, 16), t.randn(8, 4, 16)
        return x, attend(z, w, x)

    x, y = sample(128)
    y += 0.01 * t.randn_like(y)
    test, target = sample(512)
    a = t.randn(1, n, 16) * 0.3
    for m in ["bank", "tie", "gate", "lora", "hyper", "free", "mirror"]:
        t.manual_seed(seed + 1)
        p = [v.requires_grad_() for v in init(m, a)]
        opt = t.optim.Adam(p, lr=0.025)
        start = time.perf_counter()
        for _ in range(400):
            opt.zero_grad()
            loss = (attend(views(m, p), w, x) - y).square().mean()
            loss.backward()
            opt.step()
        train = time.perf_counter() - start
        with t.no_grad():
            blob = pack(m, [w, *p])
            mode, (weights, *args) = unpack(blob)
            assert t.equal(
                attend(views(mode, args), weights, test), attend(views(m, p), w, test)
            )
            start = time.perf_counter()
            for _ in range(20):
                out = attend(views(mode, args), weights, test)
            wall = (time.perf_counter() - start) / 20
            err = (out - target).square().mean((1, 2))
            yield dict(
                seed=seed,
                kind=kind,
                mode=m,
                mse=err.mean().item(),
                worst=err.max().item(),
                bytes=len(blob),
                adapter=len(blob) - 4 * w.numel(),
                macs_per_query=256,
                steps=400,
                train_s=train,
                eval_s=wall,
                sha=hashlib.sha256(blob).hexdigest(),
            )


if __name__ == "__main__":
    stage = sys.argv[1]
    rows = []
    for seed in P[stage]["worlds_or_seeds"]:
        for k in ["aligned", "private"]:
            for r in world(seed, k):
                rows.append(r)
                print(k, r["mode"], r["mse"], flush=True)
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
