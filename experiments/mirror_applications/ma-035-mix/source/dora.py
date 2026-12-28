import torch as t, numpy as np, json, time, sys, hashlib, csv
from pathlib import Path

P = json.load(open("PROTOCOL.json"))
direction = P["title"].endswith("direction")


def apply(w, d):
    if direction:
        return t.nn.functional.normalize(w + d, dim=-1) * w.norm(dim=-1, keepdim=True)
    return w * d.exp()


def init(m):
    n = 8 if m in ["independent", "bank"] else 2 if m == "hyper" else 1
    if m == "scalar":
        return [t.zeros(8, 1, 1)]
    p = (
        [t.randn(n, 32, 2) * 0.1, t.zeros(n, 2, 32)]
        if direction or m == "bank"
        else [t.zeros(n, 32, 1)]
    )
    if m in ["mirror", "hyper"]:
        p.append(t.randn(8, n) * 0.1)
    return p


def weight(m, w, p):
    if m == "scalar":
        return w * p[0].exp()
    if m == "bank":
        return w + p[0] @ p[1]
    d = p[0] @ p[1] if direction else p[0]
    if m in ["mirror", "hyper"]:
        d = (p[-1] @ d.flatten(1)).view(8, 32, -1)
    return apply(w, d)


def world(seed, kind):
    t.manual_seed(seed)
    w = t.randn(32, 32) * 0.15
    n = 1 if kind == "aligned" else 8
    d = (
        t.randn(n, 32, 2) @ t.randn(n, 2, 32) * 0.04
        if direction
        else t.randn(n, 32, 1) * 0.3
    )
    teacher = apply(w, d * (t.rand(8, 1, 1) * 2 - 1))
    x = t.randn(8, 96, 32)
    y = x @ teacher.mT + 0.03 * t.randn_like(x)
    z = t.randn(8, 512, 32)
    target = z @ teacher.mT
    for m in ["bank", "tie", "scalar", "independent", "hyper", "mirror"]:
        t.manual_seed(seed + 1)
        p = [a.requires_grad_() for a in init(m)]
        opt = t.optim.Adam(p, lr=0.01)
        start = time.perf_counter()
        for _ in range(300):
            opt.zero_grad()
            loss = (x @ weight(m, w, p).mT - y).square().mean()
            loss.backward()
            opt.step()
        train = time.perf_counter() - start
        with t.no_grad():
            blob = pack(m, [w, *p])
            mode, (base, *params) = unpack(blob)
            assert t.equal(weight(mode, base, params), weight(m, w, p))
            start = time.perf_counter()
            for _ in range(20):
                out = z @ weight(mode, base, params).mT
            wall = (time.perf_counter() - start) / 20
            err = (out - target).square().mean((1, 2))
            yield dict(
                seed=seed,
                kind=kind,
                mode=m,
                mse=err.mean().item(),
                worst=err.max().item(),
                bytes=len(blob),
                adapter=len(blob) - 4096,
                macs=1024,
                steps=300,
                train_s=train,
                eval_s=wall,
                sha=hashlib.sha256(blob).hexdigest(),
            )


def pack(m, p):
    return json.dumps([m, direction, [list(a.shape) for a in p]]).encode().ljust(
        128
    ) + b"".join(a.detach().numpy().astype("<f4").tobytes() for a in p)


def unpack(blob):
    m, pr, sh = json.loads(blob[:128])
    assert pr == direction
    i = 128
    p = []
    for d in sh:
        a = np.frombuffer(blob, "<f4", int(np.prod(d)), i).reshape(d)
        p.append(t.tensor(a))
        i += a.nbytes
    assert i == len(blob)
    return m, p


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
