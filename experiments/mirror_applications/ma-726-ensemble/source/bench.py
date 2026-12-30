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


def encode(t, m):
    if m == "full":
        return [t]
    if m == "separate":
        return sum([encode(a, "mirror") for a in t.split([1536, 384], 1)], [])
    u = t.mean(0, True)
    if m == "shared":
        return [u]
    if m == "gate":
        return [u, (t @ u.T) / u.square().sum()]
    b = torch.linalg.svd((t - u).double(), full_matrices=False).Vh.float()[
        : 1 if m == "half" else 3
    ]
    return [u, (t - u) @ b.T, b]


def decode(p):
    if len(p) == 6:
        return torch.cat([decode(p[:3]), decode(p[3:])], 1)
    if len(p) == 1:
        return p[0].expand(12, -1)
    if len(p) == 2:
        return p[0] * p[1]
    return p[0] + p[1] @ p[2]


def predict(p, x):
    a, b = decode(p[1:]).split([1536, 384], 1)
    z = torch.tanh(x @ a.reshape(12, 64, 24))
    return (torch.tanh(z @ p[0]) @ b.reshape(12, 24, 16)).softmax(-1)


def js(p):
    i, j = torch.triu_indices(len(p), len(p), 1)
    a, b = p[i], p[j]

    def entropy(z):
        return -torch.special.xlogy(z, z).sum(-1)

    return float((entropy((a + b) / 2) - (entropy(a) + entropy(b)) / 2).mean())


def run(seed, kind):
    torch.manual_seed(seed)
    trunk = rand(12, 24, 24) / 24**0.5
    x = rand(512, 64)
    t = rand(1, 1920) + 0.7 * (
        rand(12, 3) @ rand(3, 1920) / 3**0.5 if kind == "aligned" else rand(12, 1920)
    )
    t[:, :1536] /= 8
    t[:, 1536:] /= 3
    for m in ["full", "mirror", "separate", "shared", "half", "gate"]:
        raw = pack(trunk, *encode(t, m))
        p = load(raw)
        pred, e = timed(lambda: predict(p, x))
        if m == "full":
            target = pred.mean(0)
        nll = -(target * pred.mean(0).log()).sum(1).mean()
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(nll),
            js=js(pred),
            model=len(raw),
            boundary=len(raw) - trunk.numel() * 4,
            mac=12 * (1920 + 576),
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
