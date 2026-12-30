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
        return sum([encode(a, "mirror") for a in t.chunk(2, 1)], [])
    u = t.mean(0, True)
    if m == "shared":
        return [u]
    b = torch.linalg.svd(t - u, full_matrices=False).Vh[: 2 if m == "half" else 4]
    return [u, (t - u) @ b.T, b]


def decode(p):
    if len(p) == 6:
        return torch.cat([decode(p[:3]), decode(p[3:])], 1)
    return p[0].expand(16, -1) if len(p) == 1 else p[0] + p[1] @ p[2]


def read(p, x, v, q, m):
    a, b = p[0]
    c, d = decode(p[1:]).view(16, 2, 32, 32).unbind(1)
    t = q @ (x @ a).mT / 32**0.5
    u = q @ (v @ c).mT / 32**0.5
    if m == "joint":
        t, u = torch.cat([t, u], -1).softmax(-1).split([12, 8], -1)
    else:
        t, u = t.softmax(-1), u.softmax(-1)
    return t @ (x @ b), u @ (v @ d)


def run(seed, kind):
    torch.manual_seed(seed)
    x = rand(16, 12, 32)
    v = rand(16, 8, 32)
    q = rand(16, 64, 32)
    a = rand(2, 32, 32) / 32**0.5
    t = (
        rand(1, 2048)
        + 0.6
        * (rand(16, 4) @ rand(4, 2048) / 2 if kind == "aligned" else rand(16, 2048))
    ) / 32**0.5
    for m in ["full", "mirror", "half", "shared", "separate", "joint"]:
        raw = pack(a, *encode(t, m))
        p = load(raw)
        (txt, img), e = timed(lambda: read(p, x, v, q, m))
        if m == "full":
            ref = img
            orig = txt
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float((img - ref).norm() / ref.norm()),
            cos=float(torch.nn.functional.cosine_similarity(img, ref, dim=-1).mean()),
            drift=float((txt - orig).norm() / orig.norm()),
            model=len(raw),
            sha=hashlib.sha256(raw).hexdigest(),
            mac=16 * 2 * 20 * 32 * (32 + 64),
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
