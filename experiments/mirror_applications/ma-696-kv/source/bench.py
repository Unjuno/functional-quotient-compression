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


def route(k, r):
    return (r @ k.T).topk(32).indices


def read(p, r, q, m):
    k, v = p[:2]
    if m == "full":
        j = route(p[2], r)
        i = torch.arange(8)[:, None, None]
        a, b = k[i, j], v[i, j]
    else:
        j = route(k, r[:1])
        a, b = k[j], v[j]
        if m == "fold":
            q = q * p[2][:, None]
        if m in ("mirror", "key"):
            a = a * p[2][:, None, None]
        if m in ("mirror", "value"):
            b = b * p[-1][:, None, None]
    att = ((q[:, :, None, :] @ a.mT) / 32**0.5).softmax(-1)
    y = (att @ b).squeeze(2)
    return (y * p[3][:, None] if m == "fold" else y), j


def run(seed, kind):
    torch.manual_seed(seed)
    k, v = rand(512, 32), rand(512, 32)
    g = 1 + 0.7 * rand(8, 32)
    h = rand(8, 32)
    q = rand(8, 64, 32)
    r = rand(8, 64, 32)
    if kind == "aligned":
        r = r[:1].expand_as(r)
    for m in ["full", "shared", "mirror", "fold", "value", "key"]:
        p = (
            [k * g[:, None], v * h[:, None], k]
            if m == "full"
            else [k, v]
            + dict(shared=[], mirror=[g, h], fold=[g, h], key=[g], value=[h])[m]
        )
        raw = pack(*p)
        p = load(raw)
        (out, j), e = timed(lambda: read(p, r, q, m))
        if m == "full":
            target = out.softmax(-1)
        nll = -(target * out.log_softmax(-1)).sum(-1).mean()
        index = j[:, 0].numpy().tobytes()
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(nll),
            model=len(raw) + len(index),
            cache=len(raw),
            index=len(index),
            mac=512 * 32 * j.size(0),
            read_mac=8 * 32 * 32 * 2,
            sha=hashlib.sha256(raw + index).hexdigest(),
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
