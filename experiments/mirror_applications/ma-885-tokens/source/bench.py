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


def provenance(x):
    return x.numpy().tobytes() + bytes(range(0, 97, 2)) + bytes(range(0, 97, 3))


def parse(raw):
    a = torch.tensor(np.frombuffer(raw, "uint8"))
    return a[:-82].view(-1, 96), a[-82:-33].float(), a[-33:].float()


def overlap(s, t):
    return (
        torch.minimum(t[1:, None], s[1:]) - torch.maximum(t[:-1, None], s[:-1])
    ).clamp_min(0) / 3


def prefill(x, n, w):
    return w[x.long() - 65].view(len(x), -1, n, 16).mean(2)


def play(m, p, x, q, j):
    meta = provenance(x)
    u, s, t = parse(meta)
    if m in ("native", "raw"):
        y = prefill(u, 3, p[0])
        payload = meta + (y.numpy().tobytes() if m == "native" else b"")
    else:
        v = prefill(u, 2, p[0])
        payload = meta + v.numpy().tobytes()
        v = torch.tensor(np.frombuffer(payload, "f", offset=len(meta))).view(-1, 48, 16)
        if m == "index":
            z = v[:, :32]
        elif m == "nearest":
            z = v[:, overlap(s, t).argmax(1)]
        else:
            z = overlap(s, t) @ v
        y = z if m == "nomap" else z @ p[1]
    k, h = y.chunk(2, -1)
    scores = (q[:, None] * k).sum(-1) / 8**0.5
    scores[torch.arange(len(x)), j] += 8
    return ((scores.softmax(-1)[:, :, None] * h).sum(1) @ p[-1]).double().log_softmax(
        -1
    ), payload


def run(seed, kind):
    torch.manual_seed(seed)
    s = rand(16, 16)
    r = torch.linalg.qr(rand(16, 16)).Q
    o = rand(8, 16) / 2
    a = torch.randint(65, 81, (256, 16)).repeat_interleave(6, 1)
    b = torch.randint(65, 81, (256, 96))
    x = (a if kind == "aligned" else b).byte()
    q = rand(256, 8)
    j = torch.randint(32, (256,))
    ref, _ = play("native", [s @ r, o], x, q, j)
    for m in ["mirror", "native", "index", "nearest", "raw", "nomap"]:
        raw = pack(
            *(
                [s @ r, o]
                if m in ("native", "raw")
                else [s, o]
                if m == "nomap"
                else [s, r, o]
            )
        )
        p = load(raw)
        (y, payload), e = timed(lambda: play(m, p, x, q, j))
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=(ref.exp() * (ref - y)).sum(-1).mean().item(),
            nll=-(ref.exp() * y).sum(-1).mean().item(),
            model=len(raw),
            wire=len(payload) / len(x),
            meta=len(provenance(x)) / len(x),
            mac=640 + 8192 * (len(p) == 3) + 24576 * (m in ("mirror", "nomap")),
            eval_s=e,
            sha=hashlib.sha256(raw + payload).hexdigest(),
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
