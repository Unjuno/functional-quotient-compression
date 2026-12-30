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


def encode(t, m):
    u = t[:18].mean(0)
    if m == "full":
        return [t]
    if m == "shared":
        return [u]
    if m == "gate":
        return [u, (t * u).sum(-1, True) / u.square().sum(-1, True)]
    d = (t - u).flatten(1)
    b = torch.linalg.svd(d[:18], full_matrices=False).Vh[: 2 if m == "half" else 4]
    z = d @ b.T
    return [u, b, z.roll(1, 0) if m == "wrong" else z]


def decode(p):
    if len(p) == 1:
        return p[0].expand(24, 16, 32)
    if len(p) == 2:
        return p[0] * p[1]
    return p[0] + (p[2] @ p[1]).view(24, 16, 32)


def stream(t):
    w = torch.zeros_like(t)
    scores = []
    for i in range(32):
        j = i % 16
        prob = (t[:, j] + w[:, j]).softmax(-1)
        scores.append((j, w[:, j].clone(), prob))
        y = torch.multinomial(prob, 1)
        w[:, j] = 0.8 * w[:, j] + 0.2 * torch.zeros_like(prob).scatter_(1, y, 1.0)
    return w, scores


def run(seed, kind):
    torch.manual_seed(seed)
    t = (
        rand(16, 32) + (rand(24, 4) @ rand(4, 512) / 2).view(24, 16, 32)
        if kind == "aligned"
        else rand(16, 32) + rand(24, 16, 32)
    )
    w, scores = stream(t)
    for m in ["full", "shared", "mirror", "half", "gate", "wrong"]:
        start = time.perf_counter()
        raw = pack(*encode(t, m))
        fit = time.perf_counter() - start
        p = load(raw)

        def evaluate():
            a = decode(p)
            return torch.stack(
                [
                    -(prob * (a[:, j] + v).log_softmax(-1)).sum(-1)
                    for j, v, prob in scores
                ]
            ).mean(0)

        e = evaluate()
        ts = []
        for _ in range(7):
            start = time.perf_counter()
            evaluate()
            ts.append(time.perf_counter() - start)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(e[18:].mean()),
            seen=float(e[:18].mean()),
            model=len(raw),
            state=len(pack(w)),
            sha=hashlib.sha256(raw).hexdigest(),
            fit_s=fit,
            eval_s=statistics.median(ts),
            decode_mac=24 * 512 * p[1].size(0) if len(p) == 3 else 0,
            gate_mul=t.numel() if m == "gate" else 0,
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
