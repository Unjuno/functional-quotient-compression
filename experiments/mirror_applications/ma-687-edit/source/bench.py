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


unit = lambda x: torch.nn.functional.normalize(x, dim=1)


def read(p, q, m):
    if m == "linear":
        return q @ p[0] @ p[1]
    k, v = p[:2]
    if m == "oracle":
        return torch.cat([v @ p[2], torch.zeros(len(q) - len(k), 128)])
    score = q @ k.T
    peak, j = score.max(1)
    z = (
        v[j]
        if m in ("hard", "full")
        else ((8 if m == "warm" else 32) * score).softmax(1) @ v
    )
    return (z if m == "full" else z @ p[2]) * (peak >= 0.7)[:, None]


def run(seed, kind):
    torch.manual_seed(seed)
    k = unit(rand(256, 32))
    if kind == "stress":
        k[32:] = unit(k[:32].repeat(7, 1) + 0.02 * rand(224, 32))
    q = unit(k + 0.06 * rand(256, 32))
    neg = unit(rand(256, 32))
    d = torch.linalg.qr(rand(128, 8)).Q.T
    z = rand(256, 8)
    t = z @ d
    for m in ["full", "mirror", "hard", "warm", "linear", "oracle"]:
        history = []
        h = torch.zeros(32, 8)
        for n in range(32, 257, 32):
            if m == "linear":
                h += k[n - 32 : n].T @ z[n - 32 : n]
                raw = pack(h, d)
            elif m == "full":
                raw = pack(k[:n], t[:n])
            else:
                raw = pack(k[:n], z[:n], d)
            p = load(raw)
            queries = torch.cat([q[:n], neg])
            out, e = timed(lambda: read(p, queries, m))
            err = (out[:n] - t[:n]).norm(dim=1) / t[:n].norm(dim=1)
            recall = float((err <= 0.05).float().mean())
            old = float((err[:32] <= 0.05).float().mean())
            false = float((out[n:].norm(dim=1) > 0).float().mean())
            history.append([n, old, recall, false, len(raw), e])
        mac = dict(linear=1280, oracle=1024, full=8192, hard=9216).get(m, 11264)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(err.mean()),
            recall=recall,
            old=old,
            false=false,
            history=history,
            model=len(raw),
            mac=mac,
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
