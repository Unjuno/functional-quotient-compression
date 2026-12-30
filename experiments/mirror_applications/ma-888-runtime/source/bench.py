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


def trunk(x, w):
    for t in w:
        x = (x @ t).tanh()
    return x


def read(q, y):
    a, b = y.chunk(2, 1)
    return (q @ a.T / 4).softmax(-1) @ b


def play(m, x, q, s, w, d, r, files):
    bank = {}
    if m not in ("native", "resident"):
        z = trunk(x, w)
    out = []
    for i, h in enumerate(q.chunk(s)):
        k = i % 4
        if m == "native":
            y = trunk(x, w + d[k]) @ r[k]
        elif m == "resident":
            if k not in bank:
                bank[k] = trunk(x, w + d[k]) @ r[k]
            y = bank[k]
        else:
            y = z @ (r[k] if m == "warm" else load(files[k])[0])
        out.append(read(h, y))
    return torch.cat(out)


def run(seed, kind):
    torch.manual_seed(seed)
    w = rand(4, 32, 32) / 5
    d = rand(4, 4, 32, 32) * 0.08
    if kind == "aligned":
        d.zero_()
    r = torch.linalg.qr(rand(4, 32, 32)).Q
    u = rand(1024, 32)
    z = trunk(u, w)
    a = rand(32, 16)
    q = rand(16, 16)
    x = rand(512, 32)
    for m in ["mirror", "native", "resident", "warm", "ridge", "weighted"]:
        files = []
        for k in range(4):
            b = r[k]
            if m in ("ridge", "weighted"):
                t = trunk(u, w + d[k]) @ b
                p = (
                    (a @ t[:, :16].T / 4).softmax(1).mean(0)[:, None] * 1024
                    if m == "weighted"
                    else torch.ones(1024, 1)
                )
                b = torch.linalg.solve(
                    z.T @ (z * p) + 0.001 * torch.eye(32), z.T @ (t * p)
                )
            files.append(pack(b))
        raw = pack(w, d) + b"".join(pack(b) for b in r)
        if m in ("ridge", "weighted"):
            raw += b"".join(files)
        grid = {}
        for n in (64, 512):
            for s in (1, 4, 16):
                ref = (
                    play("native", x[:n], q, s, w, d, r, files).double().log_softmax(1)
                )
                fn = lambda: play(m, x[:n], q, s, w, d, r, files)
                y = fn().double().log_softmax(1)
                ts = []
                for _ in range(31):
                    start = time.perf_counter()
                    fn()
                    ts.append(time.perf_counter() - start)
                count = s if m == "native" else min(s, 4) if m == "resident" else 1
                maps = count if m in ("native", "resident") else s
                grid[f"n{n}s{s}"] = float(np.percentile(ts, 95))
                grid[f"kl{n}s{s}"] = float((ref.exp() * (ref - y)).sum(1).mean())
        _, delay = timed(lambda: load(files[0]))
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=grid["kl512s16"],
            model=len(raw),
            cache=512 * 128 * (4 if m == "resident" else 1 if m == "native" else 2),
            mac=512 * (4096 * count + 1024 * maps + 16 * 32),
            eval_s=grid["n512s16"],
            load_s=delay,
            sha=hashlib.sha256(raw).hexdigest(),
            **grid,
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
