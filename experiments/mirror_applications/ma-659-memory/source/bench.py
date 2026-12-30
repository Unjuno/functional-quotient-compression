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


def read(p):
    ids, v, *b = p
    y = torch.zeros(128, 128)
    y[ids.long()] = v @ b[0] if b else v
    return y


def process(events, d, m):
    b = d[:4] if m == "half" else d
    compressed = m in ("half", "mirror", "always")
    state = {}
    writes = 0
    losses = []
    for j, u in events:
        y = state.get(j)
        if y is None:
            y = torch.zeros_like(u)
        elif compressed:
            y = y @ b
        loss = float((u - y).square().mean())
        losses.append(loss)
        if m != "zero" and (m in ("always", "dense") or loss > 0.04):
            state[j] = u @ b.T if compressed else u
            writes += 1
    ids = torch.tensor(list(state), dtype=torch.float)
    v = torch.stack(list(state.values())) if state else torch.empty(0, 128)
    return (
        pack(ids, v, b) if compressed else pack(ids, v),
        writes,
        statistics.mean(losses),
    )


def run(seed, kind):
    torch.manual_seed(seed)
    d = torch.linalg.qr(rand(128, 8)).Q.T
    a = rand(40, 8) @ d * 4 if kind == "aligned" else rand(40, 128)
    t = torch.zeros(128, 128)
    t[:32] = a[:32]
    events = []
    for i in range(8):
        if i == 4:
            t[:8] = a[32:]
        events.extend(
            (j, t[j] + 0.05 * rand(128)) for j in torch.randperm(128).tolist()
        )
    for m in ["full", "mirror", "always", "zero", "half", "dense"]:
        start = time.perf_counter()
        raw, n, l = process(events, d, m)
        fit = time.perf_counter() - start
        p = load(raw)
        e = (read(p) - t).square().mean(1)
        ts = []
        for _ in range(7):
            start = time.perf_counter()
            read(p)
            ts.append(time.perf_counter() - start)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(e.mean()),
            stable=float(e[8:32].mean()),
            changed=float(e[:8].mean()),
            online=l,
            writes=n,
            slots=len(p[0]),
            model=len(raw),
            decode_mac=len(p[0]) * p[2].numel() if len(p) == 3 else 0,
            sha=hashlib.sha256(raw).hexdigest(),
            fit_s=fit,
            eval_s=statistics.median(ts),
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
