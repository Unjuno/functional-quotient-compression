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


def predict(x, p):
    w = p[0]
    y = x @ w
    if len(p) > 1:
        k, v = p[1:3]

        dist, j = torch.cdist(x, k, compute_mode="donot_use_mm_for_euclid_dist").min(1)
        u = v[j]
        if len(p) >= 4:
            u = u @ p[3] + (x @ p[4] if len(p) == 5 else y)
        y = torch.where((dist == 0)[:, None], u, y)
    return y


def ridge(g, h):
    return torch.linalg.solve(g + 0.001 * torch.eye(16), h)


def run(seed, kind):
    torch.manual_seed(seed)
    x = rand(256, 16)
    base = rand(16, 24) / 4
    d = torch.linalg.qr(rand(24, 6)).Q.T
    f = rand(16, 6) / 4
    c = x @ f if kind == "aligned" else rand(256, 6)
    y = x @ base + c @ d
    for m in ["explicit", "keep", "mirror", "direct", "latest", "erase"]:
        g = torch.zeros(16, 16)
        h = torch.zeros(16, 24 if m == "direct" else 6)
        slow = base
        for n in [32, 64, 96, 128]:
            ix = slice(n - 32, n)
            k = x[ix]

            def episode(s):
                return (
                    [slow, x[s], y[s]]
                    if m in ("explicit", "direct")
                    else [slow, x[s], c[s], d]
                )

            # Temporary values are residuals relative to the original base.
            def live(s):
                if m in ("explicit", "direct"):
                    return episode(s)
                return (
                    [slow, x[s], c[s], d]
                    if slow is base
                    else [slow, x[s], c[s], d, base]
                )

            s = slice(0, n) if m in ("keep", "explicit") else ix
            before = pack(*live(s))
            fast = predict(k, load(before))
            torch.testing.assert_close(fast, y[ix])
            start = time.perf_counter()
            if m in ("mirror", "direct", "latest"):
                if m == "latest":
                    g.zero_()
                    h.zero_()
                g += k.T @ k
                h += k.T @ (y[ix] if m == "direct" else c[ix])
                slow = ridge(g, h)
                if m != "direct":
                    slow = base + slow @ d
            elapsed = time.perf_counter() - start
            raw = before if m in ("keep", "explicit") else pack(slow)
            state = load(raw)
            if m not in ("keep", "explicit"):
                assert len(state) == 1
            resume = (
                pack(g, h, base, d)
                if m == "mirror"
                else pack(g, h)
                if m == "direct"
                else pack(base, d)
                if m in ("latest", "erase")
                else raw
            )
            out = predict(x[:n], state)
            err = (out - y[:n]).square().sum(1)
            scale = (y[:n] - x[:n] @ base).square().sum(1)
            ts = []
            for _ in range(7):
                start = time.perf_counter()
                predict(x[:n], state)
                ts.append(time.perf_counter() - start)
            yield dict(
                seed=seed,
                kind=kind,
                mode=m,
                snapshot=n,
                error=float(err.sum() / scale.sum()),
                old=float(err[:32].sum() / scale[:32].sum()),
                recall=float((err <= 0.05**2 * scale).float().mean()),
                unseen=float(
                    (predict(x[128:], state) - y[128:]).square().mean()
                    / (y[128:] - x[128:] @ base).square().mean()
                ),
                model=len(raw),
                before=len(before),
                resume=len(resume),
                sha=hashlib.sha256(raw).hexdigest(),
                eval_s=statistics.median(ts),
                update_s=elapsed,
                mac=384 + (144 if m == "keep" else 0),
                distance_dims=16 * n if m in ("keep", "explicit") else 0,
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
