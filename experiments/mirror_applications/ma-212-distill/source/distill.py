import torch as t, json, sys, time, csv, hashlib, numpy as np
from pathlib import Path

t.set_num_threads(1)


def rotate(x, a):
    u, v = x[..., ::2], x[..., 1::2]
    c, s = a.cos(), a.sin()
    return t.stack([u * c - v * s, u * s + v * c], -1).flatten(-2)


def init(m, seed):
    g = t.Generator().manual_seed(seed)

    def weight(n, d, h):
        return t.randn(n, d, h, generator=g) / d**0.5

    a = [
        weight(4 if m == "full" else 1, 16, 16),
        weight(4 if m in ("full", "heads") else 1, 16, 8),
    ]
    if m == "rank":
        a.extend([weight(4, 16, 1), t.zeros(4, 1, 8)])
    if m in ("mirror", "gain", "temp"):
        a.append(0.1 * t.randn(4, 1, 1 if m == "temp" else 4, generator=g))
    return a


def forward(m, a, x):
    h = t.relu(x @ a[0])
    z = h @ a[1]
    if m == "mirror":
        return rotate(z, a[2])
    if m == "gain":
        return z * (1 + a[2].repeat_interleave(2, -1))
    if m == "temp":
        return z * a[2].exp()
    if m == "rank":
        return z + (h @ a[2]) @ a[3]
    return z


def export(m, a):
    h = json.dumps([m, [list(v.shape) for v in a]]).encode()
    assert len(h) <= 128
    return h.ljust(128) + b"".join(v.detach().numpy().tobytes() for v in a)


def load(b):
    m, s = json.loads(b[:128])
    z = t.from_numpy(np.frombuffer(b, "<f4", offset=128).copy())
    return m, [v.view(sh) for v, sh in zip(z.split([int(np.prod(k)) for k in s]), s)]


def kl(p, q):
    return float(
        (p * (p.clamp_min(1e-30).log() - q.clamp_min(1e-30).log())).sum(-1).mean()
    )


def metrics(y, p):
    a, b = y.mean(0), p.mean(0)
    conf, idx = b.max(1)
    diff = conf - a.gather(1, idx[:, None]).flatten()
    bins = (conf * 10).long().clamp_max(9)
    return dict(
        member=kl(y, p),
        ensemble=kl(a, b),
        js=kl(p, b),
        agreement=float((idx == a.argmax(1)).float().mean()),
        ece=float(t.zeros(10).scatter_add_(0, bins, diff).abs().sum() / len(b)),
    )


def jsloss(lp):
    p = lp.exp()
    return (p * (lp - p.mean(0).clamp_min(1e-30).log())).sum(-1).mean()


def run(seed, kind, goal):
    t.manual_seed(seed)
    x = t.randn(14848, 16)
    n = 4 if goal != "one" and kind == "stress" else 1
    h = 128 if goal == "one" and kind == "stress" else 32
    z = 2 * (t.relu(x @ (t.randn(n, 16, h) / 4)) @ (t.randn(n, h, 8) / h**0.5))
    if goal != "one" and kind == "aligned":
        z = rotate(z, t.rand(4, 1, 4) * 2 - 1)
    y = z.softmax(-1).expand(4, -1, -1)
    for label in [
        "single",
        "full",
        "heads",
        "rank",
        "gain",
        "temp",
        "mirror",
        "mirror_snapshot",
        "mirror_agree",
        "mirror_disagree",
        "mirror_match",
        "single_snapshot",
        "heads_" + goal,
    ]:
        m, _, reg = label.partition("_")
        a = init(m, seed + 1000000)
        opt = t.optim.Adam([v.requires_grad_() for v in a], lr=0.02)
        target = y.mean(0, keepdim=True) if m == "single" else y
        start = time.perf_counter()
        for i in range(200):
            sl = slice(64 * i, 64 * i + 64)
            opt.zero_grad()
            if i == 100 and reg == "snapshot":
                frozen = [v.detach().clone() for v in a]
            truth = target[:, sl]
            if reg == "snapshot" and i >= 100:
                truth = (
                    truth + forward(m, frozen, x[sl]).softmax(-1).mean(0, keepdim=True)
                ) * 0.5
            lp = forward(m, a, x[sl]).log_softmax(-1)
            loss = -(truth * lp).sum(-1).mean()
            if reg in ("agree", "disagree"):
                loss = loss + (0.5 if reg == "agree" else -0.5) * jsloss(lp)
            if reg == "match":
                loss = (
                    loss + 2 * (jsloss(lp) - jsloss(truth.clamp_min(1e-30).log())) ** 2
                )
            loss.backward()
            opt.step()
        train = time.perf_counter() - start
        buf = export(m, a)
        with t.no_grad():
            args = load(buf)
            test = x[-2048:]
            out = forward(*args, test)
            t.testing.assert_close(out, forward(m, a, test), atol=0, rtol=0)
            p = out.softmax(-1)
            start = time.perf_counter()
            for _ in range(50):
                forward(*args, test).softmax(-1).mean(0)
            wall = (time.perf_counter() - start) / 50
            mac = sum(v.numel() for v in (a if m == "rank" else a[:2]))
            yield dict(
                seed=seed,
                kind=kind,
                mode=label,
                snapshot_bytes=len(buf) if reg == "snapshot" else 0,
                **metrics(y[:, -2048:], p),
                model=len(buf),
                train_s=train,
                eval_s=wall,
                train_forward_macs=(19200 if reg == "snapshot" else 12800) * mac,
                eval_macs=2048 * mac,
                updates=200,
                sha=hashlib.sha256(buf).hexdigest(),
            )


if __name__ == "__main__":
    stage = sys.argv[1]
    p = json.loads(Path("PROTOCOL.json").read_text())
    rows = [
        r
        for s in p[stage]["worlds_or_seeds"]
        for k in ["aligned", "stress"]
        for r in run(s, k, p["title"])
    ]
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    for r in rows:
        if r["kind"] == "aligned":
            print(r["mode"], r[p["metric"]], r["model"])
