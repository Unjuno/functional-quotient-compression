import torch as t, json, sys, time, csv, hashlib, numpy as np
from pathlib import Path

t.set_num_threads(1)


def rotate(x, a):
    u, v = x[..., ::2], x[..., 1::2]
    c, s = a.cos(), a.sin()
    return t.stack([u * c - v * s, u * s + v * c], -1).flatten(-2)


def mask(x):
    keep = 1 - t.eye(4).repeat_interleave(4, dim=1)
    return x * keep[:, None, :]


def signals(p):
    h = -(p.mean(0) * p.mean(0).clamp_min(1e-30).log()).sum(-1)
    return h + (p * p.clamp_min(1e-30).log()).sum(-1).mean(0), h


def ood(x, z, p, q):
    bad = t.arange(2 * len(x)) >= len(x)
    js, h = signals(t.cat([p, q], 1))
    norm = t.cat([x, z]).view(-1, 4, 4).square().sum(-1).max(1).values
    return dict(ood=auc(js, bad), ood_entropy=auc(h, bad), ood_norm=auc(norm, bad))


def init(m, seed):
    m = m.removeprefix("masked")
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
    if m.startswith("masked"):
        x = mask(x)
        m = m.removeprefix("masked")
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


def auc(score, bad):
    from scipy.stats import rankdata

    r = rankdata(score.numpy())
    n = int(bad.sum())
    assert 0 < n < len(r)
    return float((r[bad.numpy()].sum() - n * (n + 1) / 2) / (n * (len(r) - n)))


def uncertainty(y, p):
    avg = p.mean(0)
    bad = avg.argmax(1) != y.mean(0).argmax(1)
    ent = -(avg * avg.clamp_min(1e-30).log()).sum(1)
    js = ent + (p * p.clamp_min(1e-30).log()).sum(-1).mean(0)
    return dict(auc=auc(js, bad), entropy_auc=auc(ent, bad))


def adaptive(a, x, policy):
    def predict(z, sl):
        keep = (1 - t.eye(4).repeat_interleave(4, dim=1))[sl, None, :]
        return rotate(t.relu((z * keep) @ a[0]) @ a[1], a[2][sl]).softmax(-1)

    p = predict(x, slice(0, 2))
    out = p.mean(0)
    if policy == "two":
        return out[None], 0
    if policy == "agree":
        idx = (p[0].argmax(1) != p[1].argmax(1)).nonzero().flatten()
    elif policy == "threshold":
        idx = (out.max(1).values < 0.8).nonzero().flatten()
    else:
        scores = signals(p)[0] if policy == "js" else -out.max(1).values
        idx = scores.topk(len(x) // 2).indices
    out[idx] = (out[idx] + predict(x[idx], slice(2, 4)).mean(0)) / 2
    return out[None], len(idx)


def run(seed, kind, goal):
    t.manual_seed(seed)
    n = 512 if kind == "aligned" else 128
    x = t.randn(n + 2048, 16)
    logits = 2 * (t.relu(x @ (t.randn(16, 32) / 4)) @ (t.randn(32, 8) / 32**0.5))
    y = logits.softmax(-1)[None]
    labels = t.multinomial(y[0, :n], 1).squeeze(1)
    pools = t.randint(n, (4, n))
    draws = t.randint(n, (200, 4, 64))
    boot = pools[None].expand(200, -1, -1).gather(2, draws)
    z = x[-2048:] + 2 * t.randn(2048, 16) * t.eye(4)[
        t.randint(4, (2048,))
    ].repeat_interleave(4, dim=1)
    for label in [
        "single",
        "pooled",
        "full",
        "heads",
        "rank",
        "gain",
        "temp",
        "mirror",
        "masked",
        "maskedgain",
        "maskedmirror",
    ]:
        m = "single" if label == "pooled" else label
        a = init(m, seed + 1000000)
        opt = t.optim.Adam([v.requires_grad_() for v in a], lr=0.02)
        ids = (
            draws.reshape(200, 1, 256)
            if label == "pooled"
            else draws[:, :1]
            if label == "single"
            else boot
        )
        start = time.perf_counter()
        for ix in ids:
            opt.zero_grad()
            loss = t.nn.functional.cross_entropy(
                forward(m, a, x[ix]).reshape(-1, 8), labels[ix].flatten()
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
            for policy in (
                ["all", "two", "js", "confidence", "agree", "threshold"]
                if m == "maskedmirror"
                else ["all"]
            ):
                tag = m + "|" + policy
                payload = export(tag, a)
                decoded, weights = load(payload)
                name, rule = decoded.split("|")

                def score():
                    if rule == "all":
                        return forward(name, weights, test).softmax(-1), len(test)
                    return adaptive(weights, test, rule)

                pred, count = score()
                if rule != "all":
                    t.testing.assert_close(
                        pred, adaptive(a, test, policy)[0], atol=0, rtol=0
                    )
                start = time.perf_counter()
                for _ in range(50):
                    probs, _ = score()
                    if rule == "all":
                        probs.mean(0)
                wall = (time.perf_counter() - start) / 50
                mac = sum(v.numel() for v in (a if m == "rank" else a[:2]))
                yield dict(
                    seed=seed,
                    kind=kind,
                    mode=label if rule == "all" else rule,
                    **metrics(y[:, -2048:], pred),
                    model=len(payload),
                    train_s=train,
                    eval_s=wall,
                    train_forward_macs=ids.numel() * (384 + 24 * (m == "rank")),
                    eval_macs=(4096 + 2 * count) * 384
                    if m.startswith("masked")
                    else 2048 * mac,
                    updates=200,
                    sha=hashlib.sha256(payload).hexdigest(),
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
