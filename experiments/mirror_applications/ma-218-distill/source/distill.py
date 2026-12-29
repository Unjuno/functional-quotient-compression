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


def calibrate(z, params):
    if len(params) == 2:
        z = rotate(z, params[1])
    if params:
        z = z * params[0].exp()
    return z.softmax(-1)


def run(seed, kind, goal):
    t.manual_seed(seed)
    n = 512 if kind == "aligned" else 128
    x = t.randn(n + 2560, 16)
    logits = 2 * (t.relu(x @ (t.randn(16, 32) / 4)) @ (t.randn(32, 8) / 32**0.5))
    y = logits.softmax(-1)[None]
    labels = t.multinomial(y[0, : n + 512], 1).squeeze(1)
    pools = t.randint(n, (4, n))
    draws = t.randint(n, (200, 4, 64))
    boot = pools[None].expand(200, -1, -1).gather(2, draws)
    for label in [
        "single",
        "pooled",
        "full",
        "heads",
        "rank",
        "gain",
        "temp",
        "mirror",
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
        with t.no_grad():
            raw = forward(m, a, x[n : n + 512])
        mac = sum(v.numel() for v in (a if m == "rank" else a[:2]))
        for method in ["none", "scalar", "scales"] + (
            ["rotation"] if label == "single" else []
        ):
            params = []
            start = time.perf_counter()
            if method != "none":
                params = [
                    t.zeros(4 if method == "scales" else 1, 1, 1, requires_grad=True)
                ]
                if method == "rotation":
                    params.append((0.1 * t.randn(4, 1, 4)).requires_grad_())
                fit = t.optim.Adam(params, lr=0.05)
                for _ in range(100):
                    fit.zero_grad()
                    pred = calibrate(raw, params).mean(0)
                    loss = t.nn.functional.nll_loss(
                        pred.clamp_min(1e-30).log(), labels[n : n + 512]
                    )
                    loss.backward()
                    fit.step()
            caltime = time.perf_counter() - start
            buf = export(m + "|" + str(len(a)), a + params)
            with t.no_grad():
                tag, v = load(buf)
                name, count = tag.split("|")

                def infer(x):
                    return calibrate(forward(name, v[: int(count)], x), v[int(count) :])

                test = x[-2048:]
                p = infer(test)
                t.testing.assert_close(
                    p, calibrate(forward(m, a, test), params), rtol=0, atol=0
                )
                start = time.perf_counter()
                for _ in range(50):
                    infer(test).mean(0)
                wall = (time.perf_counter() - start) / 50
                yield dict(
                    seed=seed,
                    kind=kind,
                    mode=label + "_" + method,
                    **metrics(y[:, -2048:], p),
                    model=len(buf),
                    train_s=train,
                    calibrate_s=caltime,
                    eval_s=wall,
                    train_forward_macs=ids.numel() * (384 + 24 * (m == "rank")),
                    eval_macs=2048 * mac,
                    calibration_macs=512 * mac if params else 0,
                    updates=200,
                    calibration_steps=100 if params else 0,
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
