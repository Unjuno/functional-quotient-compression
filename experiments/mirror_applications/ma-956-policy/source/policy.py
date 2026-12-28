import numpy as np, torch as t, time, json, sys, csv, hashlib
from pathlib import Path

t.set_num_threads(1)
modes = ["native", "half", "byte", "four", "two", "shared", "oracle", "mirror"]


def axis(a):
    return t.stack([a.cos(), a.sin()], 1)


def predict(x, a, w):
    u = axis(a)
    return (x @ (u * (u @ w)[:, None]).unsqueeze(-1)).squeeze(-1)


def pack(m, a, w):
    h = m.encode().ljust(32) + w.numpy().tobytes()
    if m in ("native", "oracle"):
        return h + a.numpy().tobytes()
    if m == "four":
        j = ((a / t.pi + 0.5) * 16).floor().long() % 16
        return h + (j[::2] + 16 * j[1::2]).byte().numpy().tobytes()
    if m == "half":
        return h + a.half().numpy().tobytes()
    if m == "shared":
        return h + a.mean().numpy().tobytes()
    if m == "mirror":
        c = a.sort().values[8::16]
        for _ in range(20):
            j = (a[:, None] - c).abs().argmin(1)
            c = t.stack(
                [a[j == i].mean() if (j == i).any() else c[i] for i in range(4)]
            )
        h += c.numpy().tobytes()
        j = (a[:, None] - c).abs().argmin(1)
    else:
        n = 256 if m == "byte" else 4
        j = ((a / t.pi + 0.5) * n).floor().long() % n
        if n == 256:
            return h + j.byte().numpy().tobytes()
    return h + (j.view(-1, 4) @ t.tensor([1, 4, 16, 64])).byte().numpy().tobytes()


def decode(b):
    m = b[:32].decode().strip()
    w = t.frombuffer(bytearray(b[32:40]), dtype=t.float32)
    p = bytearray(b[40:])
    if m == "four":
        j = (
            t.frombuffer(p, dtype=t.uint8).long()[:, None] >> t.tensor([0, 4]) & 15
        ).flatten()
        return ((j + 0.5) / 16 - 0.5) * t.pi, w
    if m in ("native", "half", "oracle", "shared"):
        return t.frombuffer(
            p, dtype=t.float16 if m == "half" else t.float32
        ).float().expand(64), w
    if m == "byte":
        return ((t.frombuffer(p, dtype=t.uint8).float() + 0.5) / 256 - 0.5) * t.pi, w
    j = (
        t.frombuffer(p[-16:], dtype=t.uint8).long()[:, None] >> t.arange(0, 8, 2) & 3
    ).flatten()
    if m == "mirror":
        return t.frombuffer(p[:16], dtype=t.float32)[j], w
    return ((j + 0.5) / 4 - 0.5) * t.pi, w


def run(stage):
    rows = []
    for seed in [956] if stage == "development" else [95601, 95602, 95603]:
        t.manual_seed(seed)
        truth = t.tensor([-0.85, -0.35, 0.2, 0.9])[
            t.randint(4, (64,))
        ] + 0.04 * t.randn(64)
        w = t.tensor([1.0, 0.0])
        u = axis(truth)
        s, n = t.randn(2, 64, 576)
        n[:, :64] *= 0.5
        n[:, 64:] *= 3
        x = s[:, :, None] * u[:, None] + n[:, :, None] * axis(truth + t.pi / 2)[:, None]
        y = s[:, :64] * truth.cos()[:, None] + 0.05 * t.randn(64, 64)
        for k in [8, 64]:
            a = t.zeros(64, requires_grad=True)
            opt = t.optim.Adam([a], lr=0.03)
            start = time.perf_counter()
            for _ in range(200):
                loss = (predict(x[:, :k], a, w) - y[:, :k]).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            fit = time.perf_counter() - start
            for m in modes:
                start = time.perf_counter()
                b = pack(m, truth if m == "oracle" else a.detach(), w)
                compile_s = time.perf_counter() - start
                r, v = decode(b)
                assert pack(m, truth if m == "oracle" else a.detach(), w) == b
                z = predict(x[:, 64:], r, v)
                start = time.perf_counter()
                for _ in range(60):
                    predict(x[:, 64:], *decode(b))
                us = (time.perf_counter() - start) * 1e6 / (60 * 32768)
                rows.append(
                    dict(
                        seed=seed,
                        shots=k,
                        mode=m,
                        bytes=len(b),
                        accuracy=float((z.sign() == s[:, 64:].sign()).float().mean()),
                        axis_error=float((r - truth).sin().abs().mean()),
                        train=64 * k if m != "oracle" else 0,
                        test=32768,
                        updates=200 if m != "oracle" else 0,
                        fit_s=fit if m != "oracle" else 0,
                        compile_s=compile_s,
                        mac_per_sample=2,
                        axes_per_batch=64,
                        us=us,
                        sha256=hashlib.sha256(b).hexdigest(),
                    )
                )
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as out:
            wr = csv.DictWriter(out, fieldnames=rows[0])
            wr.writeheader()
            wr.writerows(rows)
    for m in modes:
        print(
            m,
            *[
                np.mean(
                    [
                        [v[h] for h in ["bytes", "accuracy", "axis_error", "us"]]
                        for v in rows
                        if v["shots"] == k and v["mode"] == m
                    ],
                    0,
                )
                .round(6)
                .tolist()
                for k in [8, 64]
            ],
        )


if __name__ == "__main__":
    run(sys.argv[1])
