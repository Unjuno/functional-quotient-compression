import torch as t, numpy as np, itertools, sys, time, csv, json, hashlib
from pathlib import Path

t.set_num_threads(1)
modes = ["native", "byte", "four", "shared", "mirror", "rank8"]


def scores(x, f, p):
    def step(a, w):
        return t.fft.fft2(a * t.exp(1j * w), norm="ortho")

    z = step(step(step(x, f[0]), p.reshape(16, 1, 8, 8)), f[1])
    return (
        z.abs()
        .square()
        .reshape(16, len(x), 2, 4, 2, 4)
        .sum((3, 5))
        .flatten(2)
        .clamp_min(1e-9)
        .log()
    )


def pack(m, f, p):
    b = m.encode().ljust(128) + f.numpy().tobytes()
    if m == "native":
        return b + p.numpy().tobytes()
    if m in ["byte", "four"]:
        n = 256 if m == "byte" else 16
        j = (p / (2 * t.pi) * n).round().long() % n
        if n == 16:
            j = j[:, ::2] + 16 * j[:, 1::2]
        return b + j.byte().numpy().tobytes()
    a = p.mean(0)
    b += a.half().numpy().tobytes()
    if m == "shared":
        return b
    u, s, v = t.linalg.svd(p - a, full_matrices=False)
    k = 4 if m == "mirror" else 8
    return (
        b + (u[:, :k] * s[:k]).half().numpy().tobytes() + v[:k].half().numpy().tobytes()
    )


def decode(b):
    m = b[:128].decode().strip()
    f = t.frombuffer(bytearray(b[128:640]), dtype=t.float32).reshape(2, 8, 8)
    a = bytearray(b[640:])
    if m == "native":
        p = t.frombuffer(a, dtype=t.float32).view(16, 64)
    elif m in ["byte", "four"]:
        j = t.frombuffer(a, dtype=t.uint8).long()
        if m == "four":
            j = t.stack([j % 16, j // 16], 1)
        p = j.reshape(16, 64) * (2 * t.pi / (16 if m == "four" else 256))
    else:
        v = t.frombuffer(a, dtype=t.float16).float()
        p = v[:64].expand(16, 64)
        if m != "shared":
            k = 4 if m == "mirror" else 8
            p = p + v[64 : 64 + 16 * k].view(16, k) @ v[64 + 16 * k :].view(k, 64)
    return f, p


def run(stage):
    rows = []
    for seed in [975] if stage == "development" else [97501, 97502, 97503]:
        t.manual_seed(seed)
        f = t.rand(2, 8, 8) * 2 * t.pi
        labels = t.tensor(list(itertools.permutations(range(4))))[t.randperm(24)[:16]]
        i = t.arange(8)
        spots = t.stack(
            [
                t.exp(-((i[:, None] - a) ** 2 + (i - b) ** 2) / 2)
                for a, b in itertools.product([2, 5], repeat=2)
            ]
        )

        def data(n):
            return spots.repeat(n, 1, 1) + 0.08 * t.randn(4 * n, 8, 8), labels.repeat(
                1, n
            )

        x, y = data(8)
        h, r = data(128)
        p = t.zeros(16, 64, requires_grad=True)
        opt = t.optim.Adam([p], lr=0.08)
        start = time.perf_counter()
        for _ in range(120):
            loss = t.nn.functional.cross_entropy(
                scores(x, f, p).view(-1, 4), y.flatten()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        fit = time.perf_counter() - start
        with t.no_grad():
            for m in modes:
                start = time.perf_counter()
                b = pack(m, f, p.detach())
                compile_s = time.perf_counter() - start
                a, q = decode(b)
                assert t.equal(a, f) and t.equal(q, decode(bytes(bytearray(b)))[1])
                z = scores(h, a, q)
                start = time.perf_counter()
                for _ in range(6):
                    scores(h, a, q)
                us = (time.perf_counter() - start) * 1e6 / 49152
                rows.append(
                    dict(
                        seed=seed,
                        mode=m,
                        bytes=len(b),
                        accuracy=float((z.argmax(-1) == r).float().mean()),
                        changed=float(
                            (t.exp(1j * q.diff(dim=0)).angle().abs() > 0.01)
                            .float()
                            .sum(1)
                            .mean()
                        ),
                        fixed_layers=2,
                        programmable=1,
                        repositions=0,
                        fft_per_example=3,
                        train=512,
                        test=8192,
                        updates=120,
                        fit_s=fit,
                        compile_s=compile_s,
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
            np.mean(
                [
                    [v[h] for h in ["bytes", "accuracy", "changed", "us"]]
                    for v in rows
                    if v["mode"] == m
                ],
                0,
            ),
        )


if __name__ == "__main__":
    run(sys.argv[1])
