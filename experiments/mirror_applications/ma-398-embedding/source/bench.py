import torch as t, json, time, csv, statistics, sys, hashlib
from pathlib import Path

t.set_num_threads(1)


def means(x, j):
    return t.stack([x[j == i].mean(0) for i in range(16)])


def cluster(x):
    centers = x[:1]
    for _ in range(15):
        i = t.cdist(x, centers).amin(1).argmax()
        centers = t.cat([centers, x[i : i + 1]])
    for _ in range(20):
        j = t.cdist(x, centers).argmin(1)
        assert j.unique().numel() == 16
        centers = means(x, j)
    return j


def pack(m, z, w, j):
    return (
        json.dumps([m, len(z), 8, 16, 256]).encode().ljust(128)
        + w.numpy().tobytes()
        + z.detach().numpy().tobytes()
        + (j.byte().numpy().tobytes() if m not in ["private", "hash"] else b"")
    )


def load(b):
    m, n, *_ = json.loads(b[:128])
    a = t.frombuffer(bytearray(b[128 : 640 + 32 * n]), dtype=t.float32)
    j = (
        t.arange(256) % n
        if m in ["private", "hash"]
        else t.frombuffer(bytearray(b[640 + 32 * n :]), dtype=t.uint8).long()
    )
    return a[128:].reshape(n, 8), a[:128].reshape(8, 16), j


def predict(x, z, w, j):
    return (x * z[j]) @ w


def run(seed, kind):
    t.manual_seed(seed)
    ids = t.randperm(256) % 16
    truth = t.randn(16, 8)[ids] + 0.05 * t.randn(256, 8)
    stress = t.randn_like(truth)
    if kind == "stress":
        truth = stress
    w = t.randn(8, 16) / 8**0.5
    xs = t.randn(200, 256, 8)
    ys = ((xs * truth) @ w).softmax(-1)
    val = t.randn(32, 1, 8)
    rand = t.randperm(256) % 16
    for m in ["private", "hash", "random", "code", "mirror"]:
        j = rand if m == "random" else t.arange(256) % (16 if m == "hash" else 256)
        z = t.nn.Parameter(t.zeros(int(j.max()) + 1, 8))
        start = time.perf_counter()
        for step, (x, y) in enumerate(zip(xs, ys)):
            if step in (0, 150):
                if step == 150 and m in ["code", "mirror"]:
                    with t.no_grad():
                        sig = predict(val, z, w, j)
                        feat = (
                            (sig - sig.mean(-1, keepdim=True))
                            .transpose(0, 1)
                            .flatten(1)
                        )
                        j = cluster(feat if m == "mirror" else z)
                        z = t.nn.Parameter(means(z, j))
                opt = t.optim.Adam([z], lr=0.05)
                if step == 0:
                    start = time.perf_counter()
            opt.zero_grad()
            loss = -(y * predict(x, z, w, j).log_softmax(-1)).sum(-1).mean()
            loss.backward()
            opt.step()
        elapsed = time.perf_counter() - start
        with t.no_grad():
            b = pack(m, z, w, j)
            state = load(b)
            test = t.randn(64, 1, 8, generator=t.Generator().manual_seed(seed + 10000))
            out = predict(test, *state)
            assert t.equal(out, predict(test, z, w, j))
            target = ((test * truth) @ w).softmax(-1)
            times = []
            for _ in range(39):
                start = time.perf_counter()
                predict(test, *state)
                times.append(time.perf_counter() - start)
            yield dict(
                seed=seed,
                kind=kind,
                mode=m,
                nll=float(-(target * out.log_softmax(-1)).sum(-1).mean()),
                reconstruction=float(
                    (truth - z[j]).square().sum() / truth.square().sum()
                ),
                clusters=len(z),
                model=len(b),
                sha=hashlib.sha256(b).hexdigest(),
                updates=200,
                train_s=elapsed,
                eval_s=statistics.median(times[8:]),
                tokens=16384,
                mac_per_token=128,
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
