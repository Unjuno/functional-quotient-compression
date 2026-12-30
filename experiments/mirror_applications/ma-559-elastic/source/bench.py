import torch, time, statistics, json, sys, csv, hashlib, numpy as np
from pathlib import Path

torch.set_num_threads(1)
rand = torch.randn


def init(m):
    def pair(n, k):
        return [rand(n, 12, k) / 12**0.5, rand(n, k, 12) / 4]

    return [
        *pair(8 if m == "private" else 1, 16),
        *pair(
            8 if m in ("private", "mirror", "one") else 1,
            dict(wide=32, one=1).get(m, 4),
        ),
        torch.zeros(8, 1, 12) if m == "nested" else torch.ones(8, 1, 16),
        torch.ones(8, 1, 32 if m == "wide" else 4),
    ][: 4 if m == "private" else 5 if m in ("nested", "mirror", "one") else 6]


def forward(m, p, x, full):
    a, b, c, d = p[:4]
    if m == "nested":
        x = x + p[4]
    h = (x @ a).relu()
    if m not in ("nested", "private"):
        h = h * p[4]
    y = h @ b
    if not full:
        return y
    z = (x @ c).relu()
    if len(p) == 6:
        z = z * p[5]
    return y + z @ d


def pack(m, p):
    return json.dumps([m, [list(v.shape) for v in p]]).encode().ljust(128) + b"".join(
        v.detach().numpy().tobytes() for v in p
    )


def load(raw):
    m, s = json.loads(raw[:128])
    v = torch.tensor(np.frombuffer(raw, "f", offset=128))
    return m, [u.reshape(t) for u, t in zip(v.split([int(np.prod(t)) for t in s]), s)]


def run(seed, kind):
    torch.manual_seed(seed)
    mode = "mirror" if kind == "aligned" else "gain"
    teacher = init(mode)
    for g in teacher[4:]:
        g.uniform_(0.5, 1.5)
    x, q = rand(8, 128, 12), rand(8, 512, 12)
    y, target = [forward(mode, teacher, z, True) for z in (x, q)]
    for m in ["nested", "gain", "wide", "mirror", "private", "one"]:
        torch.manual_seed(seed + 10)
        p = init(m)
        opt = torch.optim.Adam([v.requires_grad_() for v in p], lr=0.025)
        for _ in range(400):
            opt.zero_grad()
            loss = (
                sum((forward(m, p, x, f) - y).square().mean() for f in (False, True))
                / 2
            )
            loss.backward()
            opt.step()
        raw = pack(m, p)
        bank = load(raw)
        row = dict(
            seed=seed,
            kind=kind,
            mode=m,
            model=len(raw),
            sha=hashlib.sha256(raw).hexdigest(),
        )
        for full in (False, True):
            pred = forward(*bank, q, full)
            torch.testing.assert_close(pred, forward(m, p, q, full))
            times = []
            for _ in range(7):
                start = time.perf_counter()
                forward(*bank, q, full)
                times.append(time.perf_counter() - start)
            row["error" if full else "small"] = float(
                (pred - target).square().mean() / target.square().mean()
            )
            row["eval_s" if full else "small_s"] = statistics.median(times)
            row["mac" if full else "small_mac"] = 24 * (16 + full * p[2].shape[-1])
        yield row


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
