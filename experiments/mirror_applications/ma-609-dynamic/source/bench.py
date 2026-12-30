import torch, time, statistics, json, sys, csv, hashlib, numpy as np
from pathlib import Path

torch.set_num_threads(1)
rand = torch.randn


def init(m):
    if m == "off":
        return []
    n = 4 if m in ("drop", "always") else 1
    p = [rand(n, 16, 4) / 4, rand(n, 4, 16) / 4]
    if m in ("layer", "mirror"):
        p.append(torch.ones(4, 4))
    if m == "mirror":
        p.append(torch.ones(4, 4))
    return p


def forward(x, w, p, k):
    for j in range(4):
        x = x + 0.25 * (x @ w[j]).tanh()
        if p and j >= 4 - k:
            i = j % len(p[0])
            z = (x @ p[0][i]).relu()
            if len(p) >= 3:
                z = z * p[2][j]
            if len(p) == 4:
                z = z * p[3][k - 1]
            x = x + 0.4 * (z @ p[1][i])
    return x


def pack(w, p):
    return json.dumps(
        [4, 16, 0.25, 0.4, [list(v.shape) for v in [w, *p]]]
    ).encode().ljust(128) + b"".join(v.detach().numpy().tobytes() for v in [w, *p])


def load(raw):
    s = json.loads(raw[:128])[-1]
    z = torch.tensor(np.frombuffer(raw, "f", offset=128))
    w, *p = [u.reshape(t) for u, t in zip(z.split([int(np.prod(t)) for t in s]), s)]
    return w, p


def run(seed, kind):
    torch.manual_seed(seed)
    w = rand(4, 16, 16) / 4
    x, q = rand(1024, 16), rand(512, 16)
    t = init("layer" if kind == "aligned" else "drop")
    if kind == "aligned":
        t[2].uniform_(-1, 1)
    y, target = [forward(v, w, t, 4) for v in [x, q]]
    scale = (target - forward(q, w, [], 0)).square().mean()
    batches = torch.randint(1024, (500, 128))
    for m in ["drop", "tied", "layer", "mirror", "always", "off"]:
        torch.manual_seed(seed + 10)
        p = init(m)
        if p:
            opt = torch.optim.Adam([v.requires_grad_() for v in p], lr=0.02)
            for j, ix in enumerate(batches):
                opt.zero_grad()
                loss = (
                    (forward(x[ix], w, p, 4 if m == "always" else j % 4 + 1) - y[ix])
                    .square()
                    .mean()
                )
                loss.backward()
                opt.step()
        raw = pack(w, p)
        bank = load(raw)
        errors = []
        times = []
        for k in range(1, 5):
            z = forward(q, *bank, k)
            torch.testing.assert_close(z, forward(q, w, p, k))
            errors.append(float((z - target).square().mean() / scale))
            ts = []
            for _ in range(7):
                start = time.perf_counter()
                forward(q, *bank, k)
                ts.append(time.perf_counter() - start)
            times.append(statistics.median(ts))
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=statistics.mean(errors),
            curve=errors,
            model=len(raw),
            sha=hashlib.sha256(raw).hexdigest(),
            eval_s=statistics.mean(times),
            seconds=times,
            base_mac=1024,
            adapter_mac=[128 * k if p else 0 for k in range(1, 5)],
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
