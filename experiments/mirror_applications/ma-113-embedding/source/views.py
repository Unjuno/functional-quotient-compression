import torch as t, json, random, time, csv, sys, hashlib
from pathlib import Path

t.set_num_threads(1)
p = json.loads(Path("PROTOCOL.json").read_text())
modes = [
    "tied",
    "bias",
    "gain",
    "rank2",
    "private",
    "dense",
    "domain",
    "classgain",
    "classbias",
    "mirror",
]


classes = t.tensor(
    [
        0
        if chr(i).isdigit()
        else 1
        if chr(i).isalpha()
        else 2
        if chr(i).isspace()
        else 3
        for i in range(128)
    ]
)


def data(seed):
    rng = random.Random(seed)
    pairs = rng.sample(range(10000), 512)
    counts = t.zeros(2, 3, 128, 128)
    for j, k in enumerate(pairs):
        a, b = divmod(k, 100)
        op, word, c = rng.choice(
            [("+", "plus", a + b), ("-", "minus", a - b), ("*", "times", a * b)]
        )
        v = rng.choice("xyz")
        for d, line in enumerate(
            [
                f"{v} = {a} {op} {b}\nprint({v})",
                f"{a}{op}{b}={c}",
                f"{a} {word} {b} equals {c}.",
            ]
        ):
            ids = list(("\n" + line + "\n").encode())
            for i, l in zip(ids, ids[1:]):
                counts[int(j >= 384), d, i, l] += 1
    return counts / counts.sum((-1, -2), keepdim=True)


def init(m):
    e = t.randn(128, 16) * 0.25
    w = t.randn(16, 16) * 0.25
    return [e, w] + {
        "bias": [t.zeros(3, 1, 16)],
        "gain": [t.zeros(3, 1, 16)],
        "rank2": [t.randn(3, 16, 2) * 0.25, t.zeros(3, 2, 16)],
        "dense": [t.eye(16).repeat(3, 1, 1)],
        "private": [e.repeat(3, 1, 1)],
        "domain": [t.zeros(3, 1, 8)],
        "classgain": [t.zeros(3, 4, 16)],
        "classbias": [t.zeros(3, 4, 16)],
        "mirror": [t.zeros(3, 4, 8)],
    }.get(m, [])


def run(m, q):
    e, w, *a = q
    x = e.expand(3, -1, -1)
    if m == "bias":
        x = x + a[0]
    if m == "gain":
        x = x * (1 + a[0])
    if m == "rank2":
        x = x + (x @ a[0]) @ a[1]
    if m == "dense":
        x = x @ a[0]
    if m == "private":
        x = a[0]
    if m in ("mirror", "classgain", "classbias"):
        a = [a[0][:, classes]]
    if m == "classgain":
        x = x * (1 + a[0])
    if m == "classbias":
        x = x + a[0]
    if m in ("mirror", "domain"):
        u, v = x[..., ::2], x[..., 1::2]
        c, s = a[0].cos(), a[0].sin()
        x = t.stack([u * c - v * s, u * s + v * c], -1).flatten(-2)
    return (x @ w) @ e.T


def pack(m, p):
    return json.dumps([m, [list(a.shape) for a in p]]).encode().ljust(128) + b"".join(
        a.detach().numpy().astype("<f4").tobytes() for a in p
    )


def unpack(b):
    m, sh = json.loads(b[:128])
    v = t.frombuffer(bytearray(b[128:]), dtype=t.float32)
    return m, [
        x.reshape(s) for s, x in zip(sh, v.split([int(t.tensor(s).prod()) for s in sh]))
    ]


def world(seed):
    train, test = data(seed)

    def loss(x, c):
        return -(x.log_softmax(-1) * c).sum((-1, -2))

    for m in modes:
        t.manual_seed(seed)
        q = [a.requires_grad_() for a in init(m)]
        opt = t.optim.Adam(q, lr=0.04)
        start = time.perf_counter()
        for _ in range(180):
            opt.zero_grad()
            loss(run(m, q), train).mean().backward()
            opt.step()
        wall = time.perf_counter() - start
        blob = pack(m, q)
        args = unpack(blob)
        y = run(*args)
        assert t.equal(y, run(m, q).detach())
        start = time.perf_counter()
        for _ in range(100):
            run(*args)
        elapsed = (time.perf_counter() - start) / 100
        a = loss(y, test)
        yield dict(
            seed=seed,
            mode=m,
            nll=float(a.mean()),
            code=float(a[0]),
            math=float(a[1]),
            text=float(a[2]),
            seen=float(loss(y, train).mean()),
            model=len(blob),
            train_s=wall,
            eval_s=elapsed,
            updates=180,
            macs=2304 + dict(domain=32, mirror=32, rank2=64, dense=256).get(m, 0),
            sha=hashlib.sha256(blob).hexdigest(),
        )


if __name__ == "__main__":
    stage = sys.argv[1]
    rows = [
        r
        for seed in json.load(open("PROTOCOL.json"))[stage]["worlds_or_seeds"]
        for r in world(seed)
    ]
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    for r in rows:
        print(r["mode"], r["nll"], r["model"])
