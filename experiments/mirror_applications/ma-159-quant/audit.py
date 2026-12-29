"""Post-hoc precision control using identical independent Lloyd indices."""

from quant import *

rows = []
original = json.loads(Path("runs/fresh.json").read_text())
for ref in original:
    if ref["mode"] != "full":
        continue
    seed, kind = ref["seed"], ref["kind"]
    g = np.random.default_rng(seed)
    j = np.arange(16)
    centers = (
        j - 7.5 + np.array([-1, -0.4, 0.4, 1])[:, None] * 0.4 * (-1.0) ** j
        if kind == "aligned"
        else np.sort(g.normal(0, 5, (4, 16)), 1)
    )
    w = (
        centers[np.arange(4)[:, None, None], g.integers(16, size=(4, 64, 64))]
        + g.normal(0, 0.02, (4, 64, 64))
    ).astype("f")
    x = g.normal(size=(512, 64)).astype("f")
    y = x @ w
    b = export("full", w)
    assert hashlib.sha256(b).hexdigest() == ref["sha"]
    _, a = load(b)
    a[1] = a[1].astype("<f2")
    blob = json.dumps(
        ["full", 64, 4, [(v.dtype.str, v.shape) for v in a]]
    ).encode().ljust(128) + b"".join(v.tobytes() for v in a)
    args = load(blob)
    z = x @ decode(*args).astype("f")
    error = ((z - y) ** 2).sum((1, 2)) / (y * y).sum((1, 2))
    start = time.perf_counter()
    for _ in range(100):
        decode(*args).astype("f")
    rows.append(
        dict(
            seed=seed,
            kind=kind,
            nmse=error.mean().item(),
            decode_s=(time.perf_counter() - start) / 100,
            model=len(blob),
            sha=hashlib.sha256(blob).hexdigest(),
        )
    )
Path("AUDIT.json").write_text(json.dumps(rows, indent=2))
for k in ["aligned", "private"]:
    print(k, len(blob), np.mean([r["nmse"] for r in rows if r["kind"] == k]))
