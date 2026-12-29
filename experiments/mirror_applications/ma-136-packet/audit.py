"""Post-hoc order check and ordinary per-increment deterministic mask."""

from packet import *
import packet

original = packet.route


def route(m, a):
    if m == "sparse":
        return np.unpackbits(a[3]).reshape(64, 3).astype(bool)
    return original(m, a)


packet.route = route
import statistics

rows = []
for seed in [136011, 136012, 136013]:
    g = np.random.default_rng(seed)
    p = softmax(g.normal(size=(64, 4, 16)), -1).astype("<f4")
    r = mask(g.permutation([4] * 32 + [2] * 16 + [1] * 16))
    p[:, 1:][r] = np.eye(16)[p[:, 1:][r].argmax(1)]
    args = {}
    for m in ["ptp", "mirror"]:
        b = export(m, p)
        assert hashlib.sha256(b).hexdigest() == next(
            v["sha"]
            for v in json.loads(Path("runs/fresh.json").read_text())
            if v["kind"] == "aligned" and v["mode"] == m and v["seed"] == seed
        )
        args[m] = load(b)
    a = args["mirror"][1]
    bits = np.packbits((p[:, 1:] > 0).sum(-1) == 1)
    sparse = [*a[:3], bits]
    blob = json.dumps(
        ["sparse", 64, 16, [(v.dtype.str, v.shape) for v in sparse]]
    ).encode().ljust(128) + b"".join(v.tobytes() for v in sparse)
    args["sparse"] = load(blob)
    np.testing.assert_array_equal(
        draw(*args["mirror"], np.random.default_rng(seed)),
        draw(*args["sparse"], np.random.default_rng(seed)),
    )
    for k in range(12):
        row = dict(seed=seed, round=k, sparse_bytes=len(blob))
        for m in np.roll(list(args), k)[:: (-1) ** k]:
            start = time.perf_counter()
            for _ in range(20):
                draw(*args[m], g)
            row[str(m)] = time.perf_counter() - start
        rows.append(row)
Path("AUDIT.json").write_text(json.dumps(rows, indent=2))
print(
    len(blob),
    [statistics.median(r[m] / r["mirror"] for r in rows) for m in ["ptp", "sparse"]],
)
