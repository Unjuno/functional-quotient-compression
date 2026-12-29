from packet import *


def audit(seed, kind):
    g = np.random.default_rng(seed)
    w = softmax(g.normal(size=(64, 4)), 1).astype("<f4")
    if kind == "aligned":
        w = np.stack(
            [np.roll(row, j) for row in w[:4] for j in range(4) for _ in range(4)]
        )
        g.shuffle(w)
    t = np.stack([g.permutation(x)[:4] for _ in range(4)], 1).astype("u1")
    c, i = np.unique(w, axis=0, return_inverse=True)
    a = [t, c, i.astype("u1")]
    blob = json.dumps(
        ["hard", 64, 16, [(v.dtype.str, v.shape) for v in a]]
    ).encode().ljust(128) + b"".join(v.tobytes() for v in a)
    args = load(blob)
    np.testing.assert_equal(decode(*args)[0], w)
    start = time.perf_counter()
    for _ in range(30):
        draw(*args, g)
    wall = time.perf_counter() - start
    return dict(
        seed=seed,
        kind=kind,
        rows=len(c),
        size=len(blob),
        tokens_s=30 * 16384 / wall,
        sha=hashlib.sha256(blob).hexdigest(),
    )


if __name__ == "__main__":
    Path("AUDIT.json").write_text(
        json.dumps(
            [
                audit(s, k)
                for s in json.load(open("PROTOCOL.json"))["fresh"]["worlds_or_seeds"]
                for k in ["aligned", "private"]
            ],
            indent=2,
        )
    )
