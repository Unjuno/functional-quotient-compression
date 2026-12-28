import numpy as np
from spectrum import (
    t,
    fit,
    pred,
    canon,
    load_digits,
    train_test_split,
    loss,
    now,
    Path,
    json,
    csv,
    sys,
    hashlib,
)


def sign(x):
    return np.where(x >= 0, np.float32(1), np.float32(-1))


def bits(x):
    return np.packbits(x >= 0).tobytes()


def encode(m, x):
    if m == "native":
        return x.tobytes(), x
    if m == "int4":
        scale = np.maximum(abs(x).max(-1, keepdims=True) / 7, np.float32(1e-20))
        q = np.rint(x / scale).astype(np.int8)
        return scale.tobytes() + (
            (q[..., ::2] & 15) | ((q[..., 1::2] & 15) << 4)
        ).tobytes(), scale * q
    scale = abs(x).mean(-1, keepdims=True)
    if m == "binary":
        return scale.tobytes() + bits(x), scale * sign(x)
    base = sign(sign(x).sum(0))
    k = 8 if m == "view" else 64
    mask = sign((x * base).reshape(10, 4, -1, k).sum(-1))
    return scale.tobytes() + bits(base) + bits(mask), scale * base * np.repeat(
        mask, k, -1
    )


def unpack(m, data):
    def signs(blob):
        return np.unpackbits(np.frombuffer(blob, np.uint8)).astype(np.float32) * 2 - 1

    if m == "native":
        return np.frombuffer(data, np.float32).reshape(10, 4, 64)
    s = np.frombuffer(data[:160], np.float32).reshape(10, 4, 1)
    if m == "int4":
        v = np.frombuffer(data[160:], np.uint8)
        q = np.stack([v & 15, v >> 4], 1).astype(np.int8)
        q[q >= 8] -= 16
        return s * q.reshape(10, 4, 64)
    if m == "binary":
        return s * signs(data[160:]).reshape(10, 4, 64)
    base = signs(data[160:192]).reshape(4, 64)
    return (
        s
        * base
        * np.repeat(signs(data[192:]).reshape(10, 4, -1), 8 if m == "view" else 64, -1)
    )


def read(blob):
    h = json.loads(blob[:256])
    i = 256
    b = []
    for s in h["shapes"]:
        j = i + 4 * int(np.prod(s))
        b.append(t.frombuffer(bytearray(blob[i:j]), dtype=t.float32).reshape(s))
        i = j
    return b, t.from_numpy(unpack(h["method"], blob[i:]).copy())


def unmerged(b, x, p):
    w, a, v, c, o, e = b
    h = (x @ w.T + a).relu()
    return (((h @ v.T + c) + (h @ p[:, 2:].mT) @ p[:, :2]).relu() @ o.T + e).squeeze(-1)


def run(seed):
    t.manual_seed(seed)
    x, y = load_digits(return_X_y=True)
    i, j = train_test_split(range(len(x)), test_size=0.3, stratify=y, random_state=seed)
    x = t.tensor(x) / 16
    y = t.tensor(y)
    train = x[i]
    test = x[j]
    labels = (t.arange(10)[:, None] == y[i]).double()
    z = t.arange(10)[:, None] == y[j]
    start = now()
    net = t.nn.Sequential(
        t.nn.Linear(64, 64),
        t.nn.ReLU(),
        t.nn.Linear(64, 64),
        t.nn.ReLU(),
        t.nn.Linear(64, 1),
    )
    b = fit(list(net.parameters()), lambda: net(train).flatten(), (y[i] % 2).double())
    base_time = now() - start
    start = now()
    a = [
        t.zeros(10, 64, 2, requires_grad=True),
        (t.randn(10, 2, 64) / 8).requires_grad_(),
    ]
    pair = fit(a, lambda: pred(b, train, a[0] @ a[1]), labels)
    elapsed = now() - start
    d = pair[0] @ pair[1]
    rows = []
    start = now()
    u, s, v = canon(d, 2)
    vectors = (t.cat([u.mT, v], 1) * s.sqrt().repeat(1, 2)[:, :, None]).float().numpy()
    build = now() - start
    b = [r.float() for r in b]
    test = test.float()
    for m in ["native", "int4", "binary", "shared", "view"]:
        h = json.dumps(
            dict(
                method=m,
                tasks=list(range(10)),
                dtype="float32",
                shapes=[list(r.shape) for r in b],
                scale=16,
                activation="relu",
            )
        ).encode()
        assert len(h) <= 256
        packed, expected = encode(m, vectors)
        blob = h.ljust(256) + b"".join(r.numpy().tobytes() for r in b) + packed
        start = now()
        bb, p = read(blob)
        cold = now() - start
        assert np.array_equal(expected, p.numpy()) and all(
            t.equal(a, c) for a, c in zip(b, bb)
        )
        start = now()
        for _ in range(30):
            logits = unmerged(bb, test, p)
        warm = (now() - start) / 30

        def score(q):
            return sum((q * (z == c)).sum(1) / (z == c).sum(1) for c in (0, 1)) / 2

        nll = score(loss(logits, z.float(), reduction="none"))
        acc = score((logits > 0) == z)
        rows.append(
            dict(
                seed=seed,
                method=m,
                nll=nll.mean().item(),
                accuracy=acc.mean().item(),
                bytes=len(blob),
                adapter=len(packed),
                base_s=base_time,
                fit_s=elapsed,
                build_s=build,
                cold_s=cold,
                warm_s=warm,
                updates=100,
                train=len(i),
                test=len(j),
                mac=8512,
                task_nll=json.dumps(nll.tolist()),
                sha256=hashlib.sha256(blob).hexdigest(),
            )
        )
    return rows


def decision(rows):
    def avg(m, k="nll"):
        a = [r[k] for r in rows if r["method"] == m]
        return sum(a) / len(a)

    if avg("native", "accuracy") < 0.75:
        return "NOT ESTABLISHED"
    return (
        "PROMISING"
        if avg("view") <= min(avg("binary") + 0.02, avg("shared") - 0.01)
        and avg("view", "bytes") < avg("binary", "bytes")
        else "FAIL"
    )


if __name__ == "__main__":
    mode = sys.argv[1]
    rows = []
    for seed in json.loads(Path("PROTOCOL.json").read_text())[mode]["worlds_or_seeds"]:
        rows.extend(run(seed))
        print(seed, decision(rows), flush=True)
        Path("runs/" + mode + ".json").write_text(json.dumps(rows, indent=2))
    if mode == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
