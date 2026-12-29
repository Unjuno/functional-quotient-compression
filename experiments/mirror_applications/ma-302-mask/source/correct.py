"""Post-hoc lossless residual audit. Keep primary results unchanged."""

from bench import np, dump, load, shift


def audit(seed, kind):
    g = np.random.default_rng(seed)
    w = (g.normal(size=(32, 32)) / 32**0.5).astype("f")
    a = g.normal(size=(32, 32))
    z = g.normal(size=(16, 32, 32))
    if kind == "aligned":
        z = shift(np.broadcast_to(a, z.shape), g.integers(32, size=16)) + 0.05 * z
    t = z > 0
    b = dump("mirror", w, t, seed + 1000)
    v = load(b)[0]()
    ix = np.flatnonzero(v != t).astype("<u2")
    payload = b"C" + b + ix.tobytes()
    recovered = load(payload[1:4369])[0]().flatten()
    recovered[np.frombuffer(payload, "<u2", offset=4369)] ^= 1
    np.testing.assert_equal(recovered, t.flatten())
    print(seed, kind, len(ix), len(payload), len(dump("packed", w, t, seed)))


for s in [302011, 302012, 302013]:
    for k in ["aligned", "stress"]:
        audit(s, k)
