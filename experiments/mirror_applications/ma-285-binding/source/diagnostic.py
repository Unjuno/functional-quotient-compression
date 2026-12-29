"""Post-hoc equal-size additive vs sequential transform on new aligned worlds."""

from bench import t, idx, transform, json


def compare(seed):
    t.manual_seed(seed)
    w = t.randn(16, 16) / 4
    h = w.expand(8, -1, -1)
    skew = t.zeros(8, 16, 16)
    i = t.arange(0, 16, 2)
    skew[:, i, i + 1] = 0.25 * t.randn(8, 8)
    delta = skew - skew.mT + 0.08 * t.randn(8, 16)[:, idx]
    x = t.randn(8, 128, 16) @ w
    result = {"seed": seed}
    for mode in ["mirror", "add"]:
        a = t.zeros(8, 32, requires_grad=True)
        opt = t.optim.Adam([a], lr=0.03)

        def f(z):
            if mode == "mirror":
                return transform(z, mode, a)
            return transform(z, "two", a) + z @ a[:, 16:][:, idx]

        for _ in range(120):
            opt.zero_grad()
            (f(h) - (h + h @ delta)).square().mean().backward()
            opt.step()
        with t.no_grad():
            y = x + x @ delta
            result[mode] = float((f(x) - y).square().sum() / y.square().sum())
    return result


print(json.dumps([compare(s) for s in range(285101, 285104)], indent=2))
