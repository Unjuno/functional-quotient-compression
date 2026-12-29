"""Separate paired initialization diagnostic after the primary screen."""

from bench import t, Model


def run(seed):
    t.manual_seed(seed)
    w = t.randn(1, 8, 8) / 8**0.5
    xs = t.randn(300, 4, 64, 8)
    test = t.randn(4, 1024, 8)
    ys = (xs @ w).tanh()
    y = (test @ w).tanh()
    for scale in [0, 0.2]:
        t.manual_seed(seed + 10000)
        f = Model("mirror")
        with t.no_grad():
            f.a.normal_(0, scale)
        opt = t.optim.Adam(f.parameters(), lr=0.01)
        for x, target in zip(xs, ys):
            opt.zero_grad()
            (f(x) - target).square().mean().backward()
            opt.step()
        with t.no_grad():
            r = f(test[:1].expand_as(test))
            print(
                seed,
                scale,
                float((f(test) - y).square().sum() / y.square().sum()),
                float((r - r.mean(0)).square().mean()),
            )


for seed in [310101, 310102, 310103]:
    run(seed)
