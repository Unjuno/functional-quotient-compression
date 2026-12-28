"""Post-hoc check of base polarity, no changes to the primary protocol."""

from mix import *


def replay(seed):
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
    ref = next(
        r
        for r in json.loads(Path("runs/fresh.json").read_text())
        if r["seed"] == seed and r["method"] == "direct"
    )
    assert (
        hashlib.sha256(pack("direct", seed, b, pair, "contrast")).hexdigest()
        == ref["sha256"]
    )
    base = pred(b, test, t.zeros(64, 64)).expand(len(A), -1)
    direct = pred(b, test, mix("direct", pair))
    reverse = pred(b, test, -mix("direct", pair))
    results = {}
    for key, out in dict(
        base=base, direct=direct, reverse=-reverse, centered=direct - base
    ).items():
        nll, acc = score(out, z[A], z[B])
        results[key] = [nll.mean().item(), acc.mean().item()]
    assert abs(results["direct"][0] - ref["nll"]) < 1e-10
    return results


if __name__ == "__main__":
    data = {s: replay(s) for s in [110601, 110602, 110603]}
    print(data)
    Path("runs/orientation.json").write_text(json.dumps(data, indent=2))
