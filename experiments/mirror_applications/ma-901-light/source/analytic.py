"""Post hoc known-normal control. Separate from frozen gate."""

from bench import *


def check(seed, kind):
    torch.manual_seed(seed)
    alb = 0.2 + 0.55 * torch.rand(2048, 3)
    g = 0.8 + 0.3 * torch.rand(4, 3)
    light = torch.nn.functional.normalize(rand(12, 3), dim=1)
    shade = 0.65 + 0.3 * light @ xyz().T
    shadow = 0.25 + 0.75 * torch.rand(12, 2048)
    truth = alb * (shade if kind == "aligned" else shade * shadow)[:, :, None]
    obs = truth[:, None] * g[None, :, None]
    seen = (torch.arange(12)[:, None] + torch.arange(4)) % 4 != 0
    v = (
        obs[seen].view(12, 3, 2048, 3) / g[torch.where(seen)[1]].view(12, 3, 1, 3)
    ).mean(1)
    a = v.mean(0)
    h = (v * a).sum(-1) / a.square().sum(-1)
    # Recover a common mean shading vector from spatial ratios.
    x = torch.cat([torch.ones(2048, 1), xyz()], 1)
    q = torch.linalg.qr(x).Q
    z = h[:, :, None] * x
    res = z - q @ (q.T @ z)
    _, _, vh = torch.linalg.svd(res.flatten(0, 1), full_matrices=False)
    s = vh[-1] / vh[-1, 0]
    b = x @ s
    raw = pack(g, a / b[:, None], (h * b) @ torch.linalg.pinv(x.T))

    def fn():
        gains, albedo, c = load(raw)
        return render(
            "mirror", [gains, albedo, c, torch.cat([torch.ones(2048, 1), xyz()], 1).T]
        )

    y, e = timed(fn)
    return dict(
        seed=seed,
        kind=kind,
        model=len(raw),
        error=float((y - render("dense", [g, truth])).square().mean()),
        eval_s=e,
    )


if __name__ == "__main__":
    rows = [
        check(s, k)
        for s in json.load(open("PROTOCOL.json"))["fresh"]["worlds_or_seeds"]
        for k in ("aligned", "stress")
    ]
    Path("runs/analytic.json").write_text(json.dumps(rows, indent=2))
    print(rows)
