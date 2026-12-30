"""Post-hoc development-only count by geometry diagnostic."""

from bench import torch, rand, grid, basis, project

torch.manual_seed(735000)
c = rand(512, 8)
v = rand(16, 128, 8)
d = torch.exp(-0.08 * torch.arange(1, 5).square()).repeat(2)
a = torch.linalg.lstsq(
    c @ basis(grid(16)).T @ project(grid(16)), c * d, driver="gelsd"
).solution
for n in [6, 12]:
    r = torch.rand(16, n)
    for name, pos in [("jitter", grid(n) + 0.6 * (r - 0.5) / n), ("random", r)]:
        e = (v @ basis(pos).mT @ project(pos) @ a - v * d) @ basis(grid(64)).T
        print(
            n,
            name,
            float(
                (
                    e.norm(dim=(1, 2)) / (v * d @ basis(grid(64)).T).norm(dim=(1, 2))
                ).mean()
            ),
        )
