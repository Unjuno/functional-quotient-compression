"""Development-only error trajectories after freezing."""

from bench import torch, data, fit, encode, rollout

torch.manual_seed(766000)
w, u = fit(*data(32))
y, mask = data(16, True)
for m in ["full", "mirror", "pooled", "diffuse"]:
    z = rollout(encode(w, u, m), y, mask)
    e = (((z - y) * mask).norm(dim=(-2, -1)) / (y * mask).norm(dim=(-2, -1))).mean(
        (1, 2)
    )
    print(m, e.tolist())
