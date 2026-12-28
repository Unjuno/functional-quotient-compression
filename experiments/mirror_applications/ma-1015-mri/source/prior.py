import math

H = W = 32
import torch
from torch import nn
import torch.nn.functional as F


def phantom(seed, target=False):
    g = torch.Generator().manual_seed(seed)
    y, x = torch.meshgrid(
        torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij"
    )
    out = torch.zeros(H, W)
    count = 4 if not target else 6
    for j in range(count):
        cx = (torch.rand((), generator=g).item() - 0.5) * (0.8 if not target else 1.1)
        cy = (torch.rand((), generator=g).item() - 0.5) * (0.8 if not target else 1.1)
        sx = 0.10 + 0.18 * torch.rand((), generator=g).item()
        sy = 0.08 + 0.20 * torch.rand((), generator=g).item()
        amp = 0.2 + 0.8 * torch.rand((), generator=g).item()
        out += amp * torch.exp(-(((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2) / 2)
    out /= out.max().clamp_min(1e-8)
    phase = 0.12 * torch.sin(2 * x + seed * 0.0001) * torch.cos(3 * y)
    return torch.stack([out * torch.cos(phase), out * torch.sin(phase)])


def sens(site):
    y, x = torch.meshgrid(
        torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij"
    )
    th = (
        math.pi / 4
        + site * 0.12
        + 0.09 * torch.sin((1 + site * 0.3) * math.pi * x) * torch.cos(math.pi * y)
    )
    p1 = site * 0.32 + 0.18 * x + 0.05 * y
    p2 = -site * 0.25 + 0.14 * y - 0.04 * x
    s1 = torch.polar(torch.cos(th), p1)
    s2 = torch.polar(torch.sin(th), p2)
    return torch.stack([s1, s2])


class Prior(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Conv2d(2, 8, 3, padding=1)
        self.b = nn.Conv2d(8, 4, 3, padding=1)
        self.c = nn.Conv2d(4, 2, 3, padding=1)

    def feat(self, x):
        return F.silu(self.b(F.silu(self.a(x))))

    def forward(self, x, code=None, mode="base"):
        z = self.feat(x)
        if code is not None:
            if mode == "film":
                z = (
                    z * (1 + code[:4][None, :, None, None])
                    + code[4:][None, :, None, None]
                )
            elif mode == "gain":
                z = z * (1 + code.repeat_interleave(2)[None, :, None, None])
            elif mode == "mirror":
                a, b = code
                ca, sa = torch.cos(a), torch.sin(a)
                cb, sb = torch.cos(b), torch.sin(b)
                u = z.clone()
                u[:, 0] = ca * z[:, 0] - sa * z[:, 1]
                u[:, 1] = sa * z[:, 0] + ca * z[:, 1]
                u[:, 2] = cb * z[:, 2] - sb * z[:, 3]
                u[:, 3] = sb * z[:, 2] + cb * z[:, 3]
                z = u
        return self.c(z) + x
