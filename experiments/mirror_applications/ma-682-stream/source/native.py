"""Independent native constrained greedy check on development."""

import torch
from bench import run

for seed in (682000, 682001):
    torch.manual_seed(seed)
    utility = (torch.randn(8, 16) * 0.65 * torch.linspace(0.5, 2, 8)[:, None]).square()
    reserve = []
    for i in range(1, 9):
        cost = torch.linspace(0.3, 0.6, 8)[:i].square()
        free = int((cost.cumsum(0) <= 0.64).sum())
        reserve.append(i - free)
        # Include the optional suppressions among remaining candidates.
    costs = torch.linspace(0.3, 0.6, 8).square().repeat(8, 1)
    for j, n in enumerate(reserve):
        costs[j, j + 1 - n :] = 0
    selected = (
        torch.cat([costs, utility], 1).flatten().topk(48 - sum(reserve)).indices // 24
    )
    counts = torch.tensor(reserve) + torch.bincount(selected, minlength=8)
    assert counts.tolist() == list(run(seed, "aligned"))[4]["counts"]
    print(seed, counts.tolist())
