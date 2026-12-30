"""Post-hoc serialization audit. No new test data or tuning."""
import torch
from bench import pack
for n in range(1,17):
    raw=len(pack(torch.zeros(n,742)))
    code=len(pack(torch.zeros(1,742),torch.zeros(n,4),torch.zeros(4,742)))
    print(n,raw,code)
    assert (code<raw)==(n>=6)
