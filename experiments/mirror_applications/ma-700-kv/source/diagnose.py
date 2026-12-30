"""Post-hoc development check for common-mode inflation of output norm."""

import torch
from bench import rand, encode, read

for shift in (0, 12):
    torch.manual_seed(700000)
    x = rand(2, 1, 512, 32)
    x[..., 0] += shift
    a = rand(2, 8, 16)
    q = rand(8, 64, 32)
    y = read(encode(x, a, "full"), q)
    for m in ["mirror", "after", "int8"]:
        z = read(encode(x, a, m), q)

        def center(u):
            return u - u.mean(1, True)

        print(
            shift,
            m,
            float((z - y).norm() / y.norm()),
            float(center(z - y).norm() / center(y).norm()),
        )
