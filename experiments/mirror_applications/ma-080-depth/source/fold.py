"""Supplementary execution diagnostic, independent of training and decision."""

from depth import *

t.manual_seed(80090)
p = init("mirror")
p[1].uniform_(-1, 1)
m, p = unpack(pack("mirror", p))
a = p[1][0]
r = t.block_diag(*[t.tensor([[b.cos(), b.sin()], [-b.sin(), b.cos()]]) for b in a])
w = p[0][0]
z = [t.stack([w, r @ w @ r.T])]
x = t.randn(512, 16)
y = run(m, p, x)
u = run("cycle2", z, x)
t.testing.assert_close(y, u, atol=1e-5, rtol=1e-5)
out = dict(
    error=float((y - u).abs().max()),
    stored=len(pack(m, p)),
    expanded=len(pack("cycle2", z)),
)
for name, params in [(m, p), ("cycle2", z)]:
    start = time.perf_counter()
    for _ in range(100):
        run(name, params, x)
    out[name] = (time.perf_counter() - start) / 100
print(json.dumps(out, indent=2))
