from train import t, metric, rotate, project

for seed in [200011, 200012, 200013]:
    t.manual_seed(seed)
    b = t.randn(32, 32) / 32**0.5
    scales = t.exp(t.randn(4, 1, 32) * 0.5)
    x = t.randn(4, 6912, 32) * scales
    angles = t.rand(4, 1, 16) * 2 - 1
    errors = []
    for j in range(4):
        z = x[j, :64]
        p = t.zeros(16)
        g = project(b, p, z, z @ rotate(b, angles[j, 0]))
        errors.append(float((g / metric(b, z) - (p - angles[j, 0]).sin()).abs().max()))
    print(seed, max(errors))
