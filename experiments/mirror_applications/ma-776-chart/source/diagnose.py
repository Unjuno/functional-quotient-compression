from chart import *

root = Path("/dev/shm/ma776")
for seed in [77601, 77602, 77603]:
    x = t.load(root / f"{seed}.pt", weights_only=True)[0]
    for m in ["independent", "mirror"]:
        t.manual_seed(seed)
        p = fit(m, t.load(root / "1.pt", weights_only=True))
        z = predict(m, p, x) - x
        a, b = x.chunk(2, -1)
        l, r, s, v = p[1:]
        h = (a @ l).tanh()
        j = ((b + h @ r) @ s).tanh()
        print(
            seed,
            m,
            hashlib.sha256(pack(m, p)).hexdigest(),
            float((t.cat([h, j], -1).abs() > 0.999).float().mean()),
            float(t.linalg.norm(z - z.mean(1, keepdim=True)) / t.linalg.norm(z)),
        )
