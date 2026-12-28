from conditional import *

for seed in [77701, 77702, 77703]:
    x = t.load(ROOT / f"{seed}.pt", weights_only=True)[0].flatten(0, 1)
    for m in ("raw", "mirror"):
        t.manual_seed(seed)
        p = fit(m, t.load(ROOT / "1.pt", weights_only=True))
        assert any(
            r["sha256"] == hashlib.sha256(pack(m, p)).hexdigest()
            for r in json.load(open("runs/fresh.json"))
        )
        a, b = (x if m == "raw" else x - p[0].mean(0)).chunk(2, -1)
        h = (a @ p[3]).tanh()
        j = ((b + h @ p[4]) @ p[5]).tanh()
        print(seed, m, float((t.cat([h, j], -1).abs() > 0.999).float().mean()))
