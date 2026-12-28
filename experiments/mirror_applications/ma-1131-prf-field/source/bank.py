from field import *

# Storage-only thought experiment using identical paid basis and independent slots.
s = np.stack([camera(i) for i in range(1, 4)])
a = camera(4)
mu, v, c = fit("view", s, a[anchor])
for count in range(1, 6):
    for name, blocks in [
        ("view", [mu, v, c]),
        ("interp", [a[anchor]]),
        ("oracle", [a]),
    ]:
        header = json.dumps(
            dict(
                method=name,
                count=count,
                grid=[5, 5],
                center=6,
                regularization=0.003,
                shapes=[b.shape for b in blocks],
            )
        ).encode()
        assert len(header) <= 256
        blob = (
            header.ljust(256)
            + b"".join(b.astype("<f4").tobytes() for b in blocks[:-1])
            + blocks[-1].astype("<f4").tobytes() * count
        )
        print(count, name, len(blob))
