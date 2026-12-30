"""Post hoc original-value diagnostic. Does not change the gate."""

from bench import *


def diagnostic(seed):
    torch.manual_seed(seed)
    q = torch.linalg.qr(rand(32, 4)).Q.T
    rand(32, 4)
    k = torch.nn.functional.normalize(rand(1024, 16, 32), dim=-1)
    a = rand(1280, 16, 4) @ q
    b = rand(1280, 16, 32)
    for kind, v in [("aligned", a), ("stress", b)]:
        for n in [32, 1024]:
            h = update(torch.zeros(16, 32, 32), k[:n], v[:n])
            t = v[:32].transpose(0, 1)
            yield [
                seed,
                kind,
                n,
                float((k[:32].transpose(0, 1) @ h - t).norm() / t.norm()),
            ]


rows = [
    r
    for s in json.load(open("PROTOCOL.json"))["fresh"]["worlds_or_seeds"]
    for r in diagnostic(s)
]
Path("runs/recall.json").write_text(json.dumps(rows, indent=2))
print(rows)
