import torch
from factors import methods, recover, solve


def test_blocks():
    torch.manual_seed(41)
    a, b = torch.randn(2, 240, 192)
    fs = solve([a, b])
    assert list(fs) == methods
    for m in methods:
        u, v = recover(m, fs[m])
        assert u.shape == v.shape == a.shape
        assert torch.isfinite(v).all()
    q = fs["view"]["blocks"]
    torch.testing.assert_close(q @ q.mT, torch.eye(16).expand_as(q))
    assert torch.equal(
        recover("view", fs["view"])[0], recover("transpose", fs["transpose"])[0]
    )

    def cost(m):
        u, v = recover(m, fs[m])
        return (a - u).square().sum() + (b - v).square().sum()

    assert cost("independent") <= cost("view") <= cost("shared96")
    assert cost("native") == 0
