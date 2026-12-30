import unittest, torch, bench


class Tests(unittest.TestCase):
    def test_state(self):
        x, h = torch.randn(2, 3, 4, 16)
        p = bench.init("mirror")
        torch.testing.assert_close(
            bench.update("mirror", p, x, h, 0), bench.update("mirror", p, x * 0, h, 2)
        )

    def test_tied(self):
        net = bench.block()
        x = torch.randn(4, 4, 16)
        torch.testing.assert_close(bench.roll(net, "tied", [], x)[1], net(net(x)))

    def test_reload(self):
        net = bench.block()
        p = bench.init("independent")
        n, m, z = bench.load(bench.pack(net, "independent", p))
        torch.testing.assert_close(z, p)
        torch.testing.assert_close(n.state_dict(), net.state_dict())
