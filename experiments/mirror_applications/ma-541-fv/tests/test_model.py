import unittest, bench, torch


class Tests(unittest.TestCase):
    def test_order(self):
        p = torch.arange(16).repeat(8, 1)
        p[0] = (p[0] + 1) % 16
        p[1] = 15 - p[1]
        self.assertEqual(
            bench.replay(p, torch.tensor([[0, 1], [1, 0]]))[::16].tolist(), [14, 0]
        )

    def test_reload(self):
        for m in ["native", "time", "mirror"]:
            net = bench.Net(m)
            copy, s = bench.load(bench.pack(m, net, torch.tensor([[3, 2]])))
            torch.testing.assert_close(net.state_dict(), copy.state_dict())

    def test_bytes(self):
        s = torch.tensor([[0, 1]])

        def size(m):
            return len(bench.pack(m, bench.Net(m), s))

        self.assertEqual(size("native") - size("mirror"), 256)
