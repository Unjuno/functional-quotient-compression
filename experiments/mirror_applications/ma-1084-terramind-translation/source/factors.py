import torch

methods = (
    "native mean shared96 shared97 diagonal independent block view transpose".split()
)


def eig(x, r=96):
    return torch.linalg.eigh(x)[1][:, -r:]


def solve(tables):
    a, b = [t.double() for t in tables]
    x, y = a.T @ a, b.T @ b
    I = torch.eye(192, dtype=x.dtype)
    result = {"native": dict(a=a, b=b), "mean": dict(avg=(a + b) / 2)}
    for k in methods[2:-1]:
        q = I
        r = 97 if k == "shared97" else 96
        if k == "independent":
            u, v = eig(x), eig(y)
            result[k] = dict(c=a @ u, d=b @ v, u=u, v=v)
            continue

        def fit(q, r=r):
            # q maps physical coordinates to the second sensor
            u = eig(x + q @ y @ q.T, r)
            return u, a @ u, b @ torch.linalg.pinv(u.T @ q)

        if k in ("diagonal", "block", "view"):
            for _ in range(8):
                u, c, d = fit(q)
                z = d @ u.T
                w = 1 if k == "diagonal" else 16
                blocks = []
                for j in range(0, 192, w):
                    lft = z[:, j : j + w]
                    rhs = b[:, j : j + w]
                    if k == "view":
                        L, _, R = torch.linalg.svd(lft.T @ rhs)
                        blocks.append(L @ R)
                    else:
                        blocks.append(
                            torch.linalg.lstsq(lft, rhs, driver="gelsd").solution
                        )
                q = torch.block_diag(*blocks)
        u, c, d = fit(q)
        result[k] = dict(c=c, d=d, u=u)
        if k in ("diagonal", "block", "view"):
            result[k]["blocks"] = torch.stack(blocks)
    result["transpose"] = result["view"]
    return {
        k: {n: t.float().contiguous() for n, t in v.items()} for k, v in result.items()
    }


def recover(k, f):
    if k == "native":
        return f["a"], f["b"]
    if k == "mean":
        return (f["avg"],) * 2
    v = f.get("v", f["u"]).T
    if "blocks" in f:
        q = torch.block_diag(*f["blocks"])
        v = v @ (q.T if k == "transpose" else q)
    return f["c"] @ f["u"].T, f["d"] @ v
