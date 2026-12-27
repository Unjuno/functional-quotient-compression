"""One physical map for each paired Q/K role. No independent weights at deployment."""

from time import perf_counter
from unittest.mock import patch

import torch
from io83 import EO, REL, TAGS, WORK, load, save, upstream
from torch import nn
from torch.nn import functional as F


def moments(a, b):
    x = torch.cat([a, b], 1).double()
    return torch.stack([x.mean((0, 2, 3)), x.std((0, 2, 3)).clamp_min(1e-6)]).float()


def normalize(a, b, stats):
    m, s = stats[:, :, None, None]
    u = ((torch.cat([a, b], 1) - (m - 2 * s)) / (4 * s) * 255).clamp(
        0, 255
    ).byte().float() / 255
    return u[:, :2], u[:, 2:]


def fit(q, k, tag):
    q, k = q.double(), k.double()
    if tag == "native":
        return {"q": q.float(), "k": k.float()}
    w = (q + k) / 2
    extra = {}
    if tag == "gain":
        extra["gain"] = torch.stack(
            [(a * w).sum(1) / w.square().sum(1).clamp_min(1e-24) for a in (q, k)]
        )
    elif tag in ("view", "transpose", "private", "free"):
        a, b = [x.reshape(16, 48, 768) for x in [q, k]]
        u, _, vt = torch.linalg.svd(b @ a.mT)
        r = u @ vt
        basis = (a + r.mT @ b) / 2
        w = basis.flatten(0, 1)
        if tag == "free":
            r = (b @ basis.mT) @ torch.linalg.pinv(basis @ basis.mT, hermitian=True)
        extra["mix"] = r
    elif tag not in ("tie", "lowrank", "rank60"):
        raise ValueError(tag)
    if tag in ("lowrank", "private", "rank60"):
        rank = {"lowrank": 12, "private": 48, "rank60": 60}[tag]
        base = w if tag != "private" else (r @ basis).flatten(0, 1)
        for j, d in enumerate((q - w, k - base)):
            u, s, v = torch.linalg.svd(d, full_matrices=False)
            extra[f"left{j}"] = u[:, :rank] * s[:rank]
            extra[f"right{j}"] = v[:rank]
    return {name: x.float().contiguous() for name, x in {"w": w, **extra}.items()}


def realize(z, d, role, tag):
    if tag == "native":
        return F.linear(z, d["q" if role == 0 else "k"])
    out = F.linear(z, d["w"])
    if tag == "gain":
        out = out * d["gain"][role]
    if role == 1 and "mix" in d:
        mat = d["mix"].mT if tag == "transpose" else d["mix"]
        out = torch.einsum(
            "...hi,hoi->...ho", out.unflatten(-1, (16, 48)), mat
        ).flatten(-2)
    if "left0" in d:
        out = out + F.linear(F.linear(z, d[f"right{role}"]), d[f"left{role}"])
    return out


def weight(d, role, tag):
    if tag == "native":
        return d["q" if role == 0 else "k"]
    w = d["w"]
    if tag == "gain":
        w = w * d["gain"][role, :, None]
    if role and "mix" in d:
        r = d["mix"]
        if tag == "transpose":
            r = r.mT
        w = (r @ w.reshape(16, 48, 768)).reshape(768, 768)
    if "left0" in d:
        w = w + d[f"left{role}"] @ d[f"right{role}"]
    return w


class Role(nn.Module):
    def __init__(self, d, i, k):
        super().__init__()
        self.d = d
        self.i = i
        self.k = k

    def forward(self, x):
        return realize(x, self.d, self.i, self.k)


def layer(d, j):
    return {k.partition(".")[2]: t for k, t in d.items() if k.startswith(str(j) + ".")}


def install(net, bridge, tag):
    for j, (_, cross, _) in enumerate(net.cross_encoder.layers):
        d = layer(bridge, j)
        cross.to_q = Role(d, 0, tag)
        cross.to_k = Role(d, 1, tag)
    assert not any(
        ".1.to_q." in k or ".1.to_k." in k for k in net.cross_encoder.state_dict()
    )


def stems(net, a, b, stats):
    a, b = normalize(a, b, stats)
    x = net.s1_encoder(a, net.attn_bias)
    y = net.s2_encoder(b, net.attn_bias)
    return {
        "x": x,
        "y": y,
        "sar": net.GAP_FFN_s1(x.mean(1)),
        "opt": net.GAP_FFN_s2(y.mean(1)),
    }


def joint(net, st):
    return net.cross_encoder(st["x"], st["y"], net.attn_bias)


def construct(api, raw):
    # The release invokes torch.load five times. Use one digest-checked CPU state.
    with patch.object(torch, "load", return_value=raw):
        return api.PretrainedCROMA(
            pretrained_path=str(EO / REL["file"]),
            size="base",
            modality="both",
            image_resolution=64,
        ).eval()


def official(api):
    state = torch.load(
        EO / REL["file"], weights_only=True, map_location="cpu", mmap=True
    )
    return construct(api, state)


def export(stats, folder=WORK):
    api = upstream()
    net = official(api)
    state = net.state_dict()
    targets = []
    for j in range(6):
        targets.append(
            [state.pop(f"cross_encoder.layers.{j}.1.to_{k}.weight") for k in "qk"]
        )
    state["radiometry"] = stats
    common = save(
        folder / "common.st",
        state,
        {
            "arch": "CROMA_base",
            "image": 64,
            "patch": 8,
            "heads": 16,
            "radar": ["VV", "VH"],
            "optical_exclude": 10,
            "normalization": "clip2_uint8",
            "position": "2d_alibi",
            "mask": "repeat8",
        },
    )
    banks = {}
    reports = {}
    for tag in TAGS:
        t = perf_counter()
        data = {}
        errors = []
        for j, (q, k) in enumerate(targets):
            d = fit(q, k, tag)
            data.update({f"{j}.{name}": x for name, x in d.items()})
            u, v = [weight(d, i, tag) for i in range(2)]

            def diff(x, y):
                return float(torch.linalg.norm(x - y) / torch.linalg.norm(y))

            def bilinear(x, y):
                return x.reshape(16, 48, 768).mT @ y.reshape(16, 48, 768)

            errors.append(
                {
                    "q": diff(u, q),
                    "k": diff(v, k),
                    "bilinear": diff(bilinear(u, v), bilinear(q, k)),
                }
            )
        banks[tag] = save(folder / f"{tag}.st", data, {"tag": tag})
        reports[tag] = {"seconds": perf_counter() - t, "relative": errors}
    return common, banks, reports


def restore(common, folder=WORK):
    api = upstream()
    state, meta = load(common, folder)
    assert meta["arch"] == "CROMA_base" and meta["image"] == 64
    stats = state.pop("radiometry")
    # Build native modules directly. Never load original Q and K at inference.
    net = nn.Module()
    for name, n, c in [("s1", 6, 2), ("s2", 12, 12)]:
        setattr(net, name + "_encoder", api.ViT(dim=768, depth=n, in_channels=c))
        setattr(
            net,
            "GAP_FFN_" + name,
            nn.Sequential(
                nn.LayerNorm(768), nn.Linear(768, 3072), nn.GELU(), nn.Linear(3072, 768)
            ),
        )
    net.cross_encoder = api.BaseTransformerCrossAttn(dim=768, depth=6, num_heads=16)
    net.attn_bias = api.get_2dalibi(16, 64)
    for _, cross, _ in net.cross_encoder.layers:
        cross.to_q = nn.Identity()
        cross.to_k = nn.Identity()
    net.load_state_dict(state, strict=True)
    return net.eval(), stats


def verify_native(net, stats, a, b):
    api = upstream()
    model = official(api)
    x, y = normalize(a, b, stats)
    reference = model(SAR_images=x, optical_images=y)
    result = stems(net, a, b, stats)
    job = joint(net, result)
    values = {
        "SAR_encodings": result["x"],
        "optical_encodings": result["y"],
        "SAR_GAP": result["sar"],
        "optical_GAP": result["opt"],
        "joint_encodings": job,
        "joint_GAP": job.mean(1),
    }
    errors = {k: float((v - reference[k]).abs().max()) for k, v in values.items()}
    assert max(errors.values()) <= 2e-5, errors
    return errors
