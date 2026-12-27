import numpy as np
import torch
from shared82 import GROUPS, TAGS, WORK, D, load, save, upstream
from torch.nn import functional as F


def flat(x):
    return x.transpose(1, 3).reshape(-1, 4)


def kernel(x):
    return x.reshape(768, 8, 8, 4).transpose(1, 3).contiguous()


def encode(w, tag):
    a, b = [flat(x.double()) for x in w]
    if tag in ["native", "heads16", "no_group"]:
        return {"weights": w}
    mid = (a + b) / 2
    d = {}
    if tag in ("view", "reverse"):
        u, _, v = torch.linalg.svd(a.T @ b)
        q = u @ v
        mid = (a + b @ q.T) / 2
        d["q"] = q
    elif tag == "free":
        d["maps"] = torch.stack(
            [torch.linalg.solve(mid.T @ mid, mid.T @ x) for x in (a, b)]
        )
    elif tag == "diagonal":
        d["gain"] = torch.stack(
            [(mid * x).sum(0) / mid.square().sum(0) for x in (a, b)]
        )
    elif tag == "wavelength":
        fits = []
        for g, x in enumerate((a, b)):
            z = embedding(g, torch.float64)
            fits.append(
                torch.linalg.solve(
                    z.T @ (mid.square().sum(0)[:, None] * z), z.T @ (mid * x).sum(0)
                )
            )
        d["coeff"] = torch.stack(fits)
    elif tag == "lowrank":
        u, s, v = torch.linalg.svd(kernel(a - mid).flatten(1), full_matrices=False)
        # Residual 1 is exactly the negative of residual 0. Store both factors independently.
        d["u"] = torch.stack([u[:, 0] * s[0], -u[:, 0] * s[0]])
        d["v"] = v[0].repeat(2, 1)
    else:
        assert tag == "tie"
    d["shared"] = kernel(mid)
    return {k: v.float() for k, v in d.items()}


def embedding(g, dtype):
    z = torch.tensor([D["nm"][i] for i in GROUPS[g]], dtype=dtype)
    return torch.stack([torch.ones_like(z), (z - 800) / 500], 1)


def matrix(d, tag, g):
    if tag == "diagonal":
        return torch.diag(d["gain"][g])
    if tag == "wavelength":
        return torch.diag(embedding(g, torch.float32) @ d["coeff"][g])
    if tag == "free":
        return d["maps"][g]
    if g == 1 and tag in ("view", "reverse"):
        return d["q"] if tag == "view" else d["q"].T
    return None


def effective(d, tag, g):
    if g == 2:
        return d["swir"]
    if "weights" in d:
        return d["weights"][g]
    w = d["shared"]
    mat = matrix(d, tag, g)
    if mat is not None:
        w = kernel(flat(w) @ mat)
    if tag == "lowrank":
        w = w + torch.outer(d["u"][g], d["v"][g]).reshape_as(w)
    return w


def project(x, d, tag):
    result = []
    for g, ids in enumerate(GROUPS):
        t = x[:, ids]
        if g == 2:
            w = d["swir"]
        elif "weights" in d:
            w = d["weights"][g]
        else:
            w = d["shared"]
            mat = matrix(d, tag, g)
            if mat is not None:
                if tag in ("wavelength", "diagonal"):
                    t = t * mat.diagonal()[None, :, None, None]
                else:
                    t = F.conv2d(t, mat[:, :, None, None])
        z = F.conv2d(t, w, d["bias"][g], stride=8)
        if g < 2 and tag == "lowrank":
            z = z + d["u"][g][None, :, None, None] * F.conv2d(
                t, d["v"][g].reshape(1, 4, 8, 8), stride=8
            )
        result.append(z.flatten(2).transpose(1, 2))
    return torch.stack(result, 1)


def prepare(raw, stats):
    u = raw.float()[:, D["bands"]].double()
    mu, sd = stats[:, :, None, None]
    x = ((u - (mu - 2 * sd)) / (4 * sd) * 255).clamp(0, 255).byte().float() / 255
    return F.interpolate(
        x, size=96, mode="bicubic", align_corners=False, antialias=True
    ).clamp(0, 1)


def export(classes, folder=WORK):
    state = upstream()
    import ast

    from shared82 import CACHE

    src = ast.parse((CACHE / "satmae/util/datasets.py").read_text())
    cls = next(
        t
        for t in src.body
        if isinstance(t, ast.ClassDef) and t.name == "SentinelIndividualImageDataset"
    )
    stats = torch.tensor(
        [
            ast.literal_eval(
                next(
                    t.value
                    for t in cls.body
                    if isinstance(t, ast.Assign) and t.targets[0].id == name
                )
            )
            for name in ["mean", "std"]
        ],
        dtype=torch.float64,
    )[:, [1, 2, 3, 4, 5, 6, 7, 8, 11, 12]]
    trunk = {
        k: v
        for k, v in state.items()
        if k.startswith(("blocks.", "norm.", "pos_embed", "cls_token", "channel_embed"))
    }
    trunk["stats"] = stats
    common = save(
        folder / "trunk.st",
        trunk,
        {
            "arch": "SatMAE-B/8",
            "depth": 12,
            "dim": 768,
            "heads": 12,
            "eps": 1e-6,
            "side": 96,
            "classes": classes,
            "bands": D["bands"],
            "groups": GROUPS,
            "norm": "clip2_uint8_bicubic",
            "pool": "patch_mean",
        },
    )
    w = torch.stack([state[f"patch_embed.{i}.proj.weight"] for i in range(2)])
    bias = torch.stack([state[f"patch_embed.{i}.proj.bias"] for i in range(3)])
    patches = {}
    for tag in TAGS:
        d = encode(w, tag)
        d.update(swir=state["patch_embed.2.proj.weight"], bias=bias)
        meta = {"method": tag, "heads": 16 if tag == "heads16" else 12}
        if tag == "wavelength":
            meta.update(nm=D["nm"], center=800, scale=500)
        patches[tag] = save(folder / (tag + ".st"), d, meta)
    return common, patches


class Encoder:
    def __init__(self, rec, folder=WORK):
        from functools import partial

        from timm.models.vision_transformer import Block

        state, meta = load(rec, folder)
        assert meta["bands"] == D["bands"] and meta["groups"] == GROUPS
        self.stats = state.pop("stats")
        self.pos = state.pop("pos_embed")[:, 1:]
        self.channel = state.pop("channel_embed")
        self.cls = state.pop("cls_token")
        self.blocks = torch.nn.Sequential(
            *[
                Block(
                    768,
                    12,
                    qkv_bias=True,
                    norm_layer=partial(torch.nn.LayerNorm, eps=1e-6),
                )
                for _ in range(12)
            ]
        ).eval()
        self.norm = torch.nn.LayerNorm(768, eps=1e-6)
        self.blocks.load_state_dict(
            {k[7:]: v for k, v in state.items() if k.startswith("blocks.")}
        )
        self.norm.load_state_dict(
            {k[5:]: v for k, v in state.items() if k.startswith("norm.")}
        )
        self.pos = torch.cat(
            (
                self.pos[:, None].expand(-1, 3, -1, -1),
                self.channel[:, :, None].expand(-1, -1, 144, -1),
            ),
            3,
        )

    def run(self, z, tag):
        h = 16 if tag == "heads16" else 12
        for block in self.blocks:
            a = block.attn
            a.num_heads = h
            a.head_dim = 768 // h
            a.scale = a.head_dim**-0.5
        pos = self.pos
        if tag == "no_group":
            pos = pos.clone()
            pos[..., 512:] = 0
        x = (z + pos).flatten(1, 2)
        x = torch.cat((self.cls.expand(len(z), -1, -1), x), 1)
        return self.norm(self.blocks(x))[:, 1:].mean(1)


def parity(x, enc, d, tag):
    state = upstream()
    from functools import partial
    from unittest.mock import patch

    import models_mae_group_channels as official

    def block(*args, qk_scale=None, **kwargs):
        from timm.models.vision_transformer import Block

        assert qk_scale is None
        return Block(*args, **kwargs)

    h = 16 if tag == "heads16" else 12
    with (
        patch.object(official, "Block", block),
        patch.object(np, "float", float, create=True),
    ):
        model = official.MaskedAutoencoderGroupChannelViT(
            img_size=96,
            patch_size=8,
            embed_dim=768,
            depth=12,
            num_heads=h,
            norm_layer=partial(torch.nn.LayerNorm, eps=1e-6),
        ).eval()
    model.load_state_dict(state, strict=True)
    torch.manual_seed(108204)
    ref = model.forward_encoder(x, 0.0)[0][:, 1:].mean(1)
    ours = enc.run(project(x, d, tag), tag)
    delta = float((ref - ours).abs().max())
    assert delta < 2e-4, delta
    return delta
