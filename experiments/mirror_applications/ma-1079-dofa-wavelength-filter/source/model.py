"""Frozen DOFA backbone and interchangeable, self-contained patch generators."""
from functools import partial
import math
import sys
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from timm.models.vision_transformer import Block

from common import CACHE, REF, BANDS, P, check, read, dump, wavelengths

for filename, sha in REF["sources"].items():
    check(CACHE / "upstream" / filename, sha)
sys.path.insert(0, str(CACHE / "upstream"))
from dofa_v1 import vit_base_patch16
from wave_dynamic_layer import FCResLayer, get_1d_sincos_pos_embed_from_grid_torch

WEIGHT = "weight_generator.fc_weight."
BIAS = "weight_generator.fc_bias."
D, S, H = 768, 256, 128


def teacher():
    checkpoint = torch.load(check(CACHE / REF["model_file"], REF["model_sha256"]),
                            map_location="cpu", weights_only=True)
    model = vit_base_patch16(num_classes=0)
    msg = model.load_state_dict(checkpoint, strict=False)
    assert sorted(msg.missing_keys) == ["fc_norm.bias", "fc_norm.weight"]
    assert set(msg.unexpected_keys) == {"mask_token", "norm.weight", "norm.bias",
                                        "projector.weight", "projector.bias"}
    return model.eval()


def resize(model):
    pos = model.pos_embed[:, 1:].transpose(1, 2).reshape(1, D, 14, 14)
    grid = F.interpolate(pos, size=(4, 4), mode="bicubic", align_corners=False)
    model.pos_embed = nn.Parameter(torch.cat(
        [model.pos_embed[:, :1], grid.flatten(2).transpose(1, 2)], 1), requires_grad=False)
    return model


def save_trunk(model, stats, classes, path):
    s = {k: v for k, v in model.state_dict().items() if not k.startswith("patch_embed.")}
    return dump(path, {**s, "radiometry": stats}, architecture="DOFA-ViT-B/16", depth=12,
                heads=12, dim=D, mlp_ratio=4, eps=1e-6, input_side=64, pooling="mean-patch",
                stride=16, padding=1, bands=BANDS, centers_nm=P["data"]["bands_nm"],
                preprocessing="subtract mean then divide by std", classes=classes,
                upstream_revision=REF["source_rev"], format_version=1)


class Trunk(nn.Module):
    def __init__(self, spec):
        super().__init__()
        norm = partial(nn.LayerNorm, eps=spec["eps"])
        self.cls_token = nn.Parameter(torch.zeros(1, 1, spec["dim"]))
        count = (spec["input_side"] // spec["stride"])**2
        self.pos_embed = nn.Parameter(torch.zeros(1, 1+count, spec["dim"]))
        self.blocks = nn.ModuleList([Block(spec["dim"], spec["heads"], spec["mlp_ratio"],
                                           qkv_bias=True, norm_layer=norm)
                                     for _ in range(spec["depth"])])
        self.fc_norm = norm(spec["dim"])

    def forward(self, x, w, b):
        x = tokens(x, w, b) + self.pos_embed[:, 1:]
        cls = self.cls_token + self.pos_embed[:, :1]
        x = torch.cat([cls.expand(len(x), -1, -1), x], 1)
        for block in self.blocks:
            x = block(x)
        return self.fc_norm(x[:, 1:].mean(1))


def load_trunk(path):
    state, meta = read(path)
    stats = state.pop("radiometry")
    m = Trunk(meta)
    m.load_state_dict(state, strict=True)
    return m.eval(), stats, meta


def tokens(x, w, b):
    # Preserve upstream tensor layout and channel order, including the one-pixel padding.
    f = w.reshape(-1, 16, 16, D).permute(3, 0, 1, 2)
    return F.conv2d(x, f, bias=b, stride=16, padding=1).flatten(2).transpose(1, 2)


class Context(nn.Module):
    """Exact native wavelength preprocessing, attention and bias. No dense weight decoder."""
    def __init__(self, state):
        super().__init__()
        self.fclayer = FCResLayer(H)
        g = self.weight_generator = nn.Module()
        g.weight_tokens = nn.Parameter(torch.zeros(128, H))
        g.bias_token = nn.Parameter(torch.zeros(1, H))
        layer = nn.TransformerEncoderLayer(d_model=H, nhead=4, activation="gelu",
                                           norm_first=False, batch_first=False, dropout=0.)
        g.transformer_encoder = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)
        g.fc_bias = nn.Linear(H, D)
        self.load_state_dict(state, strict=True)
        self.eval()

    def forward(self, nm):
        waves = torch.tensor(nm, dtype=torch.float32) / 1000
        x = self.fclayer(get_1d_sincos_pos_embed_from_grid_torch(H, waves*1000))
        g = self.weight_generator
        h = g.transformer_encoder(torch.cat([g.weight_tokens, x, g.bias_token]))
        return h[128:-1] + x, g.fc_bias(h[-1])*0.01


def split_native(stem):
    state = dict(stem.state_dict())
    proj = {k: state.pop(WEIGHT + k) for k in ("weight", "bias")}
    return state, proj


def pack(path, method, tensors, context=None, **metadata):
    data = dict(tensors)
    if context is not None:
        data.update({"context." + k: v for k, v in context.items()})
    return dump(path, data, method=method, scale=0.01, hidden=H, patch=[16, 16, D],
                dynamic_context=context is not None, coordinate_unit="nm",
                implementation="MA1079v1", **metadata)


def interpolation(nm, grid, basis):
    points = torch.tensor(nm).clamp(min=grid[0], max=grid[-1])
    right = torch.searchsorted(grid, points).clamp(1, len(grid)-1)
    left = right-1
    ratio = (points-grid[left])/(grid[right]-grid[left])
    return torch.lerp(basis[left], basis[right], ratio[:, None])


class Generator:
    def __init__(self, path):
        state, spec = read(path)
        self.spec, self.method = spec, spec["method"]
        self.ctx = None
        if spec["dynamic_context"]:
            sub = {k[8:]: state.pop(k) for k in list(state) if k.startswith("context.")}
            self.ctx = Context(sub)
        self.s = state

    def __call__(self, nm):
        s, name = self.s, self.method
        if name == "compiled":
            for key, config in self.spec["catalog"].items():
                if list(nm) == config:
                    return s[key+".w"], s[key+".b"]
            raise ValueError("unsupported sensor list")
        if name == "constant":
            return s["atom"].expand(len(nm), -1).contiguous(), s["bias"]
        if name == "linear_nm":
            return interpolation(nm, s["nm"], s["atom"]), s["bias"]
        h, bias = self.ctx(nm)
        if name == "native":
            return F.linear(h, s["weight"], s["bias"])*self.spec["scale"], bias
        code = F.linear(h, s["code"], s["offset"])
        rank = len(s["atom"])
        w = code[:, :rank] @ s["atom"]
        if name in ("mirror", "ls_map"):
            # Right multiplication in [band, spatial, output] order, Q B per spatial site.
            second = (code[:, rank:] @ s["atom"]).reshape(-1, D)
            w = w + (second @ s["map"].T).reshape(len(nm), -1)
        if name == "private":
            match = torch.tensor(nm)[:, None] == s["nm"][None, :]
            w = w + match.float() @ s["delta"]
        return w, bias


def parity(official, trunk, native, x, nm):
    waves = [v / 1000 for v in nm]
    w, b = native(nm)
    ref = official.patch_embed(x, torch.tensor(waves))[0]
    a, y = tokens(x, w, b), trunk(x, w, b)
    z = official.forward_features(x, waves)
    torch.testing.assert_close(a, ref, atol=3e-5, rtol=1e-5)
    torch.testing.assert_close(y, z, atol=3e-5, rtol=1e-5)
    return {"patch_max": float((a-ref).abs().max()), "pooled_max": float((y-z).abs().max())}


def features(trunk, data, kernel, batch=48):
    start = perf_counter()
    rows = []
    for i, block in enumerate(data.split(batch)):
        rows.append(trunk(block, *kernel))
        if (i + 1) % 10 == 0:
            print(f" {len(rows)*batch} images in {perf_counter()-start:.1f}s", flush=True)
    return torch.cat(rows).contiguous(), perf_counter()-start
