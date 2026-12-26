"""A paid factor m(sensor, wavelength) acting before the patch bias."""

from itertools import combinations
import math
from time import perf_counter

from settings import DEST, P, SENSORS, check, dump, read
from factors import fit_coeff, right_atoms
from model import D, S, H, Generator, Trunk, parity, split_native, teacher, tokens

import torch
from torch.nn import functional as F


def nm_for(sensor, context, bank=SENSORS):
    spec = bank[sensor]
    return [spec["nm"][i] for i in spec[context]]


def calibration_lists():
    rows = []
    for sensor in SENSORS:
        nm = nm_for(sensor, "fit")
        for n in range(1, len(nm) + 1):
            rows.extend(list(combo) for combo in combinations(nm, n))
        rows.extend([nm] * 8)
    return rows


def compress(gen):
    known = calibration_lists()
    h = torch.cat([gen.ctx(w)[0] for w in known]).double()
    hidden = torch.cat([h, h.new_ones(len(h), 1)], 1)
    mat = torch.cat([gen.s["weight"], gen.s["bias"][:, None]], 1).T.double() * 0.01
    atoms, singular = right_atoms(hidden, mat, 8)
    s = fit_coeff(mat, atoms)
    a = s["atom"].double().reshape(8, S, D)
    s["atom"] = (a - a.mean(1, keepdim=True)).flatten(1).float()
    means = mat.view(len(mat), S, D).mean(1).T
    s.update(mean=means[:, :-1].float(), intercept=means[:, -1].float())
    return s, dict(
        calibration_lists=known,
        rows=len(h),
        energy=float(singular[:8].square().sum() / singular.square().sum()),
    )


def wrap(t):
    return torch.atan2(t.sin(), t.cos())


def rotate(a, theta):
    p = a.reshape(len(a), -1, theta.shape[-1], 2)
    x, y = p.unbind(-1)
    c, s = theta.cos()[:, None, :], theta.sin()[:, None, :]
    return torch.stack([c * x - s * y, s * x + c * y], -1).reshape_as(a)


def interpolate(x, t):
    return torch.lerp(x[0], x[1], t.view(len(t), *([1] * (x.ndim - 1))))


def transform(w, style, state, sensor, nm, sign, anchor):
    t = (w.new_tensor(nm) - anchor[0]) / (anchor[-1] - anchor[0])
    if style in ("mirror", "reverse", "stationary"):
        if style == "stationary":
            angle = state["mid"].expand(len(nm), -1)
        else:
            a, b = state["angle"].unbind(0)
            angle = a + t[:, None] * wrap(b - a)
        return rotate(w, sign * (-1 if style == "reverse" else 1) * angle * 0.5)
    if style == "gate":
        gain = (sign * interpolate(state["log_gain"], t)).exp()
        return (w.reshape(len(w), S, D) * gain[:, None, :]).reshape_as(w)
    if style == "free":
        mat = interpolate(state["linear_" + sensor], t)
        return torch.einsum("bspi,bpij->bspj", w.reshape(len(w), S, D // 2, 2), mat).reshape_as(w)
    raise ValueError(style)


def alignment(l, s):
    """Fit rotations from L to S and full linear maps toward the two-way mean."""
    assert l.shape == s.shape and l.ndim == 3 and l.shape[0] == 2
    x, y = l.double(), s.double()
    u = x.view(2, len(l[0]), -1, 2).transpose(1, 2)
    v = y.view_as(x).reshape(2, len(l[0]), -1, 2).transpose(1, 2)
    dot = (u * v).sum((-2, -1))
    cross = (u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]).sum(-1)
    angle = torch.atan2(cross, dot)
    mid = wrap(angle[0] + wrap(angle[1] - angle[0]) * 0.5)
    gain = 0.25 * (
        y.square().mean(1).clamp_min(1e-14).log() - x.square().mean(1).clamp_min(1e-14).log()
    )
    target = (u + v) * 0.5

    def least(src):
        gram = src.mT @ src
        scale = gram.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-14)
        reg = 0.01 * scale[..., None, None] * torch.eye(2, dtype=gram.dtype)
        return torch.linalg.solve(gram + reg, src.mT @ target + reg).float()

    return dict(
        angle=angle.float(),
        mid=mid.float(),
        log_gain=gain.clamp(-math.log(2), math.log(2)).float(),
        linear_L=least(u),
        linear_S=least(v),
    )


def load_trunk(path):
    data, meta = read(path)
    stats = data.pop("radiometry")
    trunk = Trunk(meta)
    trunk.load_state_dict(data, strict=True)
    return trunk.eval(), stats, meta


def encode(trunk, x, kernel):
    t = tokens(x, *kernel) + trunk.pos_embed[:, 1:]
    cls = trunk.cls_token + trunk.pos_embed[:, :1]
    h = torch.cat([cls.expand(len(x), -1, -1), t], 1)
    for block in trunk.blocks:
        h = block(h)
    return trunk.fc_norm(h[:, 1:])


def packgen(path, tag, params, ctx=None, **extra):
    values = dict(params)
    if ctx is not None:
        values.update({"context." + k: v for k, v in ctx.items()})
    return dump(
        path,
        values,
        method=tag,
        scale=0.01,
        hidden=H,
        patch=[16, 16, D],
        dynamic_context=ctx is not None,
        implementation="MA1080v1",
        **extra,
    )


class Stem(Generator):
    def __init__(self, path, layout, reverse=False):
        super().__init__(path)
        self.layout = layout
        if reverse:
            assert self.method == "mirror"
            self.method = "reverse"

    def __call__(self, sensor, context):
        nm = nm_for(sensor, context, self.layout)
        tag, s = self.method, self.s
        sign = 1 if sensor == "L" else -1
        if tag == "compiled":
            if nm != self.spec["catalog"][sensor]:
                raise ValueError("compiled sensor spectrum outside paid catalog")
            return s[sensor + ".w"], s[sensor + ".b"]
        h, b = self.ctx(nm)
        if tag in ("native", "native_sensor"):
            w = F.linear(h, s["weight"], s["bias"]) * self.spec["scale"]
        else:
            code = F.linear(h, s["code"], s["offset"])
            mean = F.linear(h, s["mean"], s["intercept"])
            w = ((code @ s["atom"]).view(-1, S, D) + mean[:, None, :]).flatten(1)
        if tag in ("native_sensor", "embedding"):
            b = b + sign * s["shift"]
        if tag in ("mirror", "stationary", "free", "gate", "reverse"):
            w = transform(w, tag, s, sensor, nm, sign, self.layout[sensor]["nm"])
        return w, b


def sensor_stats(gen, x, anchors):
    av, points = {}, {}
    for sensor, images in x.items():
        w, b = gen(sensor, "fit")
        z = tokens(images, w, b)
        av[sensor] = z.double().mean((0, 1))
        if anchors:
            points[sensor] = torch.stack(
                [tokens(images[:, i : i + 1], w[i : i + 1], None).flatten(0, 1) for i in [0, 2]]
            )
    stats = {"shift": (0.5 * (av["S"] - av["L"])).float()}
    if anchors:
        stats.update(alignment(points["L"], points["S"]))
    return stats


def make_trunk(official, size):
    data = {k: v for k, v in official.state_dict().items() if not k.startswith("patch_embed.")}
    if size != 224:
        pos = data["pos_embed"]
        grid = pos[:, 1:].transpose(1, 2).reshape(1, D, 14, 14)
        z = F.interpolate(grid, size=(size // 16, size // 16), mode="bicubic", align_corners=False)
        data["pos_embed"] = torch.cat([pos[:, :1], z.flatten(2).transpose(1, 2)], 1)
        official.pos_embed = torch.nn.Parameter(data["pos_embed"], requires_grad=False)
    spec = dict(dim=D, input_side=size, stride=16, padding=1, depth=12, heads=12, mlp_ratio=4, eps=1e-6)
    model = Trunk(spec)
    model.load_state_dict(data, strict=True)
    return model.eval(), spec, data


def generators(payload, dest):
    layout = read(check(dest / payload["trunk"]["file"], payload["trunk"]["sha256"]))[1]["sensors"]
    models = {}
    for tag, row in payload["gens"].items():
        if tag == "independent":
            models[tag] = models["native"]
        else:
            path = check(dest / row["file"], row["sha256"])
            assert path.stat().st_size == row["bytes"]
            models[tag] = Stem(path, layout, reverse=(tag == "reverse"))
    return models


@torch.inference_mode()
def build(x, stats, dest=DEST):
    start = perf_counter()
    official = teacher()
    ctx, params = split_native(official.patch_embed)
    gen = {"native": packgen(dest / "native.st", "native", params, ctx)}
    native = Generator(dest / "native.st")
    rng = torch.Generator().manual_seed(108010)
    orig = make_trunk(official, 224)[0]
    parity_checks = {
        "grid224": parity(
            official, orig, native, torch.randn(2, 3, 224, 224, generator=rng), nm_for("L", "fit")
        )
    }
    del orig
    trunk, spec, data = make_trunk(official, 128)
    tr = dump(
        dest / "trunk.st",
        {**data, "radiometry": stats},
        **spec,
        sensors=SENSORS,
        roles=P["data"]["roles"],
        labels=P["data"]["classes"],
        architecture="DOFA-ViT-B/16",
        input="reflectance times 10000 digital units",
        normalization="Divide DN by 10000, center and divide by train role sd",
        resize="central 128 from 192 or central 384 from 576 with 3x3 mean",
        readout="per-token fc_norm, affine, repeat 48x48",
        sensor_sign={"L": 1, "S": -1},
    )
    del trunk, data
    trunk, saved_stats, meta = load_trunk(dest / "trunk.st")
    assert torch.equal(stats, saved_stats)
    for sensor in x:
        nm = nm_for(sensor, "fit")
        parity_checks[sensor] = parity(official, trunk, native, x[sensor][:3], nm)
    print("native parity", parity_checks, flush=True)
    del official, trunk
    native_wall = perf_counter() - start
    start = perf_counter()
    compressed, fit = compress(native)
    gen["rank8"] = packgen(dest / "rank8.st", "rank8", compressed, ctx, rank=8)
    projection_wall = perf_counter() - start
    start = perf_counter()
    native_offset = sensor_stats(Stem(dest / "native.st", meta["sensors"]), x, False)
    gen["native_sensor"] = packgen(
        dest / "native_sensor.st", "native_sensor", {**params, **native_offset}, ctx
    )
    offset_wall = perf_counter() - start
    start = perf_counter()
    values = sensor_stats(Stem(dest / "rank8.st", meta["sensors"]), x, True)
    fit.update(
        angles_rms=values["angle"].square().mean(1).sqrt().tolist(),
        angle_change_rms=float(wrap(values["angle"][1] - values["angle"][0]).square().mean().sqrt()),
        diagonal_log_rms=values["log_gain"].square().mean(1).sqrt().tolist(),
        patch_pairs=len(x["L"]) * 64,
    )
    fit_wall = perf_counter() - start
    start = perf_counter()
    for tag, keys in dict(
        embedding=["shift"],
        gate=["log_gain"],
        stationary=["mid"],
        mirror=["angle"],
        free=["linear_L", "linear_S"],
    ).items():
        state = {**compressed, **{k: values[k] for k in keys}}
        gen[tag] = packgen(dest / (tag + ".st"), tag, state, ctx, rank=8)
    gen["reverse"] = gen["mirror"]
    gen["independent"] = gen["native"]
    compile_start = perf_counter()
    catalog = {k: nm_for(k, "test") for k in SENSORS}
    compiled = {}
    for k, nm in catalog.items():
        compiled[k + ".w"], compiled[k + ".b"] = native(nm)
    gen["compiled"] = packgen(dest / "compiled.st", "compiled", compiled, catalog=catalog)
    assert set(gen) == set(P["controls"])
    return dict(
        trunk=tr,
        gens=gen,
        parity=parity_checks,
        fit=fit,
        wall=dict(
            native_s=native_wall,
            compression_s=projection_wall,
            offset_s=offset_wall,
            factor_fit_s=fit_wall,
            export_s=compile_start - start,
            compiled_export_s=perf_counter() - compile_start,
        ),
    )
