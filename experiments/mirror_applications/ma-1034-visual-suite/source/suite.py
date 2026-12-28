import io, json, time, zipfile, hashlib, csv, sys
from pathlib import Path
import numpy as np, torch as t
from PIL import Image
from bridge import root, metric

norm = lambda x: t.nn.functional.normalize(x, dim=-1)


def rotate(x):
    a, b = x.chunk(2, -1)
    return t.cat([a + b, a - b], -1) * 2**-0.5


def pack(x, m):
    if m == "native":
        return x
    x = x.float()
    if m == "mirror":
        x = rotate(x)
    k = 127 if m == "int8" else 7
    s = x.abs().amax(-1, keepdim=True).clamp_min(1e-12) / k
    q = (x / s).round().to(t.int8)
    if k == 7:
        q = ((q[..., ::2] + 7) | ((q[..., 1::2] + 7) << 4)).byte()
    return s, q


def unpack(p, m):
    if m == "native":
        return p
    s, q = p
    if m != "int8":
        q = t.stack([q & 15, q >> 4], -1).flatten(-2).float() - 7
    x = s * q
    return rotate(x) if m == "mirror" else x


def save(obj):
    b = io.BytesIO()
    t.save(obj, b)
    return b.getvalue()


def classify(clip, i):
    import pyarrow.parquet as pq
    from transformers import CLIPTokenizer

    tok = CLIPTokenizer(str(root / "vocab.json"), str(root / "merges.txt"))
    names = "airplane automobile bird cat deer dog frog horse ship truck".split()
    text = norm(
        clip.get_text_features(
            **tok(
                ["a photo of a " + n + "." for n in names],
                padding=True,
                return_tensors="pt",
            )
        )
    )
    ds = pq.read_table(root / "cifar.parquet")
    y = np.array(ds["label"])
    rng = np.random.default_rng(1034)
    ids = np.stack([rng.permutation(np.where(y == j)[0]) for j in range(10)])
    idx = np.r_[ids[:5, :5].flatten(), ids[:, 5 + 20 * i : 25 + 20 * i].flatten()]
    ims = np.stack(
        [
            np.asarray(
                Image.open(io.BytesIO(ds["img"][int(j)].as_py()["bytes"]))
                .convert("RGB")
                .resize((224, 224), Image.Resampling.BICUBIC)
            )
            for j in idx
        ]
    )
    pixels = (
        t.tensor(ims).float() / 255 - t.tensor([0.48145466, 0.4578275, 0.40821073])
    ) / t.tensor([0.26862954, 0.26130258, 0.27577711])
    f = norm(
        t.cat(
            [
                clip.get_image_features(pixel_values=a)
                for a in pixels.permute(0, 3, 1, 2).split(16)
            ]
        )
    )
    text[:5] = norm(text[:5] + norm(f[:25].reshape(5, 5, -1).mean(1)))
    return text, f[25:], t.tensor(y[idx[25:]])


def video(name):
    d = root / name
    d.mkdir(exist_ok=True)
    with zipfile.ZipFile(root / "davis.zip") as z:
        pre = "DAVIS/Annotations/480p/" + name + "/"
        files = sorted(
            n for n in z.namelist() if n.startswith(pre) and n.endswith(".png")
        )
        masks = []
        for j, n in enumerate(sorted(set(files[::5] + files[-1:]))):
            (d / f"{j:05}.jpg").write_bytes(
                z.read(n.replace("Annotations", "JPEGImages").replace(".png", ".jpg"))
            )
            masks.append(np.array(Image.open(io.BytesIO(z.read(n)))) == 1)
    assert masks[0].any()
    return str(d), masks


def track(sam, d, masks, m):
    state = sam.init_state(d)
    sam.add_new_mask(state, 0, 0, t.tensor(masks[0]))
    scores = []
    archive = []
    for i, ids, logits in sam.propagate_in_video(state):
        out = state["output_dict_per_obj"][0][
            "non_cond_frame_outputs" if i else "cond_frame_outputs"
        ][i]
        x = out["maskmem_features"]
        p = pack(x.movedim(1, -1), m)
        archive.append(dict(out, maskmem_features=p))
        out["maskmem_features"] = unpack(p, m).movedim(-1, 1).to(x.dtype).contiguous()
        if i:
            scores.append(np.mean(metric(logits[0, 0].numpy() > 0, masks[i])))
    b = save((m, archive))
    mode, a = t.load(io.BytesIO(b), weights_only=True)
    assert mode == m and len(a) == len(masks)
    for x, y in zip(a, archive):
        assert t.equal(
            unpack(x["maskmem_features"], m), unpack(y["maskmem_features"], m)
        )
    return (
        len(b),
        float(np.mean(scores)),
        float(np.mean(scores[-(len(scores) // 3) :])),
        hashlib.sha256(b).hexdigest(),
    )


@t.inference_mode()
def run(stage):
    from transformers import CLIPConfig, CLIPModel
    from sam2.build_sam import build_sam2_video_predictor

    t.set_num_threads(2)
    clip = CLIPModel(CLIPConfig.from_json_file(str(root / "config.json")))
    missing, unexpected = clip.load_state_dict(
        t.load(root / "clip.bin", map_location="cpu", weights_only=True), strict=False
    )
    assert not missing and all("position_ids" in k for k in unexpected)
    clip.eval()
    sam = build_sam2_video_predictor(
        "configs/sam2.1/sam2.1_hiera_t.yaml",
        str(root / "sam.pt"),
        device="cpu",
        apply_postprocessing=False,
        hydra_overrides_extra=["++model.image_size=256"],
    )
    rows = []
    fixed = json.load(open("../ma-1032-bridge/runs/development.json"))[0]["fixed"]
    for i in [0] if stage == "development" else [1, 2, 3]:
        name = ["goat", "cows", "parkour", "soapbox"][i]
        start = time.perf_counter()
        text, f, y = classify(clip, i)
        d, masks = video(name)
        prep = time.perf_counter() - start
        for m in ["native", "int8", "int4", "mirror"]:
            start = time.perf_counter()
            blob = save((m, pack(text, m)))
            mode, p = t.load(io.BytesIO(blob), weights_only=True)
            correct = ((f @ norm(unpack(p, mode)).T).argmax(1) == y).float()
            a, b = [float(z.mean()) for z in correct.chunk(2)]
            ct = time.perf_counter() - start
            size, j, last, sha = track(sam, d, masks, m)
            rows.append(
                dict(
                    video=name,
                    mode=m,
                    base=a,
                    novel=b,
                    h=2 * a * b / (a + b),
                    jf=j,
                    last=last,
                    frames=len(masks),
                    images=225,
                    updates=0,
                    prep_s=prep,
                    class_s=ct,
                    wall_s=time.perf_counter() - start,
                    cls=len(blob),
                    archive=size,
                    fixed=fixed,
                    total=fixed + size + len(blob),
                    sha=sha,
                )
            )
            print(rows[-1], flush=True)
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    run(sys.argv[1])
