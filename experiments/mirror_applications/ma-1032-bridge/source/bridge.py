import torch as t, numpy as np, json, sys, time, csv, hashlib, subprocess, io
from pathlib import Path
from PIL import Image
from scipy.ndimage import binary_erosion, binary_dilation

root = Path("/dev/shm/vision")
modes = ["native", "zero", "mean", "dense", "rank2", "mirror"]


def fit(m, x, y):
    a = x.mean(0)
    b = y.mean(0)
    u = x - a
    w = u.T @ np.linalg.solve(u @ u.T + 0.1 * np.eye(len(x)), y - b)
    if m in ["native", "zero", "mean"]:
        p = [w[:, -4:], (b - a @ w)[-4:]]
        if m == "mean":
            p.append(b[:-4])
    elif m == "dense":
        p = [w, b - a @ w]
    else:
        k = 2 if m == "rank2" else 8
        l, s, r = np.linalg.svd(w, full_matrices=False)
        p = [a, l[:, :k] * s[:k], r[:k], b]
    return json.dumps([m, [list(v.shape) for v in p]]).encode().ljust(128) + b"".join(
        v.astype("<f4").tobytes() for v in p
    )


def predict(blob, x, ptr):
    m, sh = json.loads(blob[:128])
    i = 128
    p = []
    for d in sh:
        v = np.frombuffer(blob, "<f4", int(np.prod(d)), i).reshape(d)
        i += v.nbytes
        p.append(v)
    assert i == len(blob)
    if len(p) == 4:
        z = (x - p[0]) @ p[1] @ p[2] + p[3]
    else:
        z = x @ p[0] + p[1]
    q = {"native": ptr, "zero": np.zeros_like(ptr), "mean": np.tile(p[-1], (4, 1))}.get(
        m, z[:, :-4]
    )
    return q, z[:, -4:].argmax(1)


def metric(a, b):
    j = (a & b).sum() / max(1, (a | b).sum())
    x = a ^ binary_erosion(a)
    y = b ^ binary_erosion(b)
    r = (y & binary_dilation(x, iterations=2)).sum() / max(1, y.sum())
    p = (x & binary_dilation(y, iterations=2)).sum() / max(1, x.sum())
    return j, 2 * r * p / max(1e-10, r + p)


def prep(i, sam, clip):
    folder = Path("runs/worlds") / str(i)
    subprocess.run(
        [
            sys.executable,
            "source/generate_video.py",
            "--world",
            str(i),
            "--seed",
            str(i),
            "--phase",
            "dev" if i <= 103207 else "audit",
        ],
        check=True,
    )
    masks = np.stack(
        [np.load(folder / f"masks/{j:05}.npz")["masks"].astype(bool) for j in range(6)]
    )
    state = sam.init_state(str(folder / "frames"))
    im = np.array(Image.open(folder / "frames/00000.jpg"))
    crops = []
    for j, a in enumerate(masks[0]):
        sam.add_new_mask(state, 0, j, t.tensor(a))
        y, x = np.where(a)
        crop = np.where(a[:, :, None], im, 127)[
            y.min() - 4 : y.max() + 5, x.min() - 4 : x.max() + 5
        ]
        crops.append(
            np.array(Image.fromarray(crop).resize((224, 224), Image.Resampling.BICUBIC))
        )
    pixel = (
        t.tensor(np.stack(crops)).float() / 255
        - t.tensor([0.48145466, 0.4578275, 0.40821073])
    ) / t.tensor([0.26862954, 0.26130258, 0.27577711])
    x = t.nn.functional.normalize(
        clip.get_image_features(pixel_values=pixel.permute(0, 3, 1, 2)), dim=-1
    ).numpy()
    sam.propagate_in_video_preflight(state)
    outputs = [
        state["output_dict_per_obj"][j]["cond_frame_outputs"][0] for j in range(4)
    ]
    ptr = t.cat([o["obj_ptr"] for o in outputs]).numpy()
    return state, outputs, x, ptr, masks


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
    fixed = sum(
        f.stat().st_size
        for f in [
            root / "clip.bin",
            root / "config.json",
            root / "sam.pt",
            root / "sam/sam2/configs/sam2.1/sam2.1_hiera_t.yaml",
        ]
    )
    xx = []
    yy = []
    for i in range(103200, 103208):
        _, _, x, p, _ = prep(i, sam, clip)
        xx.extend(x)
        yy.extend(np.column_stack([p, np.eye(4)]))
    rows = []
    for seed in [1032] if stage == "development" else [1032011, 1032012, 1032013]:
        start = time.perf_counter()
        state, outs, x, ptr, masks = prep(seed, sam, clip)
        prep_s = time.perf_counter() - start
        for m in modes:
            start = time.perf_counter()
            b = fit(m, np.stack(xx), np.stack(yy))
            fit_s = time.perf_counter() - start
            start = time.perf_counter()
            q, labels = predict(b, x, ptr)
            assert np.array_equal(q, predict(bytes(bytearray(b)), x, ptr)[0])
            for o, v in zip(outs, q):
                o["obj_ptr"] = t.tensor(v[None])
            buf = io.BytesIO()
            t.save(dict(outputs=outs, mask=masks[0], labels=labels), buf)
            session = buf.tell()
            scores = []
            for frame, ids, logits in sam.propagate_in_video(state):
                if frame:
                    for a, c in zip(logits[:, 0].numpy() > 0, masks[frame]):
                        scores.append(metric(a, c))
            wall = time.perf_counter() - start
            for j in range(4):
                state["output_dict_per_obj"][j]["non_cond_frame_outputs"].clear()
                state["frames_tracked_per_obj"][j].clear()
            j, f = np.mean(scores, 0)
            rows.append(
                dict(
                    seed=seed,
                    mode=m,
                    bytes=fixed + len(b) + session,
                    connector=len(b),
                    session=session,
                    fixed=fixed,
                    j=j,
                    f=f,
                    jf=(j + f) / 2,
                    accuracy=float((labels == np.arange(4)).mean()),
                    ptr_mae=float(abs(q - ptr).mean()),
                    train=32,
                    updates=0,
                    frames=6,
                    objects=4,
                    fit_s=fit_s,
                    prep_s=prep_s,
                    wall_s=wall,
                    sha256=hashlib.sha256(b).hexdigest(),
                )
            )
            print(m, rows[-1]["jf"], rows[-1]["accuracy"], flush=True)
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as out:
            wr = csv.DictWriter(out, fieldnames=rows[0])
            wr.writeheader()
            wr.writerows(rows)


if __name__ == "__main__":
    run(sys.argv[1])
