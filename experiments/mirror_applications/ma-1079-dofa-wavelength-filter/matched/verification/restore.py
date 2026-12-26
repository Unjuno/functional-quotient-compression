"""Keep the exact re-created AM-02 files for the C exception diagnostic."""
from time import perf_counter
import torch

from common import get, check, setup, dump, digest
from shared import verify_freeze, load_pair, TRACE, DEST, PAID, SPEC, LISTS, paid, features
from select_head import develop
from readouts import train_heads
from holdout import sample
from factors import compile_catalog
from spatial import pixels, standardize
from model import Generator


@torch.inference_mode()
def restore():
    verify_freeze()
    a = get(TRACE/"AUDIT.json")
    dst = DEST
    dev = get(TRACE/"DEVELOPMENT.json")
    dst.mkdir(parents=True,exist_ok=True)
    if not all((dst/row["file"]).exists() for row in dev["features"].values()):
        new = develop(dst)
        for key,row in dev["features"].items():
            assert row["sha256"] == new["features"][key]["sha256"]
    _, info, _ = train_heads(dst)
    for s, heads in info.items():
        for k, row in heads.items():
            assert row["sha256"] == a["heads"][s][k]["sha256"]
    (trunk,stats,_), native = load_pair()
    compiled, _ = compile_catalog(dst, native, LISTS)
    assert compiled == a["generators"]["compiled"]
    p = sample()[0]["C"]
    x = standardize(pixels(p), SPEC["data"]["C"], stats)
    y = torch.from_numpy(p.labels)
    for m in ["native","compiled","mirror","rank_r","rank_equal","ls_map"]:
        r = a["panels"]["C"]["methods"][m]["artifact"]
        if not (dst/r["file"]).is_file():
            g = Generator(dst/"compiled.st") if m == "compiled" else Generator(paid(PAID["generators"][m]))
            z, _ = features(trunk, x, g(LISTS["C"]))
            dump(dst/r["file"], dict(features=z,labels=y), split="C", method=m)
        check(dst/r["file"], r["sha256"])
        print(m,"restored",flush=True)


if __name__ == "__main__":
    setup()
    restore()
