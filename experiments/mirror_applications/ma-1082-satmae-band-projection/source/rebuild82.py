"""Fetch public inputs and reconstruct paid exports and feature caches on a clean machine."""

import subprocess
import urllib.request

import torch
from develop import extract, fit_heads
from images82 import geo, panels
from shared82 import (
    CACHE,
    LOG,
    TAGS,
    UP,
    WORK,
    check_lock,
    digest,
    load,
    opened,
    read,
    save,
)
from spectral import Encoder, export, prepare


def fetch():
    d = UP["data"]
    base = d["dataset"] + "/resolve/" + d["data_rev"] + "/"
    files = [
        (base + d["archive"], d["archive"], d["archive_sha256"]),
        (
            "https://huggingface.co/"
            + UP["release"]
            + "/resolve/"
            + UP["revision"]
            + "/"
            + UP["file"],
            "satbase.st",
            UP["sha256"],
        ),
    ]
    for k, h in d["spatial_list_sha256"].items():
        name = f"eurosat-spatial-{k}.txt"
        files.append((base + name, name, h))
    for url, name, h in files:
        f = CACHE / name
        if not f.exists():
            temp = f.with_suffix(".part")
            urllib.request.urlretrieve(url, temp)
            assert digest(temp) == h
            temp.replace(f)
        assert digest(f) == h
    repo = CACHE / "satmae"
    if not repo.exists():
        subprocess.run(
            ["git", "clone", "--no-checkout", UP["repo"], str(repo)], check=True
        )
        subprocess.run(
            ["git", "-C", str(repo), "checkout", "--detach", UP["commit"]], check=True
        )


@torch.inference_mode()
def rebuild():
    check_lock()
    opened()
    fetch()
    dev = read(LOG / "DEVELOPMENT.json")
    audit = read(LOG / "AUDIT.json")
    tr, va = panels().values()
    c, patches = export(tr.classes)
    assert c == dev["common"] and patches == dev["patches"]
    enc = Encoder(c)
    ref = load(patches["native"])[0]
    for group, raw in [
        ("dev", torch.cat([geo.pixels(tr), geo.pixels(va)])),
        ("test", geo.pixels(panels(True)["test"])),
    ]:
        x = prepare(raw, enc.stats)
        for tag in TAGS:
            v = dev["records"][tag] if group == "dev" else audit["traces"][tag]
            z, trace = extract(enc, x, load(patches[tag])[0], tag, ref)
            assert trace["sha256"] == v["trace"]["sha256"]
            assert (
                save(WORK / v["features"]["file"], {"features": z}, {"tag": tag})
                == v["features"]
            )
            if group == "dev":
                n = len(tr.labels)
                assert (
                    fit_heads(
                        tag,
                        z[:n],
                        torch.tensor(tr.labels),
                        z[n:],
                        torch.tensor(va.labels),
                        dev["reg"],
                    )
                    == v["heads"]
                )
            print("rebuilt", group, tag, flush=True)


if __name__ == "__main__":
    rebuild()
