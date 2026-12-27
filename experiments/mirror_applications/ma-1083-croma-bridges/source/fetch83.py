"""Restore public inputs for an offline replay from the published manifest."""

import subprocess

import requests
from io83 import CAT, EO, MEDIA, REL, D, digest, sha


def obtain(f, url, h):
    if not f.exists():
        r = requests.get(url, timeout=(20, 200))
        r.raise_for_status()
        assert sha(r.content) == h
        f.write_bytes(r.content)
    assert digest(f) == h


def main():
    CAT.mkdir(exist_ok=True)
    MEDIA.mkdir(exist_ok=True)
    repo = EO / "croma"
    if not repo.exists():
        subprocess.run(
            ["git", "clone", "--no-checkout", REL["code"], str(repo)], check=True
        )
        subprocess.run(
            ["git", "-C", str(repo), "checkout", "--detach", REL["commit"]], check=True
        )
    obtain(
        EO / REL["file"],
        "https://huggingface.co/"
        + REL["repo"]
        + "/resolve/"
        + REL["revision"]
        + "/"
        + REL["file"],
        REL["sha256"],
    )
    for name, h in D["catalog"].items():
        if name == "metadata.geojson":
            url = D["url"] + "Sen1Floods11_Metadata.geojson"
        else:
            prefix = "v1.1/data/flood_events/HandLabeled/" + name[:-5] + "Hand/"
            url = (
                requests.Request(
                    "GET",
                    "https://storage.googleapis.com/storage/v1/b/sen1floods11/o",
                    params={
                        "prefix": prefix,
                        "maxResults": "1000",
                        "fields": "nextPageToken,items(name,size,generation,md5Hash,crc32c)",
                    },
                )
                .prepare()
                .url
            )
        obtain(CAT / name, url, h)


if __name__ == "__main__":
    main()
