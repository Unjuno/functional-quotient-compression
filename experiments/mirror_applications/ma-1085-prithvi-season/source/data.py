import csv
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

root = Path(os.environ["EO"])
cache = root / "flux85"
cache.mkdir(exist_ok=True)
meta = json.loads((root / "flux85.json").read_text())
files = {
    v["rfilename"].split("/")[-1][:-1]: v
    for v in meta["siblings"]
    if "/" in v["rfilename"]
}


def rows(test):
    return [
        r
        for r in csv.DictReader(
            (root / "85data_train_hls_37sites_v0_1.csv").read_text().splitlines()
        )
        if (r["year"] == "2020") == test
        and (int(r["TILE_ID_x"][1:3]) in [10, 15, 31, 32]) == test
    ]


def fetch(r):
    v = files[r["Chip"]]
    p = cache / r["Chip"]
    for i in range(5):
        try:
            b = (
                p.read_bytes()
                if p.exists()
                else requests.get(
                    "https://huggingface.co/datasets/ibm-nasa-geospatial/hls_merra2_gppFlux/resolve/"
                    + meta["sha"]
                    + "/"
                    + v["rfilename"],
                    timeout=45,
                ).content
            )
            assert hashlib.sha256(b).hexdigest() == v["lfs"]["sha256"]
            if not p.exists():
                p.write_bytes(b)
            return p
        except Exception:
            if i == 4:
                raise
            time.sleep(2**i)


if __name__ == "__main__":
    a = rows(sys.argv[1] == "fresh")
    print(len(a), len(set(r["SITE_ID"] for r in a)), flush=True)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch, a))
