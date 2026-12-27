import os
import re
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

root = Path(os.environ["EO"])
url = "https://huggingface.co/datasets/akhot2/alphaearth-livability-2020/resolve/37f31db62b3d35a569705fcce8a871ec56617ed7/alphaearth_livability_2020.tar"


def fetch(i):
    p = root / f"tile86-{i}"
    a = (9773434880 * i // 32) // 512 * 512
    if not p.exists():
        for n in range(4):
            try:
                r = requests.get(
                    url,
                    headers={"Range": f"bytes={a}-{a + 8388607}"},
                    timeout=90,
                    stream=True,
                )
                with r:
                    assert r.status_code == 206 and r.headers[
                        "Content-Range"
                    ].startswith(f"bytes {a}-")
                    b = r.content
                    assert len(b) == 8388608
                    p.write_bytes(b)
                break
            except Exception:
                if n == 3:
                    raise
                time.sleep(2**n)
    return p


def members(i):
    b = fetch(i).read_bytes()
    for j in range(0, len(b), 512):
        if not b[j : j + 20].startswith((b"./alphaearth_", b"alphaearth_")):
            continue
        t = tarfile.TarInfo.frombuf(b[j : j + 512], "utf8", "strict")
        if j + 512 + t.size <= len(b):
            yield re.search(r"E\d+N\d+", t.name).group(), b[j + 512 : j + 512 + t.size]


def indices(test):
    return [i for i in range(32) if (i % 4 >= 2) == test]


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        for p in pool.map(fetch, indices(sys.argv[1] == "fresh")):
            print(p, flush=True)
