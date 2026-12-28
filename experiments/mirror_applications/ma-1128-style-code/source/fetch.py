from pathlib import Path
import json, sys, subprocess, concurrent.futures

url = "https://raw.githubusercontent.com/devon-n/camvcam/1cc522bd2b344e4b75e716a182bedeeb56c15278/public/"


def get(n):
    f = Path("data", n.split("/")[-1])
    if not f.exists():
        f.write_bytes(
            subprocess.check_output(["curl", "-fsSL", "--retry", "3", url + n])
        )
    return f


if __name__ == "__main__":
    a = json.loads(get("data/pairs.json").read_text())
    assert len(a) == len({x["id"] for x in a}) == 60
    ns = ["images/singles/" + x[k] + ".jpg" for x in a for k in ["iphone", "android"]]
    assert len(set(ns)) == 120
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        list(pool.map(get, ns[:88] if sys.argv[1] == "development" else ns))
