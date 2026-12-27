import csv
import sys
from concurrent.futures import ThreadPoolExecutor

from data import fetch, root


def panel(test):
    return [
        r
        for r in csv.DictReader(
            (root / "85data_train_hls_37sites_v0_1.csv").read_text().splitlines()
        )
        if (r["year"] == "2020") == test
        and (int(r["TILE_ID_x"][1:3]) in [10, 15, 31, 32]) != test
    ]


if __name__ == "__main__":
    with ThreadPoolExecutor(6) as pool:
        print(len(list(pool.map(fetch, panel(sys.argv[1] == "fresh")))))
