import hashlib
import json
import os
import sys
from pathlib import Path

import requests

root = Path(os.environ["EO"])


def get(test):
    name, sha = list(json.loads(Path("sources.json").read_text()).items())[int(test)]
    p = root / Path(name).name
    if not p.exists():
        with requests.get(
            "https://huggingface.co/datasets/musmb/aviris-ca-multilabel/resolve/78d5e6b2f30926e01b9fd7a6e3a836dcbcba0930/"
            + name,
            stream=True,
            timeout=120,
        ) as r:
            r.raise_for_status()
            with p.with_suffix(".part").open("wb") as f:
                for b in r.iter_content(2**20):
                    f.write(b)
        p.with_suffix(".part").rename(p)
    with p.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == sha
    return p


if __name__ == "__main__":
    import pyarrow.parquet as pq

    f = pq.ParquetFile(get(sys.argv[1] == "fresh"))
    print(f.num_row_groups, f.schema_arrow.field("cube"), f.metadata.num_rows)
