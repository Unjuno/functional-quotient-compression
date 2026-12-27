import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from get90 import get, root
from kernel90 import indices


def extract(test):
    stage = "fresh" if test else "dev"
    p = get(test)
    f = pq.ParquetFile(p)
    out = []
    records = []
    for batch in f.iter_batches(
        batch_size=8,
        columns=["window_id", "block10km", "fold", "qc_ok", "labels_date", "cube"],
    ):

        def col(k):
            return batch.column(batch.schema.get_field_index(k))

        data = col("cube")
        while hasattr(data, "flatten"):
            data = data.flatten()
        arr = data.to_numpy(zero_copy_only=False).reshape(-1, 14, 155, 32, 32)
        for i in range(len(batch)):
            dates = np.where(col("qc_ok")[i].as_py())[0]
            if not len(dates):
                continue
            j = int(dates[0])
            y = col("labels_date")[i].as_py()[j]
            assert min(y) >= 0 and col("fold")[i].as_py() == 4 * int(test)
            z = np.stack(
                [
                    arr[i, j, np.array(indices) + off]
                    for off in ([-1, 1] if test else [0])
                ]
            ).astype(np.float32)
            if not np.isfinite(z).any((2, 3)).all():
                continue
            out.append(z)
            records.append(
                {
                    "window": col("window_id")[i].as_py(),
                    "block": col("block10km")[i].as_py(),
                    "date_index": j,
                    "y": y,
                }
            )
    a = np.stack(out)
    print(a.shape, np.isnan(a).mean())
    np.save(root / (stage + "90.npy"), a)
    Path("runs/" + stage + "-sites.json").write_text(
        json.dumps({"sha": hashlib.sha256(a.tobytes()).hexdigest(), "rows": records})
    )


if __name__ == "__main__":
    extract(sys.argv[1] == "fresh")
