import os
import numpy as np, sys, subprocess, concurrent.futures
from pathlib import Path
from scipy.io import loadmat

root = Path("/dev/shm/son")
root.mkdir(exist_ok=True, parents=True)
base = "https://raw.githubusercontent.com/amini-allight/cipic-hrtf-database/master/"


def get(i):
    f = root / (f"{i:03}.mat" if i else "anthro.mat")
    url = base + (
        f"standard_hrir_database/subject_{i:03}/hrir_final.mat"
        if i
        else "anthropometry/anthro.mat"
    )
    if not f.exists():
        tmp = f.with_suffix(f".{os.getpid()}.part")
        subprocess.run(
            ["curl", "-fsSL", "--max-time", "90", "--retry", "2", url, "-o", str(tmp)],
            check=True,
        )
        loadmat(tmp)
        tmp.replace(f)
    return f


def subjects():
    a = loadmat(get(0))
    x = np.hstack([a["X"], a["D"]]).astype(float)
    ids = a["id"].flatten()
    j = np.argsort(ids)
    j = j[np.isfinite(x[j]).all(1)]
    return ids[j].astype(int).tolist(), x[j]


if __name__ == "__main__":
    ids, _ = subjects()
    print(ids[:24], ids[24:29], ids[29:], flush=True)
    assert ids[24:] == [135, 137, 147, 148, 152, 153, 154, 155, 156, 162, 163]
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(get, ids[:29] if sys.argv[1] == "development" else ids[29:]))
