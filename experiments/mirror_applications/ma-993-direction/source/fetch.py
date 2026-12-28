import csv, hashlib, subprocess, sys, concurrent.futures
from pathlib import Path

root = Path("/dev/shm/son")
root.mkdir(exist_ok=True, parents=True)
known = {
    int(r["subject_id"]): r["sha256"] for r in csv.DictReader(open("source/ma990.csv"))
}


def fetch(i):
    p = root / f"{i}.sofa"
    url = f"https://transfer.ic.ac.uk:9090/2022_SONICOM-HRTF-DATASET/P{i:04}/HRTF/HRTF/48kHz/P{i:04}_FreeFieldCompMinPhase_48kHz.sofa"
    if not p.exists():
        tmp = p.with_suffix(".part")
        subprocess.run(
            ["curl", "-fsSL", "--max-time", "90", "--retry", "2", url, "-o", str(tmp)],
            check=True,
        )
        assert tmp.stat().st_size > 2000000
        tmp.replace(p)
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    if i in known:
        assert known[i] == sha
    return i, p.stat().st_size, sha


if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        for row in pool.map(fetch, range(int(sys.argv[1]), int(sys.argv[2]) + 1)):
            print(row[0], flush=True)
