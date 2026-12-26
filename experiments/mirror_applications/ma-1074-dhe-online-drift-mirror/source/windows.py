"""Reproduce MA-1074's original five development slices, with the exposed tail retired."""
import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path('/tmp/ma1074-ml1m.zip')
P = json.loads((ROOT / 'PROTOCOL.json').read_text())


def excluded(user, item):
    def bucket(key):
        return int.from_bytes(hashlib.sha256(key.encode()).digest(), "big") % 10
    return bucket(f"{user}:{item}") == 9 or bucket(f"MA-1064:{user}:{item}") == 9


def split(lines):
    # First sort only time, IDs and line offset. Never convert the retired ratings.
    keys = []
    for index, line in enumerate(lines):
        u, i, _, ts = line.split(b"::")
        u, i = int(u), int(i)
        if not excluded(u, i):
            keys.append((int(ts), u, i, index))
    keys.sort()
    base, width = len(keys) // 2, len(keys) // 10
    bounds = [0] + [base + j * width for j in range(5)]
    chunks = []
    for a, b in zip(bounds, bounds[1:]):
        chunks.append([(ts, u, i, int(int(lines[j].split(b"::")[2]) >= 4))
                       for ts, u, i, j in keys[a:b]])
    return chunks, len(keys) - bounds[-1]


def load():
    dataset = P["dataset"]
    if not ARCHIVE.exists():
        urllib.request.urlretrieve(dataset["source"], ARCHIVE)
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != dataset["archive_sha256"]:
        raise ValueError("MovieLens archive hash mismatch")
    with zipfile.ZipFile(ARCHIVE) as archive:
        return split(archive.read("ml-1m/ratings.dat").splitlines())


def summarize():
    chunks, retired = load()
    windows = []
    for j, rows in enumerate(chunks):
        windows.append(dict(window=j, rows=len(rows),
                            positive_rate=sum(r[3] for r in rows) / len(rows),
                            start_ts=rows[0][0], end_ts=rows[-1][0]))
    return dict(experiment_id="MA-1074", audit_opened=True,
                retired_rows=retired, audit_eligible=False, windows=windows,
                reason="Original script printed final prevalence. Entire ML-1M split is development only.")


if __name__ == "__main__":
    out = ROOT / "runs" / "window_summary.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(summarize(), indent=2) + "\n")
