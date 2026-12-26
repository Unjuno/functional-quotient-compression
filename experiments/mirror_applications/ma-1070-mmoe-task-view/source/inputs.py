"""Acquire KuaiRand-1K by pinned content hash. Never keep events in the repo."""
from pathlib import Path
import hashlib
import os
import tempfile
import urllib.request

MIRROR = "https://huggingface.co/datasets/numberbeat6/kuairand/resolve/b86438794b71ac3ebb95d96e167f52d22edccda7/"
FILES = {
    "early": ("log_standard_4_08_to_4_21_1k.csv", 373670312, "355355897a84baa4df26b78b0271bb9a27b127a39cd7aa4a898cf86db0bc1810"),
    "late": ("log_standard_4_22_to_5_08_1k.csv", 492303531, "548daf771e54e2b73086cc8e7c6f56787d44421f5026c2100421810e47ae9dd4"),
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def acquire(period):
    cache = Path(os.environ.get('KUAIRAND_CACHE', '/tmp/ma-kuairand-1k'))
    cache.mkdir(exist_ok=True, parents=True, mode=0o700)
    name, size, digest = FILES[period]
    path = cache / name
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=cache, delete=False) as tmp:
            tmp_path = Path(tmp.name)
            with urllib.request.urlopen(MIRROR + name, timeout=90) as stream:
                while block := stream.read(1024 * 1024):
                    tmp.write(block)
        if tmp_path.stat().st_size != size or sha(tmp_path) != digest:
            raise ValueError(f"{period} download does not match pinned source")
        tmp_path.replace(path)
    if path.stat().st_size != size or sha(path) != digest:
        raise ValueError(f"{period} cache mismatch")
    return path
