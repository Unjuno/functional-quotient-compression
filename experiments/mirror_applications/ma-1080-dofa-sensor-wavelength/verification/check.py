"""Only supply the missing path join in verify80.reference_scores. All checks stay enabled."""
from pathlib import Path
from inspect import getsource

import verify80
from settings import HERE, write, get, digest


class CacheRoot(type(Path())):
    def __getitem__(self, filename):
        if not isinstance(filename, str) or Path(filename).name != filename:
            raise ValueError("expected one filename from the committed manifest")
        return self / filename


def run():
    verify80.setup()
    assert getsource(verify80.reference_scores).count('(DEST[k["file"]]).stat()') == 1
    verify80.DEST = CacheRoot(verify80.DEST)
    verify80.main()
    path = HERE / "VERIFICATION.json"
    report = get(path)
    report["verifier_correction"] = dict(
        command="PYTHONPATH=source python -B verification/check.py",
        before="TypeError on indexing a PosixPath in reference_scores after feature verification",
        after="DEST[filename] resolves to DEST / filename. No scoring, byte gate or coverage changes.",
        original_sha256=digest(Path(verify80.__file__)),
        wrapper_sha256=digest(Path(__file__)),
    )
    write(path, report)


if __name__ == "__main__":
    run()
