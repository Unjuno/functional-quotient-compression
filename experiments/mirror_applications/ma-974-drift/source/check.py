from pathlib import Path


def candidates(root):
    return sorted(
        str(p)
        for p in Path(root).rglob("*")
        if p.is_file()
        and p.suffix.lower() in {".csv", ".h5", ".hdf5", ".npz", ".mat", ".parquet"}
        and any(
            k in p.stem.lower()
            for k in ("mzi", "thermal", "photonic", "interferometer")
        )
    )


if __name__ == "__main__":
    print(candidates("/workspace"))
