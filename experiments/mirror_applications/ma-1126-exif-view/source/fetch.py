from pathlib import Path
import subprocess, zipfile, io, concurrent.futures

root = Path("data")
url = "https://drive.usercontent.google.com/download?id=12jiX9fR166CdHHyFogGuh86SKsHvsQ5U&export=download&confirm=t"


def get(span):
    return subprocess.check_output(["curl", "--retry", "3", "-fsSL", "-r", span, url])


directory = root / "directory"
if not directory.exists():
    directory.write_bytes(get("-2097152"))
z = zipfile.ZipFile(directory)
offset = -z.infolist()[0].header_offset


def fetch(n):
    f = root / n
    if f.exists():
        return
    f.parent.mkdir(exist_ok=True, parents=True)
    q = z.getinfo(n)
    i = q.header_offset + offset
    b = get(f"{i}-{i + q.compress_size + 512}")
    import struct, zlib

    start = 30 + sum(struct.unpack_from("<HH", b, 26))
    a = b[start : start + q.compress_size]
    if q.compress_type == 8:
        a = zlib.decompress(a, -15)
    assert zlib.crc32(a) == q.CRC and len(a) == q.file_size
    f.write_bytes(a)


if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        list(
            pool.map(
                fetch,
                [
                    n
                    for n in z.namelist()
                    if n.endswith(("/metadata.pt", "/extra.yml"))
                    and "realblur" not in n
                ],
            )
        )

import pickletools, sys


def records(fresh):
    seen = set()
    for f in sorted(root.glob("patchsets/*/*/metadata.pt")):
        a = [
            arg
            for op, arg, pos in pickletools.genops(
                zipfile.ZipFile(f).read("archive/data.pkl")
            )
        ]
        cam = a[-4].split("/")[-1]
        if "realblur" in str(f) or (
            cam == "SM-G935F"
            and (
                not fresh
                or "iso_sensitivity: 64"
                not in (f.parent / "extra.yml").read_text().splitlines()
            )
        ):
            continue
        scene = f.parent.name.split("-")[0]
        if scene in seen:
            continue
        seen.add(scene)

        def distance(n):
            i, j = map(int, n[:-4].split("-")[-2:])
            return (i + 256 - a[6] / 2) ** 2 + (j + 256 - a[7] / 2) ** 2

        prefix = str(f.parent.relative_to(root)) + "/"
        pairs = [
            n
            for n in z.namelist()
            if n.startswith(prefix + "raw-512-")
            and n.replace("/raw-", "/rgb-") in z.NameToInfo
        ]

        def full(n):
            i, j = map(int, n[:-4].split("-")[-2:])
            return i + 512 <= a[6] and j + 512 <= a[7]

        n = max(filter(full, pairs), key=distance)
        assert n != min(pairs, key=distance)
        yield (
            cam,
            scene,
            a[64].encode("latin1"),
            a[85],
            a[79],
            n,
            n.replace("/raw-", "/rgb-"),
        )


if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        list(
            pool.map(
                fetch, [n for row in records(sys.argv[1] == "fresh") for n in row[-2:]]
            )
        )
