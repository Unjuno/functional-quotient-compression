from pathlib import Path
import subprocess, zipfile, sys

url = "https://openslr.trmal.net/resources/28/rirs_noises.zip"


def span(a):
    return subprocess.check_output(["curl", "-fsSL", "--retry", "4", "-r", a, url])


root = Path("data")
d = root / "dir28"
if not d.exists():
    d.write_bytes(span("-8300000"))
z = zipfile.ZipFile(d)
offset = -z.infolist()[0].header_offset
for room in sys.argv[1:]:
    rows = [
        x
        for x in z.infolist()
        if "RWCP_type1_rir_cir" in x.filename
        and "_" + room + "_imp" in x.filename
        and int(x.filename[-7:-4]) <= 180
    ]
    assert rows
    a = rows[0].header_offset + offset
    b = rows[-1].header_offset + offset + rows[-1].compress_size + 512
    block = span(f"{a}-{b}")
    import struct, zlib

    for r in rows:
        i = r.header_offset + offset - a
        j = i + 30 + sum(struct.unpack_from("<HH", block, i + 26))
        v = block[j : j + r.compress_size]
        if r.compress_type == 8:
            v = zlib.decompress(v, -15)
        assert len(v) == r.file_size and zlib.crc32(v) == r.CRC
        (root / Path(r.filename).name).write_bytes(v)
