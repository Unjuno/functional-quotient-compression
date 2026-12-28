import sys, tarfile, pathlib

with tarfile.open(fileobj=sys.stdin.buffer, mode="r|", bufsize=1048576) as t:
    for m in t:
        if m.isfile() and (
            "/RIR/" in m.name
            and m.name.endswith(".wav")
            or m.name.endswith("mic_meta.txt")
        ):
            p = pathlib.Path(m.name)
            assert not p.is_absolute() and ".." not in p.parts
            f = (
                pathlib.Path("rooms")
                / p.parent.parent
                / ("rir.wav" if p.suffix == ".wav" else "mic_meta.txt")
                if p.suffix == ".wav"
                else pathlib.Path("rooms") / p
            )
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(t.extractfile(m).read())
            if f.suffix == ".wav":
                with open("rooms/order.txt", "a") as out:
                    print(f.relative_to("rooms"), file=out)
