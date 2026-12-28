from pathlib import Path
import subprocess, json, sys, struct, concurrent.futures

url = "https://huggingface.co/datasets/MhdMohammadi/SIDD-CC/resolve/5eb2ab6375d7f99f36b59bb5aacb46af18409412/"


def get(n):
    f = Path("data", n.split("/")[-1])
    if f.exists():
        return

    def span(i, j):
        b = subprocess.check_output(
            [
                "curl",
                "--retry",
                "3",
                "-fsSL",
                "--max-filesize",
                "8000000",
                "-r",
                f"{i}-{j}",
                url + n,
            ]
        )
        assert len(b) == j - i + 1
        return b

    h = span(0, 183)
    r, c, _, _, typ, size = struct.unpack_from("<6I", h, 160)
    assert typ == 7 and size == 4 * r * c, (n, r, c, typ, size)
    start = 184 + 4 * r * ((c - 256) // 2)
    f.write_bytes(h + span(start, start + 4 * r * 256 - 1))


if __name__ == "__main__":
    names = [
        n
        for i, n in json.load(open("paths.json")).items()
        if int(i) < 100 or sys.argv[1] == "fresh"
    ]
    with concurrent.futures.ThreadPoolExecutor(4) as p:
        list(p.map(get, names + [n.replace("_GT_", "_NOISY_") for n in names]))
