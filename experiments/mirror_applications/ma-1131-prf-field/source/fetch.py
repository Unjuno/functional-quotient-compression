from pathlib import Path
import subprocess, sys, re, concurrent.futures


def get(url):
    return subprocess.check_output(["curl", "-fsSL", "--retry", "3", url])


def fetch(url):
    f = Path("data", url.split("/")[-1])
    if not f.exists():
        f.write_bytes(get(url))


if __name__ == "__main__":
    for c in [1, 2, 3] if sys.argv[1] == "development" else [4]:
        url = f"https://archive.stsci.edu/missions/tess/models/prf_fitsfiles/start_s0004/cam{c}_ccd1/"
        files = re.findall(
            r'href="([^"]+-prf-\d-1-row\d+-col\d+.fits)"', get(url).decode()
        )
        assert len(files) == 25
        with concurrent.futures.ThreadPoolExecutor(5) as pool:
            list(pool.map(fetch, [url + n for n in files]))
