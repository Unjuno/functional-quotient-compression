"""Describe interleaved latency traces. Does not change any registered test."""

import argparse
import csv
import io
import json
from pathlib import Path
from statistics import median

BASE = Path(__file__).resolve().parents[1]


def percentile(v, p):
    a = sorted(v)
    x = (len(a) - 1) * p
    i = int(x)
    return a[i] + (x - i) * (a[min(i + 1, len(a) - 1)] - a[i])


def examine(window, sensor, path, reference, n):
    baseline = window[reference]["ns"]
    for method, v in window.items():
        times = v["ns"]
        assert len(times) == len(baseline) == n and min(times) > 0
        assert abs(median(times) / 1e6 - v["ms"]) < 1e-8
        assert abs(percentile(times, 0.95) / 1e6 - v["p95"]) < 1e-8
        ratios = [x / y for x, y in zip(times, baseline, strict=True)]
        yield dict(
            sensor=sensor,
            window=path,
            method=method,
            reference=reference,
            rounds=n,
            median_ms=median(times) / 1e6,
            p95_ms=percentile(times, 0.95) / 1e6,
            ratio_of_medians=median(times) / median(baseline),
            median_round_ratio=median(ratios),
            round_q25=percentile(ratios, 0.25),
            round_q75=percentile(ratios, 0.75),
            faster_rounds=sum(x < 1 for x in ratios),
            relative_mad=median(abs(x - median(times)) for x in times) / median(times),
        )


def trace(s, v, flood):
    yield from examine(v["full"], s, "full_r4", "native", 7 if flood else 9)
    if flood:
        yield from examine(v["head"], s, "head_r4", "direct", 51)
    else:
        for ratio in ("2", "4"):
            yield from examine(v["head"][ratio], s, "head_r" + ratio, "common", 61)


def render(root, flood):
    log = root / "runs" / ("CLOCK.json" if flood else "TIMING.json")
    data = json.loads(log.read_text())
    out = [
        row for sensor, v in data["sensors"].items() for row in trace(sensor, v, flood)
    ]
    assert len(out) == (62 if flood else 120)
    target = io.StringIO()
    writer = csv.DictWriter(target, fieldnames=list(out[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(out)
    return target.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flood", action="store_true")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    root = BASE / "flood" if args.flood else BASE
    result = render(root, args.flood)
    path = root / "LATENCY.csv"
    if args.record:
        path.write_text(result)
    else:
        assert path.read_text() == result
