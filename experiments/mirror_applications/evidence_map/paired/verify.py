"""Reconcile every paired result against its source and an independent contrast."""

from collections import Counter
from math import isclose
from statistics import mean

from paired import ROOT, build, rows


def check():
    files = [ROOT / k for k in ["OBSERVATIONS.csv", "SUMMARY.csv"]]
    previous = [f.read_bytes() for f in files]
    build()
    assert previous == [f.read_bytes() for f in files]
    obs, studies = map(rows, files)
    assert len(studies) == len({r["id"] for r in studies}) == 46
    assert (
        len(obs)
        == len({(r["id"], r["world"], r["condition"], r["method"]) for r in obs})
        == 1716
    )
    assert sum(int(s["pairs"]) for s in studies) == 141
    for s in studies:
        high = s["id"] in ["MA-260", "MA-1120"]
        assert int(s["higher"]) == high
        gaps = []
        for c in ("aligned", "independent"):
            subset = [o for o in obs if o["id"] == s["id"] and o["condition"] == c]
            assert len({o["world"] for o in subset}) == max(1, int(s["pairs"]))
            for k in ["proposed", "simple", "reference"]:
                val = mean(float(o["quality"]) for o in subset if o["method"] == s[k])
                assert isclose(val, float(s[c + "_" + k]), abs_tol=1e-15)
            gaps.append(float(s[c + "_proposed"]) - float(s[c + "_reference"]))
            for o in subset:
                q = float(o["quality"])
                b = int(o["bytes"])
                better = [
                    t
                    for t in subset
                    if o["world"] == t["world"]
                    and int(t["bytes"]) <= b
                    and (float(t["quality"]) >= q if high else float(t["quality"]) <= q)
                    and (float(t["quality"]) != q or int(t["bytes"]) != b)
                ]
                assert (not better) == bool(int(o["frontier"]))
        assert isclose(
            float(s["delta"]), (gaps[0] - gaps[1]) * (1 if high else -1), abs_tol=1e-13
        )
    raw = [s for s in studies if int(s["pairs"])]
    for t in (1e-9, 1e-6, 1e-3):
        assert sum(float(s["delta"]) > t for s in raw) == 43
        assert {s["id"] for s in raw if float(s["delta"]) < -t} == {"MA-048", "MA-248"}
    assert [
        sum(s[c + "_frontier"] == s["pairs"] for s in raw)
        for c in ("aligned", "independent")
    ] == [39, 25]
    print(
        "Verified 46 pinned studies, 141 pairs and 1 aggregate, 1716 observations",
        Counter(s["status"] for s in studies),
    )


if __name__ == "__main__":
    check()
