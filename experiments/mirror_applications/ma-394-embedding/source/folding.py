import bench as b
import json, statistics, time
from pathlib import Path

t = b.t
original = b.load
rows = []


def capture(blob):
    f = original(blob)
    if f.m == "mirror":
        with t.no_grad():
            g = b.Model("project")
            g.x.load_state_dict(f.x.state_dict())
            g.p.load_state_dict(f.p.state_dict())

            def fold():
                for q, p, z in zip(g.q, g.p, f.z):
                    q.copy_(b.rotate(p, z))

            fold()
            g = original(g.dump())
            t.testing.assert_close(g(), f(), atol=1e-4, rtol=1e-5)
            times = [[], [], []]
            for i in range(111):
                for j in (0, 1, 2) if i % 2 else (1, 0, 2):
                    start = time.perf_counter()
                    if j == 2:
                        fold()
                    else:
                        (f, g)[j](i % 96)
                    times[j].append(time.perf_counter() - start)
            rows.append(
                dict(
                    sha=b.hashlib.sha256(blob).hexdigest(),
                    max_delta=float((g() - f()).abs().max()),
                    extra=len(
                        t.nn.utils.parameters_to_vector(g.q.parameters())
                        .detach()
                        .numpy()
                        .tobytes()
                    ),
                    compiled=len(g.dump()),
                    **{
                        k: statistics.median(v[10:]) * 1e6
                        for k, v in zip(["base_us", "folded_us", "setup_us"], times)
                    },
                )
            )
    return f


b.load = capture
for result in json.loads(Path("runs/fresh.json").read_text()):
    if result["mode"] != "mirror":
        continue
    list(b.run(result["seed"], result["kind"]))
    assert rows[-1]["sha"] == result["sha"]
    rows[-1].update(seed=result["seed"], kind=result["kind"])
Path("FOLDING_A1.json").write_text(json.dumps(rows, indent=2))
for k in ["base_us", "folded_us", "setup_us", "extra", "compiled"]:
    print(k, statistics.mean(r[k] for r in rows))
print("max_delta", max(r["max_delta"] for r in rows))
