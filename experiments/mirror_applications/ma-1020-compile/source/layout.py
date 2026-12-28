import numpy as np, json, sys, csv, time, hashlib, struct
from pathlib import Path
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector

graphs = [
    [(0, 1), (1, 2), (2, 3)],
    [(0, 1), (1, 2), (2, 3), (0, 3)],
    [(0, 1), (0, 2), (0, 3)],
]
modes = ["native", "identity", "portfolio", "independent", "mirror"]


def circuit(a, dev):
    q = QuantumCircuit(4)
    for layer in range(2):
        for i in range(4):
            q.ry(float(a[layer, i]), i)
        for i, j in graphs[0] if dev else [(0, 2), (1, 3), (2, 1)]:
            q.cx(i, j)
    return q


def obs(q, i):
    return 1 - 2 * Statevector.from_instruction(q).probabilities([i])[1]


def compile_one(q, g, b, err, j, seed):
    start = time.perf_counter()
    z = transpile(
        q,
        basis_gates=["rz", "sx", "x", b],
        coupling_map=[list(e) for e in g] + [[v, u] for u, v in g],
        initial_layout=[None, [0, 1, 2, 3], [0, 2, 1, 3]][j],
        optimization_level=1,
        seed_transpiler=seed,
    )
    elapsed = time.perf_counter() - start
    idx = z.layout.final_index_layout()[0]
    data = bytearray([idx])
    s = 1.0
    count = 0
    for op in z.data:
        name = op.operation.name
        w = [z.find_bit(k).index for k in op.qubits]
        data.extend([["rz", "sx", "x", "cx", "cz"].index(name), *w])
        if len(w) == 2:
            count += 1
            s *= 1 - float(err[g.index(tuple(sorted(w)))])
        elif name == "rz":
            data.extend(struct.pack("<d", float(op.operation.params[0])))
        else:
            s *= 0.999
    assert abs(obs(q, 0) - obs(z, idx)) < 1e-6
    return s, count, z.depth(), elapsed, struct.pack("<I", len(data)) + data


def restore(b):
    n = struct.unpack("<I", b[:4])[0]
    assert n == len(b) - 4
    i = 5
    q = QuantumCircuit(4)
    while i < len(b):
        k, w = b[i : i + 2]
        i += 2
        if k == 0:
            q.rz(struct.unpack("<d", b[i : i + 8])[0], w)
            i += 8
        elif k < 3:
            [q.sx, q.x][k - 1](w)
        else:
            [q.cx, q.cz][k - 3](w, b[i])
            i += 1
    return obs(q, b[4])


def run(stage):
    dev = stage == "development"
    rows = []
    for seed in [1020] if dev else [102001, 102002, 102003]:
        rng = np.random.default_rng(seed)
        a = rng.uniform(-3, 3, (8, 2, 4)).astype("<f4")
        cal = rng.uniform(0.005, 0.025, (6, 4)).astype("<f4")
        header = (
            json.dumps(
                [seed, dev, "qiskit2.6.3", "path-ring-star", "cx-cz", 0.001, 1024]
            )
            .encode()
            .ljust(128)
            + cal.tobytes()
        )
        records = {m: [] for m in modes}
        for i, p in enumerate(a):
            q = circuit(p, dev)
            shifts = []
            for sign in [-1, 1]:
                u = p.astype(float)
                u[0, 0] += sign * np.pi / 2
                shifts.append(obs(circuit(u, dev), 0))
            for d in range(6):
                opts = [
                    compile_one(q, graphs[d // 2], ["cx", "cz"][d % 2], cal[d], j, seed)
                    for j in range(3)
                ]
                best = min(range(3), key=lambda j: (-opts[j][0], opts[j][2]))
                for m in modes:
                    j = dict(native=0, identity=1).get(m, best)
                    s, c, depth, wall, b = opts[j]
                    assert abs(restore(b) - obs(q, 0)) < 1e-6
                    if m not in ["native", "identity"]:
                        wall = sum(v[3] for v in opts)
                    grad = (shifts[1] - shifts[0]) * s / 2
                    var = sum(1 - (u * s) ** 2 for u in shifts) / 4096
                    records[m].append((j, b, [1 - s, c, depth, wall, grad, var]))
        for m, r in records.items():
            compiled = b"".join(v[1] for v in r)
            data = (
                header
                + m.encode().ljust(16)
                + (
                    compiled
                    if m == "independent"
                    else a.tobytes() + bytes(v[0] for v in r)
                )
            )
            if m != "independent":
                assert np.array_equal(
                    np.frombuffer(data[240:496], "<f4").reshape(a.shape), a
                ) and list(data[496:]) == [v[0] for v in r]
            for d in range(6):
                x = np.array([v[2] for v in r[d::6]])
                rows.append(
                    dict(
                        seed=seed,
                        device=d,
                        mode=m,
                        bytes=len(data),
                        compiled_bytes=len(compiled),
                        error=x[:, 0].mean(),
                        two=x[:, 1].mean(),
                        depth=x[:, 2].mean(),
                        compile_s=x[:, 3].sum(),
                        grad_var=x[:, 4].var(),
                        shot_var=x[:, 5].mean(),
                        shots=16384,
                        circuits=8,
                        updates=0,
                        sha256=hashlib.sha256(data).hexdigest(),
                        gate_sha=hashlib.sha256(compiled).hexdigest(),
                    )
                )
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if not dev:
        with open("RESULTS_CORE.csv", "w") as out:
            wr = csv.DictWriter(out, fieldnames=rows[0])
            wr.writeheader()
            wr.writerows(rows)
    for m in modes:
        print(
            m,
            np.mean(
                [
                    [
                        v[h]
                        for h in [
                            "bytes",
                            "compiled_bytes",
                            "error",
                            "two",
                            "depth",
                            "compile_s",
                            "grad_var",
                            "shot_var",
                        ]
                    ]
                    for v in rows
                    if v["mode"] == m
                ],
                0,
            )
            .round(7)
            .tolist(),
        )


if __name__ == "__main__":
    run(sys.argv[1])
