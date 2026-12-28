from kg import t, F, dataset, ranks, codec, clock, Path, sys, json, csv, mean, score
from domain import split, scores as complex_score
import re

methods = ["tucker4", "tucker2", "gain", "add", "view", "complex"]


def hold(names, relations, seed):
    rng = t.Generator().manual_seed(seed)
    family = [re.sub(r"^rel|[0-9]+$", "", s) for s in relations]
    keys = sorted(set(family))
    f = t.randperm(len(keys), generator=rng) % 4
    group = t.randperm(len(names), generator=rng) % 4
    block = f[[keys.index(s) for s in family]][:, None] == group
    return block[:, :, None] | block[:, None, :]


def lift(m, r, p):
    a = p.cos() if m == "view" else t.ones_like(p)
    b = p.sin() if m == "view" else p
    return t.cat(
        [r[:, None] * a, b.expand(len(r), -1, -1) if m == "add" else r[:, None] * b], -1
    )


def scores(m, p):
    if m == "complex":
        return complex_score(m, p)
    e, r, core, *rest = p
    if not rest:
        return score("tucker", e, r, [core])
    w, g = rest
    c = lift(m, r, w)[:, g.long()]
    return t.einsum("rhc,cht->rht", c, e @ core.view(4, 16, 16) @ e.T)


def run(seed, fresh):
    e, r, y, v, known = dataset(fresh)
    g = split(e, y, seed)[0]
    mask = hold(e, r, seed)
    test = (y if fresh else v) & mask
    truth = y[~mask].float()
    weight = (1 - truth).sum() / truth.sum()
    rows = []
    for m in methods:
        t.manual_seed(seed)
        p = [
            t.randn(len(e), 16) * 0.2,
            t.randn(len(r), 16 if m == "complex" else 4 if m == "tucker4" else 2) * 0.2,
        ]
        if m != "complex":
            p.append(t.randn(2 if m == "tucker2" else 4, 256) * 0.2)
        extras = []
        if m in ("gain", "add", "view"):
            p.append(t.zeros(4, 2))
            extras = [g.byte()]
        opt = t.optim.Adam([x.requires_grad_() for x in p], lr=0.03)
        start = clock()
        for _ in range(200):
            opt.zero_grad()
            F.binary_cross_entropy_with_logits(
                scores(m, p + extras)[~mask], truth, pos_weight=weight
            ).backward()
            opt.step()
        elapsed = clock() - start
        p = [x.detach() for x in p] + extras
        xs, size, h, cold = codec(dict(method=m, entities=e, relations=r), p)
        start = clock()
        for _ in range(30):
            s = scores(m, xs)
        wall = (clock() - start) / 30
        assert t.equal(s, scores(m, p))
        _, rank = ranks(s, test, known)
        tail, head = rank.reciprocal().chunk(2)
        rows.append(
            dict(
                seed=seed,
                method=m,
                mrr=float(rank.reciprocal().mean()),
                head=float(head.mean()),
                tail=float(tail.mean()),
                hits1=float((rank == 1).float().mean()),
                hits10=float((rank <= 10).float().mean()),
                bytes=size,
                relation_bytes=size - 2944,
                fit_s=elapsed,
                cold_s=cold,
                warm_s=wall,
                scores_s=y.numel() / wall,
                scores=y.numel(),
                updates=200,
                train=int(truth.sum()),
                test=int(test.sum()),
                unseen=int((~(y & ~mask).any((1, 2))).sum()),
                sha256=h,
            )
        )
    return rows


def decision(rows):
    def avg(m, k="mrr"):
        return mean(r[k] for r in rows if r["method"] == m)

    if avg("tucker4") < 0.25:
        return "NOT ESTABLISHED"
    good = avg("view") >= max(
        avg("tucker4") - 0.01,
        avg("gain") + 0.01,
        avg("add") + 0.01,
        avg("tucker2") + 0.01,
    ) and avg("view", "bytes") < avg("tucker4", "bytes")
    return "PROMISING" if good else "FAIL"


if __name__ == "__main__":
    mode = sys.argv[1]
    rows = []
    for seed in json.loads(Path("PROTOCOL.json").read_text())[mode]["worlds_or_seeds"]:
        rows.extend(run(seed, mode == "fresh"))
        print(seed, decision(rows), flush=True)
        Path("runs/" + mode + ".json").write_text(json.dumps(rows, indent=2))
    if mode == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
