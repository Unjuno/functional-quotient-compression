"""Independent reductions for the frozen MA-1073 exports. No training or gate code."""
from collections import Counter
from itertools import product
import math

import numpy as np
from scipy.special import log_expit

from panels import P, NAMES, PANELS


def check_selection(dev, f):
    assert not dev["audit_opened"] and not f["audit_opened"]
    blocks = set(product((p["name"] for p in PANELS), P["development"]["worlds_or_seeds"]))
    assert len(dev["records"]) == len(NAMES) * len(blocks)
    candidates = []
    for name in NAMES:
        rows = [r for r in dev["records"] if r["name"] == name]
        assert {(r["panel"], r["seed"]) for r in rows} == blocks
        grid = [0] if name == "prior" else P["training"]["epochs"]
        assert all(set(r["history"]) == set(map(str, grid)) for r in rows)
        def mean(field, ep):
            return math.fsum(r["history"][str(ep)][field] for r in rows) / len(rows)
        loss, ep = min((mean("loss", e), e) for e in grid)
        assert f["epochs"][name] == ep
        if name.endswith(".rotate"):
            candidates.append((-mean("auc", ep), loss, name))
    neg_auc, loss, name = min(candidates)
    assert name == f["selection"]
    assert abs(neg_auc + f["dev_auc"]) < 1e-12 and abs(loss - f["dev_loss"]) < 1e-12
    assert all(f[k] == v for k, v in dev["selection"].items())
    assert set(f["seeds"]).isdisjoint(P["development"]["worlds_or_seeds"])


def prepare_masks(train, test):
    u, i = train.x.numpy().T
    a, b = test.x.numpy().T
    keys = tuple(np.unique(x) for x in (u, i))
    uid, mid = ({int(x): j for j, x in enumerate(kk)} for kk in keys)
    rank_a = np.array([uid.get(int(j), -1) for j in a])
    rank_b = np.array([mid.get(int(j), -2) for j in b])
    freq = Counter(i)
    pop = np.array([freq[j] for j in b])
    masks = dict(overall=np.ones(len(a), bool), warm=(rank_a >= 0) & (rank_b >= 0),
                 known_user_only=(rank_a >= 0) & (rank_b < 0),
                 known_movie_only=(rank_a < 0) & (rank_b >= 0),
                 cold_both=(rank_a < 0) & (rank_b < 0),
                 seen_movie_tail=(pop >= 1) & (pop < 6), head=pop >= 51)
    assert len(np.unique(test.y.numpy()[masks["warm"]])) == 2 and masks["warm"].sum() >= 500
    assert np.all(sum(masks[k].astype(int) for k in
                      ("warm", "known_user_only", "known_movie_only", "cold_both")) == 1)
    return keys, masks, rank_a == rank_b


def roc(y, scores):
    # Probability of a positive beating a negative. Count tied scores as half.
    negatives = np.sort(scores[y == 0])
    positives = scores[y == 1]
    if not len(negatives) or not len(positives):
        return None
    left = np.searchsorted(negatives, positives, side="left")
    right = np.searchsorted(negatives, positives, side="right")
    return float((left + right).sum() / (2 * len(negatives) * len(positives)))


def errors(y, z):
    return -log_expit((2 * y.astype(float) - 1) * z.astype(float))


def differences(saved, y, predictions, masks, alias):
    results = []
    scores = predictions[0]
    losses = [errors(y, v) for v in predictions]
    assert set(saved) == set(masks) | {"aliased"}
    for part, mask in dict(masks, aliased=alias).items():
        item = saved[part]
        assert item["n"] == int(mask.sum()) and item["positive"] == int(y[mask].sum())
        auc = roc(y[mask], scores[mask])
        assert (item["auc"] is None) == (auc is None)
        if auc is not None:
            results.append(abs(auc - item["auc"]))
        if not mask.any():
            assert item["loss"] is None
            continue
        results.append(abs(float(losses[0][mask].mean()) - item["loss"]))
        if part in ("overall", "warm"):
            for j, key in enumerate(("remove_user", "remove_movie"), 1):
                delta = float((losses[j][mask] - losses[0][mask]).mean())
                results.append(abs(delta - item[key]))
    assert np.isfinite(results).all() and max(results) < 1e-12
    return max(results)


def check_address(m, addr, keys):
    if not addr:
        assert not hasattr(m, "book")
        return
    nu, ni = map(len, keys)
    kind, budget, _ = m.name.split(".")
    ceiling = sum((k := math.ceil(n ** .5)) + math.ceil(n / k) for n in (nu, ni))
    choices = []
    for d in range(1, min(nu, ni) + 1):
        q = {"partial": math.ceil(nu / d) + math.ceil(ni / d),
             "alias": math.ceil(max(nu, ni) / d), "offset": math.ceil((nu + ni) / d)}[kind]
        if q + d <= ceiling:
            choices.append((q + d, d))
    total, d = (min if budget == "compact" else max)(choices)
    assert (m.book.q.num_embeddings, m.book.r.num_embeddings) == (total - d, d)
    offset = nu if kind == "offset" else 0
    shift = math.ceil(nu / d) if kind == "partial" else 0
    users = set(divmod(x, d) for x in range(nu))
    movies = {((x + offset) // d + shift, (x + offset) % d) for x in range(ni)}
    assert len(users) == nu and len(movies) == ni
    shared = [len({k[j] for k in users} & {k[j] for k in movies}) for j in (0, 1)]
    assert addr == dict(m=d, q=total - d, item_offset=offset, item_q_shift=shift,
                        physical_rows=total, independent_rows=ceiling, common_q=shared[0],
                        common_r=shared[1], common_pairs=len(users & movies),
                        user_ids=nu, movie_ids=ni, within_field_collisions=0)


def check_intervals(users, table, selected, saved):
    unique = np.unique(users)
    order = np.argsort(users, kind="stable")
    starts = np.flatnonzero(np.r_[True, np.diff(users[order]) != 0])
    n = np.diff(np.r_[starts, len(order)])
    assert len(unique) == len(n)
    rng = np.random.default_rng(107399)
    weights = rng.multinomial(len(n), np.ones(len(n)) / len(n), size=2000)
    den = weights @ n
    maximum = 0.
    assert set(saved) == set(table) - {selected}
    for ref, info in saved.items():
        diff = np.mean(np.array(table[selected]) - np.array(table[ref]), axis=0)
        by_user = np.add.reduceat(diff[order], starts)
        dist = (weights @ by_user) / den
        actual = [diff.mean(), *np.percentile(dist, [2.5, 97.5])]
        expected = [info["delta"], *info["interval95"]]
        error = float(np.max(np.abs(np.subtract(actual, expected))))
        assert error < 1e-12
        maximum = max(maximum, error)
    return maximum


def check_gates(rows, f, assessed):
    decision = True
    absolute = Counter({k: 0 for k in NAMES})
    viable = {k for k in NAMES if k.endswith(".plain")}
    keys = sorted(product((p["name"] for p in PANELS), f["seeds"]))
    assert len(assessed["checks"]) == len(keys) and len(rows) == len(keys) * len(NAMES)
    c = f["selection"]
    for j, (panel, seed) in enumerate(keys):
        g = {r["name"]: r for r in rows if (r["panel"], r["seed"]) == (panel, seed)}
        assert set(g) == set(NAMES)
        def quality(k, field="auc", part="overall"):
            return g[k]["metrics"][part][field]
        speed = {k: v["time"]["qps"] for k, v in g.items()}
        b = {k: v["bytes"] for k, v in g.items()}
        for k in NAMES:
            if b[k] <= b["full"] * .85 and quality(k, "loss") <= quality("full", "loss") + .002:
                absolute[k] += 1
            if k.endswith(".plain"):
                sharing = dict(bytes=b[k] <= b["qr_add"] * .9, speed=speed[k] >= speed["qr_add"] * .8,
                               auc=quality(k) >= quality("qr_add") - .005,
                               warm=quality(k, part="warm") >= quality("qr_add", part="warm") - .005,
                               loss=quality(k, "loss") <= quality("qr_add", "loss") + .002)
                assert assessed["sharing"][k][j] == sharing
                if not all(sharing.values()):
                    viable.discard(k)
        matched = {c.rsplit(".", 1)[0] + "." + op for op in ["plain", "gain", "film", "block"]}
        options = matched | {k for k in g if k not in {"full", "prior"} and not k.endswith(".rotate")
                             and b[k] <= b[c] * 1.01}
        def order(k):
            return -quality(k), quality(k, "loss"), b[k], k
        best, pair = min(options, key=order), min(matched, key=order)
        test = assessed["checks"][j]
        assert (test["panel"], test["seed"], test["reference"], test["matched"]) == (panel, seed, best, pair)
        fields = {k: quality(c, k) - quality("full", k) for k in ("remove_movie", "remove_user")}
        assert test["field_delta"] == fields
        assert test["matched_gain"] == quality(c) - quality(pair)
        assert test["auc_gain"] == quality(c) - quality(best)
        assert test["speed_ratio"] == speed[c] / speed[best]
        warm = quality(c, part="warm") - quality("full", part="warm")
        assert test["warm_gain"] == warm
        gates = dict(auc=quality(c) >= quality(best) + .005, warm=warm >= -.005,
                     storage=b[c] <= b["full"] * .85, speed=speed[c] >= speed[best] * .8,
                     loss=quality(c, "loss") <= quality("full", "loss") + .002,
                     fields=all(abs(v) <= .002 for v in fields.values()))
        assert gates == test["gates"]
        decision &= all(gates.values())
    assert assessed["decision"] == ("PROMISING" if decision else "FAIL")
    assert assessed["absolute_counts"] == dict(absolute)
    assert set(assessed["absolute_pass"]) == {k for k, n in absolute.items() if n == len(keys)}
    assert set(assessed["sharing_pass"]) == viable
    return assessed["decision"]
