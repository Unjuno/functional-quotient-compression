"""Cell reductions and gates for the locked task-region panel."""
import numpy as np
from sklearn.metrics import roc_auc_score

from data import P
from model import METHODS, PRIMARY


def metric(y, score):
    y = np.asarray(y,dtype=np.int64)
    z = np.asarray(score,dtype=np.float64)
    assert set(y).issubset({0,1}) and len(y)>0 and np.isfinite(z).all()
    return dict(n=len(y),positive=int(y.sum()),
                loss=float(np.logaddexp(0,z*(1-2*y)).mean()),
                auc=float(roc_auc_score(y,z)) if 0<y.sum()<len(y) else None)


def quality(panel,pred):
    cells = {}
    for r in range(3):
        for t in range(3):
            keep = (panel.r==r) & (panel.y[:,t]>=0)
            if keep.any():
                cells[f"{r}{t}"] = metric(panel.y[keep,t].numpy(),pred[keep,t].numpy())
    return summarize(cells)


def summarize(cells):
    result = {"cells":cells}
    for equal,name in [(True,"held"),(False,"seen")]:
        rows = [v for k,v in cells.items() if (k[0]==k[1])==equal]
        if rows:
            result[name] = {}
            for k in ("auc","loss"):
                values = [r[k] for r in rows]
                result[name][k] = float(np.mean(values)) if None not in values else None
    return result


def choose(records):
    def score(e):
        rows = [r["history"][str(e)]["seen"]["loss"] for r in records if r["method"]=="native"]
        assert len(rows) == len(P["development"]["seeds"])
        return np.mean(rows), e
    return min(P["development"]["epochs"],key=score)


def assess(records):
    checks = []
    for seed in P["fresh"]["seeds"]:
        a = {r["method"]:r for r in records if r["seed"]==seed}
        assert set(a)==set(METHODS)
        metrics = {m:v["metrics"] for m,v in a.items()}
        if any(r["held"]["auc"] is None for r in metrics.values()):
            return dict(decision="NOT ESTABLISHED",reason="single-class held cell")
        mirror = metrics["mirror"]
        native = metrics["native"]
        best = min((m for m in PRIMARY if m!="mirror"),key=lambda m:metrics[m]["held"]["loss"])
        gain = metrics[best]["held"]["loss"] - mirror["held"]["loss"]
        zero = a["mirror"]["ablations"]["both"]["metrics"]["held"]["loss"] - mirror["held"]["loss"]
        quality_diff = {k:mirror["cells"][k]["auc"] - native["cells"][k]["auc"]
                        for k in ("00","11","22")}
        fallback_diff = {k:mirror["cells"][k]["loss"] - metrics["cart6"]["cells"][k]["loss"]
                         for k in ("00","11","22")}
        qps = a["mirror"]["time"]["qps"]/a["native"]["time"]["qps"]
        gates = dict(best_loss=gain>=.005,zero_loss=zero>=.002,
                     held_auc=min(quality_diff.values())>=-.02,
                     fallback_loss=max(fallback_diff.values())<=.02,
                     seen_loss=mirror["seen"]["loss"]<=native["seen"]["loss"]+.02,
                     bytes_cart=a["mirror"]["bytes"]<=.9*a["cart6"]["bytes"],
                     bytes_native=a["mirror"]["bytes"]<=1.05*a["native"]["bytes"],
                     throughput=qps>=.60)
        checks.append(dict(seed=seed,best=best,loss_gain=gain,zero_gain=zero,
                           delta_auc=quality_diff,delta_loss=fallback_diff,qps_ratio=qps,gates=gates))
    return dict(decision="PROMISING" if all(all(r["gates"].values()) for r in checks) else "FAIL",
                checks=checks)


def held_losses(panel,score):
    y = panel.y.numpy()
    r = panel.r.numpy()
    ix = (np.arange(len(r)),r)
    return np.logaddexp(0,score.numpy().astype(np.float64)[ix]*(1.-2*y[ix]))


def bootstrap(test, loss):
    # Average paired loss contributions across seeds before resampling users.
    users, ix = np.unique(test.x[:,0].numpy(),return_inverse=True)
    reg = test.r.numpy()
    rng = np.random.Generator(np.random.PCG64(107199))
    weights = rng.multinomial(len(users),np.ones(len(users))/len(users),size=2000)[:,ix]
    masks = np.stack([reg==r for r in range(3)],1).astype(np.float64)
    size = weights @ masks
    keep = (size>0).all(1)
    assert keep.sum()>0
    loss_means = {m:np.mean(v,axis=0) for m,v in loss.items()}
    comparisons = {}
    for m,v in loss_means.items():
        if m=="mirror":
            continue
        diff = loss_means["mirror"]-v
        est = float(((diff @ masks)/masks.sum(0)).mean())
        sample = (((weights[keep]*diff) @ masks)/size[keep]).mean(1)
        comparisons[m] = dict(delta=est,percentile95=np.quantile(sample,[.025,.975]).tolist())
    return dict(users=len(users),requested=2000,retained=int(keep.sum()),
                interpretation="Mirror minus comparator, lower better. Fixed panel and trained initializations.",
                loss=comparisons)
