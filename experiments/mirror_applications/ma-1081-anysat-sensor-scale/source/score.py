"""Valid-pixel, equal-cell evaluation. Sites remain the paired resampling units."""

import numpy as np
import torch
from contract import sha


def counts(pred, y):
    assert y.shape == pred.shape and y.ndim == 3
    assert (pred >= 0).all() and (pred < 5).all()
    counts = torch.bincount(
        ((y * 5 + pred) + torch.arange(len(y))[:, None, None] * 25)[y >= 0], minlength=len(y) * 25
    )
    return counts.reshape(len(y), 5, 5).numpy()


def summarize(cm):
    a = np.asarray(cm)
    diag = a.diagonal(axis1=-2, axis2=-1)
    total = a.sum(-1) + a.sum(-2)
    union = total - diag
    iou = diag / np.maximum(1, union)
    f1 = 2 * diag / np.maximum(1, total)
    k = (union > 0).sum(-1).clip(min=1)
    return iou.sum(-1) / k, f1.sum(-1) / k, iou


def facts(cm):
    miou, f1, iou = summarize(cm)
    return {
        "miou": float(miou),
        "macro_f1": float(f1),
        "iou": iou.tolist(),
        "support": int(cm.sum()),
    }


@torch.no_grad()
def predict(head, policy, s, r, z, y, detail=None):
    out = []
    for a in range(0, len(z), 4):
        ix = slice(a, a + 4)
        logits = head(z[ix], s, r, policy, None if detail is None else detail[ix])
        assert torch.isfinite(logits).all()
        out.append(logits.argmax(-1))
    pred = torch.cat(out)
    return counts(pred, y), sha(pred.to(torch.uint8).contiguous().numpy().tobytes())
