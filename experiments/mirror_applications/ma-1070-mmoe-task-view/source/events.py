"""Chronological sampled display logs. No post-exposure covariates."""
from dataclasses import dataclass
from datetime import datetime
import numpy as np
import pandas as pd
import torch

from inputs import acquire

START_DEV = int(datetime.fromisoformat("2022-04-18T00:00:00+08:00").timestamp()) * 1000
START_AUDIT = int(datetime.fromisoformat("2022-04-22T00:00:00+08:00").timestamp()) * 1000
COLUMNS = ["user_id", "video_id", "time_ms", "hourmin", "duration_ms", "tab",
           "is_click", "is_like", "is_rand"]


@dataclass
class Events:
    x: torch.Tensor
    y: torch.Tensor
    time: np.ndarray
    pairs: np.ndarray

    def __len__(self):
        return len(self.time)

    def summary(self):
        return dict(rows=len(self), start_ms=int(self.time.min()), end_ms=int(self.time.max()),
                    positives=self.y.sum(0).int().tolist())


def partition(frame, split):
    ts = frame.time_ms
    if split == "train":
        mask = ts < START_DEV
    elif split == "dev":
        mask = (ts >= START_DEV) & (ts < START_AUDIT)
    elif split == "audit":
        mask = ts >= START_AUDIT
    else:
        raise ValueError(split)
    return frame.loc[mask & frame.is_rand.eq(0)]


def encode(frame):
    u, v = frame.user_id.to_numpy(), frame.video_id.to_numpy()
    if not (np.all(v >= 0) and np.all(v < 2**32) and np.all(frame.duration_ms >= 0)):
        raise ValueError("invalid raw feature")
    fields = np.column_stack((u, v % 4096, frame.tab, frame.hourmin // 100,
                              np.minimum(23, np.floor(np.log2(1.0 + frame.duration_ms)))))
    if np.any(fields < 0) or np.any(fields >= [1000, 4096, 15, 24, 24]):
        raise ValueError("feature outside paid schema")
    y = frame[["is_click", "is_like"]].to_numpy(dtype=np.float32, copy=True)
    if not np.isin(y, [0, 1]).all():
        raise ValueError("non-binary label")
    return Events(torch.tensor(fields, dtype=torch.long), torch.from_numpy(y).contiguous(),
                  frame.time_ms.to_numpy(), (u.astype(np.int64) << 32) + v)


def sampled(period):
    gen = np.random.Generator(np.random.PCG64(107070 if period == "early" else 107071))
    selected = []
    for chunk in pd.read_csv(acquire(period), usecols=COLUMNS, chunksize=250000):
        selected.append(chunk.loc[gen.integers(0, 8, len(chunk)) == 0].copy())
    return pd.concat(selected, ignore_index=True)


def early():
    frame = sampled("early")
    tr, dv = (encode(partition(frame, key)) for key in ("train", "dev"))
    assert tr.time.max() < dv.time.min() <= dv.time.max() < START_AUDIT
    return tr, dv
