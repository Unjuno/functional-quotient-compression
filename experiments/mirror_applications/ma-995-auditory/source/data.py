from netCDF4 import Dataset
import numpy as np
from fetch import root


def load(i):
    with Dataset(root / f"{i}.sofa") as f:
        ir = np.asarray(f["Data.IR"][:])
        pos = np.asarray(f["SourcePosition"][:])
        assert ir.shape == (793, 2, 256) and float(f["Data.SamplingRate"][0]) == 48000
    az, el = np.deg2rad(pos[:, :2]).T
    xyz = np.stack([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)], 1)
    return (
        20 * np.log10(np.maximum(1e-7, abs(np.fft.rfft(ir, axis=-1)[..., 2:107])))
    ).astype("<f4"), xyz.astype("<f4")
