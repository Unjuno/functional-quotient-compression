"""Shared exact spatial moments. The deployment does not read the teacher projection."""
from pathlib import Path
from time import perf_counter
import torch
from torch.nn import functional as F

from common import (ROOT, WORK, read, dump, get, digest, check, git, compact, write, versions, setup)
from shared import (TRACE as HEAD_LOG, DEST as HEAD_FILES, verify_freeze, PAID, paid)
from factors import Calibrator, fit_coeff
from model import Generator, D, S, H, pack

HERE = ROOT/"mean_filter"
LOG = HERE/"runs"
TARGET = WORK/"mean_filter"
SPEC = get(HERE/"PROTOCOL.json")
NAMES = SPEC["controls"]
MAPPING = {"native":"native", "rank8":"rank_r", "rank11":"rank_equal",
           "mirror":"mirror","free":"ls_map","compiled":"compiled"}


def matched():
    verify_freeze()
    return get(check(HEAD_LOG/"AUDIT.json",
                     "e4967a03aab4555e0ce0c9935ca0dd7fcc5cb3707c566631b30f21e9d32bc21c"))


def paid_parent(row):
    if row["file"] == "compiled.st":
        return check(HEAD_FILES/row["file"], row["sha256"])
    return paid(row)


def spatial_direction(tag, side=16):
    if tag == "dc":
        return torch.ones(side*side)
    if tag == "ac":
        s = 1.-2.*(torch.arange(side)%2)
        return torch.outer(s, s).flatten()
    raise ValueError("unknown spatial moment")


def coefficient(x, direction):
    # x has the spatial axis next to the output channel.
    return (x*direction.reshape(-1,1)).mean(-2)


def factorize(teacher, atoms, direction, out_dim=D):
    d = direction.double().reshape(-1,1)
    a = atoms.double().reshape(len(atoms),-1,out_dim)
    centered = a-coefficient(a,d)[:,None,:]*d
    # Teacher is [flattened output, hidden+1]. Project before any evaluation.
    m = teacher.T.reshape(teacher.shape[1],-1,out_dim).double()
    projection = coefficient(m,d).T
    return centered.reshape_as(atoms).float(), projection.float()


def add_moment(w, moment, sign):
    return (w.reshape(len(w),-1,moment.shape[1]) + moment[:,None,:]*sign[:,None]).reshape_as(w)


def export_variant(path, name, base, teacher):
    tag = name.split("_")[-1]
    direction = spatial_direction(tag)
    full = torch.cat([teacher.s["weight"],teacher.s["bias"][:,None]],1).double()*.01
    atom, proj = factorize(full, base.s["atom"], direction)
    state = {**base.s,"atom":atom, "moment_weight":proj[:,:-1],"moment_offset":proj[:,-1]}
    return pack(path, name, state, base.ctx.state_dict(), direction=tag,
                rank=len(atom), affine="native-spatial-average", axis="channel-last")


class Projected(Generator):
    def __init__(self,path):
        super().__init__(path)
        self.sign = spatial_direction(self.spec["direction"])

    def __call__(self, nm):
        h,bias = self.ctx(nm)
        s = self.s
        code = F.linear(h,s["code"],s["offset"])
        rank = len(s["atom"])
        w = code[:,:rank]@s["atom"]
        if "map" in s:
            second = (code[:,rank:]@s["atom"]).reshape(-1,D)
            w = w+(second@s["map"].T).reshape(len(nm),-1)
        area = F.linear(h,s["moment_weight"],s["moment_offset"])
        return add_moment(w,area,self.sign),bias


def prepare(dest):
    start = perf_counter()
    source = matched()
    dest.mkdir(exist_ok=True,parents=True)
    files = {m:source["generators"][parent] for m,parent in MAPPING.items()}
    native = Generator(paid_parent(files["native"]))
    cal = Calibrator(paid_parent(files["native"]))
    files["rank9"] = pack(dest/"rank9.st","rank9",fit_coeff(cal.mat,cal.atoms[:9]),cal.ctx,rank=9)
    for name in NAMES:
        if name in files:
            continue
        base = name.split("_")[0]
        gen = Generator(paid_parent(files[base]))
        files[name] = export_variant(dest/(name+".st"), name, gen, native)
    assert set(files) == set(NAMES)
    return dict(experiment_id="MA-1079",amendment="AM-04",fresh_opened=False,files=files,
                calibration_digest=cal.facts["sha256"],prep_wall_s=perf_counter()-start,
                environment=versions())


def load_models(files, dest):
    result = {}
    for m,row in files.items():
        path = paid_parent(row) if m in MAPPING else check(dest/row["file"], row["sha256"])
        assert path.stat().st_size == row["bytes"]
        result[m] = (Projected if "_" in m else Generator)(path)
    return result


def hashes():
    return {str(p.relative_to(ROOT)):digest(p) for p in sorted([
        HERE/"PROTOCOL.json", LOG/"PREPARED.json", HEAD_LOG/"AUDIT.json",
        *HERE.glob("source/*.py"), *HERE.glob("tests/*.py")])}


def freeze():
    key = HERE/"FREEZE.json"
    if key.exists() or (LOG/"AUDIT_OPENED.json").exists():
        raise RuntimeError("preparation already closed")
    matched()
    if git("status","--porcelain","--","mean_filter/source","mean_filter/tests",
           "mean_filter/runs/PREPARED.json","mean_filter/PROTOCOL.json"):
        raise RuntimeError("uncommitted preparation")
    write(key,dict(experiment_id="MA-1079",amendment="AM-04",fresh_opened=False,
                   revision=git("rev-parse","HEAD"),environment=versions(),hashes=hashes()))


def sealed(open_now=False):
    key = HERE/"FREEZE.json"
    f = get(key)
    if f["hashes"]!=hashes() or f["environment"]!=versions() or f["fresh_opened"] is not False:
        raise RuntimeError("AM-04 freeze mismatch")
    if git("show","HEAD:./mean_filter/FREEZE.json") != key.read_text().strip():
        raise RuntimeError("uncommitted AM-04 freeze")
    marker = LOG/"AUDIT_OPENED.json"
    if open_now:
        with marker.open("x") as out:
            out.write(compact({"revision":git("rev-parse","HEAD"), "freeze":digest(key),
                               "amendment":"AM-04","fresh_opened":True})+"\n")
    record = get(marker)
    assert record["freeze"]==digest(key) and record["fresh_opened"] is True
    return record


if __name__ == "__main__":
    setup()
    if (HERE/"FREEZE.json").exists():
        raise RuntimeError("preparation closed")
    with torch.inference_mode():
        info = prepare(TARGET)
        write(LOG/"PREPARED.json",info)
        print({k:v["bytes"] for k,v in info["files"].items()})
