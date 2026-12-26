"""Post hoc AM-02. Development dates only. One conditional change per new model."""
import copy
import hashlib
import json
import math
import struct

import numpy as np
import torch
from torch.nn import functional as F
import events
from model import MMoE, payload, restore
import run


class Partial(MMoE):
    def __init__(self, method):
        super().__init__("native")
        self.method = method
        if method == "encoder_only":
            self.encoder2 = copy.deepcopy(self.encoder)
        elif method == "expert_only":
            self.experts2 = copy.deepcopy(self.experts)
        else:
            raise ValueError(method)

    def forward(self, x, intervention="normal", return_gate=False):
        assert intervention == "normal"
        z = self.encoder(x)
        z2 = self.encoder2(x) if self.method == "encoder_only" else z
        outputs, routing = [], []
        for j, features in enumerate((z, z2)):
            bank = self.experts2 if j and self.method == "expert_only" else self.experts
            act = bank(features).reshape(-1, 6, 32).relu()
            gate = self.gates[j](features).softmax(1)
            routing.append(gate)
            outputs.append(self.towers[j](torch.bmm(gate[:, None], act).squeeze(1)))
        logits = torch.cat(outputs, 1)
        return (logits, torch.stack(routing, 1)) if return_gate else logits


def reload_partial(blob):
    n, = struct.unpack("<I", blob[:4])
    header = json.loads(blob[4:n+4])
    model = Partial(header["method"])
    state, offset = {}, 4+n
    for key, shape in header["layout"]:
        cnt = int(np.prod(shape))
        state[key] = torch.from_numpy(np.frombuffer(blob, "<f4",count=cnt,offset=offset)
                                      .copy().reshape(shape))
        offset += 4*cnt
    model.load_state_dict(state,strict=True)
    assert payload(model) == blob
    return model.eval()


def measure():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    tr, dv = events.early()
    dev = json.loads(run.DEV.read_text())
    assert dev["train"] == tr.summary() and dev["dev"] == dv.summary()
    assert run.fingerprint() == dev["fingerprints"]
    results = []
    for seed in run.P["development"]["seeds"]:
        group = {}
        for name in ("native","encoder_only","expert_only","private"):
            torch.manual_seed(seed)
            reference = name in ("native","private")
            m = MMoE(name) if reference else Partial(name)
            opt = torch.optim.Adam(m.parameters(),lr=run.P["training"]["lr"])
            fit_times = [run.train_epoch(m,opt,tr,seed,i) for i in (1,2,3)]
            blob = payload(m)
            reload = restore(blob) if reference else reload_partial(blob)
            pred, _ = run.predict(reload,dv)
            assert torch.equal(pred,run.predict(m,dv)[0])
            metrics = run.quality(dv.y,pred)
            digest = hashlib.sha256(blob).hexdigest()
            if reference:
                saved = next(r for r in dev["records"] if r["seed"]==seed and r["method"]==name)
                assert saved["payload_sha256"] == digest
                assert saved["history"][2]["metrics"] == metrics
            group[name] = dict(bytes=len(blob),payload_sha256=digest,metrics=metrics,
                               train_s=sum(fit_times),examples=3*len(tr),updates=3*math.ceil(len(tr)/run.BATCH),
                               dense_macs=6336 if name=="native" else 10944,
                               runtime=run.timed(reload,dv.x[:1024]),roundtrip_exact=True)
            print(seed,name,len(blob),[metrics[k]["auc"] for k in run.TARGETS],flush=True)
        interaction = {k:sum(w*group[m]["metrics"][k]["auc"] for m,w in
                              [("native",1),("encoder_only",-1),("expert_only",-1),("private",1)])
                       for k in run.TARGETS}
        results.append(dict(seed=seed,methods=group,auc_interaction=interaction))
    run.save(run.RUNS/"private_development.json",
             dict(development_only=True,post_hoc=True,endpoint_hashes_match=True,results=results))


if __name__ == "__main__":
    measure()
