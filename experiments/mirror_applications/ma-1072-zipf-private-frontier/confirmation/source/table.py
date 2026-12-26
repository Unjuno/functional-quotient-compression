"""Export audit records without averaging over users, panels or seeds."""
import csv
import io
import json

from fallback import ROOT
from panel import AUDIT
from data import sha


def render():
    result=json.loads(AUDIT.read_text())
    verify=json.loads((ROOT/"VERIFICATION.json").read_text())
    assert verify["audit_sha256"]==sha(AUDIT)
    stream=io.StringIO()
    rows=[]
    for r in result["records"]:
        base=r["base"]
        extra=r["private"] or {}
        row={k:r[k] for k in ("panel","seed","name","bytes","sha256","logit_sha256")}
        row.update(updates=base["updates"]+extra.get("updates",0),
                   examples=base["examples"]+extra.get("examples",0),
                   train_s=base["train_s"]+extra.get("train_s",0)+extra.get("setup_s",0),
                   fallback_export_ms=r["export_ms"],**r["time"],**r["compute"])
        for key in ("overall","known_user","unknown_user","tail","cold","warm_tail","middle",
                    "upper","head","allocated"):
            for k in ("n","positive","loss","auc","served"):
                row[key+"_"+k]=r["metrics"][key][k]
        rows.append(row)
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    assert len(rows)==90
    return stream.getvalue()


if __name__=="__main__":
    path=ROOT/"RESULTS_CORE.csv"
    text=render()
    if path.exists():
        assert path.read_text()==text
    else:
        path.write_text(text)
    print("90 unique panel/seed/configuration records",sha(path))
