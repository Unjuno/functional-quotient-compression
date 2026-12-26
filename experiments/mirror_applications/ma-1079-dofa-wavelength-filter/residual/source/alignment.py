"""Post hoc descriptive check of leading correction spatial modes."""
from correction import OUT, CACHE, BASES
from common import check, get, read, write
import torch

data = get(OUT/"runs"/"SUMMARY.json")
facts = {}
for m in BASES:
    row = data["methods"][m]["rank1"]["correction"]
    vec = read(check(CACHE/row["file"],row["sha256"]))[0]["left"].double().flatten()
    const = torch.ones_like(vec)
    facts[m] = abs(float(torch.dot(vec,const) / (vec.norm()*const.norm())))
write(OUT/"runs"/"SPATIAL_ALIGNMENT.json",dict(
    statistic="Absolute cosine of leading spatial singular vector with constant 16x16 field",
    exploratory=True,fit_data="MA-1079 AM-03 known 705nm filter residual at C",values=facts))
print(facts)
