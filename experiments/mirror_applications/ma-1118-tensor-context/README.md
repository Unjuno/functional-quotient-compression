# MA-1118 | Tensor context operators

Prepare PyKEEN Nations following MA-1123. Use CPU PyTorch.

```bash
ln -sfn ../ma-1123-kg-private/data data
sha256sum -c ../ma-1123-kg-private/sources.sha256
export PYTHONPATH=source:../ma-1116-domain-rotate/source:../ma-1123-kg-private/source OPENBLAS_NUM_THREADS=1
python source/tensor.py development
python source/tensor.py fresh
python -m unittest discover -s tests
```

Remove the prefix rel and trailing digits for family grouping. Independently shuffle relation families and entity assignments across four blocks. Mask any candidate with either endpoint in the block assigned to its family. Thus both directions are excluded from BCE, including negatives. Rank both endpoints with all other known positives filtered. This holds out combinations, with other relations potentially still training each entity. All held facts retained even for relations without remaining positives.

PA384 TuckER and PA383 ComplEx use 16 real entity coordinates. Each context model expands two learned coefficients into four. View uses cosine and sine, gain concatenates the code with its regional rescaling and add concatenates the code with regional coefficients. Context follows candidate head geography from MA-1116. Model costs include every core slice and group lookup. CPU score rates cover 10780 candidates before filtering, with 200 Adam steps at .03 per fit. Direct TuckER builds relation matrices while context scoring mixes four complete slice score matrices.
