# MA-071
H Signed centroids beat ordinary and product quantization by 10% pooled excess NLL at equal bytes.
T [71011, 71012, 71013]. Signed VQ vs product excess 0.18072 vs 0.17604. Cache 512 vs 512 B. Model 3200 B. Ordinary VQ 0.21649. Mean eval 4.470 vs product 4.558 ms per 128 queries.
IID 0.023496 vs 0.017611. Spike 0.33795 vs 0.33447.
D FAIL on pooled NLL with lower spike error in two of three worlds.
C Product coding selects 16 combinations versus eight signed vectors in the same nibble layout.
U Tight bit packing and online codebook updates are untested.
