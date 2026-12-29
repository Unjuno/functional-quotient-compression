# MA-074
H Two physical memory banks with continuous coordinates improve excess NLL by .001 over best hard two-bank grouping within 16 extra model bytes.
T [74011, 74012, 74013]. Affine memory vs hard excess 0.01202 vs 0.02037. Cache 4224 vs 4224 B. Model 3216 B. GQA2 0.023533. Mean eval 0.993 vs hard 0.928 ms per 128 queries.
Aligned 4.5889e-15 vs 0.016535. Private 0.02404 vs 0.024206.
D PROMISING against hard sharing only. Aligned geometry drives the gain.
C Identical to ordinary centered PCA. Independent projections regress in 74011 and improve slightly in 74012 and 74013.
U Learned models, binary packed indices and optimized gather timings.
