# MA-140
H Anchor pruning retains top-four mass within .001 with fewer bytes than packed top-four and improves global pruning by .01.
T [140011, 140012, 140013]. Aligned retained 58.433%, deficit 0 vs packed, gain 29.285% vs global, 1283 vs packed 1344 B. Private mass 40.246% vs packed 58.433%. Aligned tokens/s {'mirror': 29482711, 'ptp': 16635090, 'ar': 16981611, 'packed': 31661951, 'mtp': 3257703, 'common': 34008058}.
D PROMISING on aligned.
C Ordinary delta coding is identical. Discarded paths still carry substantial target mass.
U Learned candidate scores and LM latency.
