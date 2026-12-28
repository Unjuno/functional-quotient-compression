# MA-030
H Varying private rank over tasks outperforms uniform rank one at equal storage and a linear generator using the same allocator.
T 30011–13. Aligned MSE adaptive .000240 vs uniform .005391 and permuted .010996 at 3264 adapter bytes. Hyperadaptive .000321 at 3424. Full payload 7360 vs bank4 12416 B. Worst task errors below .00079 vs uniform above .026 in all three worlds. Eval .646 ms vs hyperadaptive .596. Private adaptive .08615 vs bank4 .000764.
D PROMISING on matched heterogeneity. Most gain over uniform comes from allocation. Hyperadaptive also benefits substantially.
C The supplied base and known total rank match the generator. Bank4 and bank5 cannot represent every true delta, which can reach rank seven.
U Unknown rank budget, unmatched teachers and real task losses.
