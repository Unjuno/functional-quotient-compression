# MA-334
H Canonical sorting and byte indices recover all parameter bits, preserve outputs within 1e-4 and use <=20% raw bytes for eight permutation copies with order-independent base.
T [334011, 334012, 334013]. Eight layouts of one function. 6792 vs raw 49280 B, first 6727, factorial 6576. Stress 49352 B. No Mirror-specific savings. Max aligned output delta 9.5367431640625e-07. Means (aligned bytes, stress bytes, aligned encode/decode/forward microseconds) {'factor': (6576, 49325, 375.435, 162.95, 469.488), 'first': (6727, 49287, 238.163, 43.69, 507.708), 'mirror': (6792, 49352, 241.682, 48.662, 470.891), 'raw': (49280, 49280, 4.466, 5.735, 521.371), 'zip': (7098, 7118, 271.03, 59.636, 604.523)}.
D PROMISING for exact coordinate storage only.
C Ordinary permutation metadata already suffices. One changed scalar defeats exact matching.
U Approximate alignment and real checkpoint reuse.
