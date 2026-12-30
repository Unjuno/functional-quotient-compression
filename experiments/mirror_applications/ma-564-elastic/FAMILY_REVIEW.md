# Elastic family after MA-563 and MA-564

Fact. MA-563 allocated average width 16 but retained width 24 and dispatched multiple groups. Fixed 16 used 2176 vs 2945 B, lower NMSE and less batch time. MA-564 kept width 32 while removing four gain vectors. The matrices alone cost 3072 B. Even the smallest allowed four-code stream costs 3404 B (140 metadata plus 4 times 48 retained scalars plus matrices), saving only 10.23% from 3792 B. Selecting for validation quality gave 8.69% savings. The ordinary nested control used 3216 B.

Interpretation. Both methods reduce active work without removing the widest physical matrices. The causes of the quality misses may differ. No claim of a general failure of elastic inference.

Redesign. For future combinations, include maximum width in the search, physically slice unused matrix rows and columns, and compare against a fixed model at the same serialized limit. Score loaded dispatch latency separately. For MA-566 keep shared deployment and permanently sliced deployment accounting separate.
