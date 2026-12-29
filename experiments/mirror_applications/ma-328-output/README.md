# MA-328 | Task-dependent TT ranks

PA36 motivates low-rank TT adaptation. All four domains use prefixes of common outer factors and private compact middle cores. Oracle ranks match the teacher in the aligned condition. Reversing the schedule controls total bytes and work. Fixed-rank models train at final size throughout. The stress teacher uses independent dense matrices.

Run python source/bench.py development then fresh on CPU PyTorch. The 128-byte header stores the schedule. All payloads include a frozen 16×16 embedding. Each timed token contracts one selected train, with 16r² + 256r assembly MACs and 256 projection MACs. Timing averages domain medians including lookup and softmax. Collapse uses the best single head on held-out targets. The study does not learn the schedule.
