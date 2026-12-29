# MA-068
H Continuous token K decode improves NLL or bytes over two gated score channels.
T [68011, 68012, 68013]. K gated max logit difference 5.36e-07, cache 2176 B both. Model 2704 vs gated 2704 B. Aligned excess NLL Mirror 0, gated 1.036e-15, GQA2 0, MQA 0.01542. Private Mirror 0.06589. Mean eval 0.975 vs gated 0.620 ms per 128 queries.
D FAIL. Rotated keys reduce to two gated score channels before softmax. Both MA-067 and MA-068 admit a fixed two-term expansion.
C The gated implementation uses identical phase information. This rejects execution uniqueness only, with two distinct K roles.
U GPU bandwidth remains open. Redesign around quantized payloads and reconstruction error.
