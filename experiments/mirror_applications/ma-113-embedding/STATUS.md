# MA-113
H Class rotations improve held-out nats by .01 over domain rotation and cheaper controls with fewer bytes than private lookup.
T [113011, 113012, 113013]. token_class NLL 1.625024 vs best cheap 1.624566 and private 1.629667. Model 9728 vs private 33920 B. 180 Adam steps. Mean eval 0.134 vs rank2 0.058 ms per 384 contexts.
D FAIL. Code 1.10060, math 2.47397, English 1.30050. Domain rotation 1.62457, class gain 1.62593. Tied 1.93998, rank2 1.63021, dense 1.62727.
C Local syntax and the supplied role can explain gains over tying. Cheap adapters may provide similar distinctions.
U Natural corpora, longer contexts, semantic transfer and convergence.
