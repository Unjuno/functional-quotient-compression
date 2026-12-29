# MA-114
H Output rotation improves mean heldout NLL by .01 over cheap output adapters and input rotation.
T [114011, 114012, 114013]. output NLL 1.619047 vs best cheap 1.617988 and private 1.620862. Model 9440 vs private 33920 B. 180 Adam steps. Mean eval 0.130 vs rank2 0.073 ms per 384 contexts.
D FAIL. Code 1.09681, math 2.47084, English 1.28949. Input rotation 1.617988, logit bias 1.653785. Tied 1.93211, rank2 1.61920, dense 1.61956.
C Local syntax and the supplied role can explain gains over tying. Cheap adapters may provide similar distinctions.
U Natural corpora, longer contexts, semantic transfer and convergence.
