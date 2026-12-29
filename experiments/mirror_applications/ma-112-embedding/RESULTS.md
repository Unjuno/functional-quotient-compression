# MA-112
H Input rotations improve held-out mean bigram NLL by .01 over cheap controls with fewer bytes than private lookup.
T [112011, 112012, 112013]. domain NLL 1.629457 vs best cheap 1.624283 and private 1.626828. Model 9440 vs private 33920 B. 180 Adam steps. Mean eval 0.136 vs rank2 0.061 ms per 384 contexts.
D FAIL. Code 1.10571, math 2.48183, English 1.30083. Tied 1.93611, rank2 1.62453, dense 1.62404.
C Local syntax and the supplied role can explain gains over tying. Cheap adapters may provide similar distinctions.
U Natural corpora, longer contexts, semantic transfer and convergence.
