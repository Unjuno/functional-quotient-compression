# MA-115
H Tying transformed input and output improves mean heldout NLL by .01 over one-sided and cheap shared adapters.
T [115011, 115012, 115013]. joint NLL 1.623211 vs best cheap 1.623755 and private 1.628103. Model 9440 vs private 25728 B. 180 Adam steps. Mean eval 0.167 vs rank2 0.084 ms per 384 contexts.
D NOT ESTABLISHED. Code 1.10079, math 2.47027, English 1.29857. Input rotation 1.623777, output rotation 1.623755. Tied 1.93744, rank2 1.62668, dense 1.62347.
C MA-112 through MA-115 use the same templates. Domain cues predict local punctuation and spacing. Cheap adapters can already encode those cues. Test a different mechanism next.
U Natural corpora, longer contexts, semantic transfer and convergence.
