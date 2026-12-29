# MA-132
H Factor offsets retain aligned joint NLL within .001 of explicit PTP at fewer bytes and improve each ablation by .01.
T [132011, 132012, 132013]. Aligned excess 0 vs explicit, gain 20.697 vs best phase or view, 1159 vs 1168 B. Private excess 20.981, TV 0.73928, valid 26.072%. Aligned tokens/s {'mirror': 33828685, 'ptp': 25737872, 'ar': 18241937, 'phase': 3256311365, 'mtp': 2963792, 'view': 28258068}.
D PROMISING on aligned.
C Ordinary additive coding is identical. The ablations remove necessary information on the constructed teacher. This does not establish a synergy on learned tasks.
U Learned branches, richer mixtures and LM latency.
