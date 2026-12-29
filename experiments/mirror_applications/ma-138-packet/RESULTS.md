# MA-138
H Rank-one slot bias retains explicit joint NLL within .001 and saves bytes vs unrestricted bias while beating tied by .01.
T [138011, 138012, 138013]. Aligned excess 1.0658e-14, gain 0.23364 vs tied, 4304 vs full bias 4480 B. Private TV 0.5806 vs bias 0.5783. Aligned tokens/s {'mirror': 4413864, 'ptp': 5057337, 'ar': 5274783, 'bias': 4639492, 'mtp': 5143345, 'tied': 2618695}.
D PROMISING on aligned.
C Ordinary rank-one bias coding is identical. Independent context-slot interactions cannot be captured by global bias.
U Learned slots and end-to-end LM performance.
