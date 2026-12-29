# MA-152
H Shared int4 keys with sign masks preserve recall within .01 of full at fewer bytes than independent int4 and shared int8.
T [152011, 152012, 152013]. Aligned recall 95.882% vs independent int4 95.882% and fp32 95.915%. 4768 vs 18560 and 131200 B. Shared int8 95.915% at 8864 B. Private other roles 1.649%. Aligned queries/s {'mirror': 2228979, 'full': 3115827, 'ind4': 2383140, 'int8': 2356662, 'tied': 2838056, 'map': 2268710, 'walsh': 2253563}.
D PROMISING on aligned.
C Symmetric quantization commutes with column sign changes. Ordinary packed sign masks reproduce the result.
U Mixed private variation, learned keys and hardware int4 speed.
