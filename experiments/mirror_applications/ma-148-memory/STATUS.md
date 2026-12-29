# MA-148
H Paired rotations improve aligned recall by .01 vs fused relative rotation at no higher bytes.
T [148011, 148012, 148013]. Aligned paired 96.517% vs fused 96.517%, 33920 vs 33408 B. Private paired recall 1.009%. Aligned queries/s {'mirror': 1337165, 'full': 3279671, 'query': 1522052, 'document': 2158026, 'fused': 2950549, 'map': 2285174, 'walsh': 1943866}.
D FAIL on aligned.
C Dot scores depend only on the relative rotation. Dropping either transform without composing them is an inadequate control.
U Input-dependent transformations and nonlinear scoring.
