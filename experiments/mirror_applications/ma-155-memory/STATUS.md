# MA-155
H Online signed exceptions retain old and new recall within .01 at fewer bytes than exact deduplication and beat signs alone by .02.
T [155011, 155012, 155013]. Final old 96.593%, new 95.247%, gain 8.903% vs signs only. 45268 vs dedup 131588 B. Private 131620 vs full 131200 B. Aligned queries/s {'mirror': 3191533, 'full': 3910989, 'latest': 3321527, 'dedup': 3050103, 'sign': 3015291, 'map': 2425255, 'walsh': 2401302}.
D PROMISING on aligned.
C Ordinary sign coding with exact exceptions is identical. Independent writes exceed full storage.
U Unknown task routing and learned continual updates.
