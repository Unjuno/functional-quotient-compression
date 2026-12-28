# MA-873 · FAIL

H (hypothesis) — Alternating online inference reduces candidate scoring without sacrificing quality against exhaustive search.

T (fact) — Freeze 73a9dc56. Worlds 87301–03. Twelve supervised primitive fits, 32 episodes per world with 128 held queries each. Three tests and 54 reload checks.

D (fact) — Mean relative RMS at three support counts. Time covers four-shot adaptation for the whole bank.

|Mode|Bytes|1|4|16|ms|
|---|---:|---:|---:|---:|---:|
|Joint|194|.545|.011|.011|1.54|
|Seen only|610|1.241|.946|.779|.41|
|Cartesian|802|.545|.011|.011|1.04|
|SVD|610|.926|1.742|.655|.90|
|Direct|770|.858|.508|.025|.79|
|Mirror|226|1.040|.607|.483|2.87|

D (interpretation) — FAIL. Scoring 24 instead of 32 candidates does not improve measured time. Joint enumeration stores only 194 bytes and matches Cartesian quality. Packing both alternating addresses into one byte could remove its 32-byte disadvantage without fixing error.

C (counter-hypothesis) — Starting from rule zero can lead to a locally consistent but incorrect module. More examples alone leave substantial error.

U — Small synthetic programs with independent factor supervision. No large-search or natural task evidence.
