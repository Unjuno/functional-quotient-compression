# MA-1002

H (hypothesis) Rank-one functional adjustment stays within .002 eV and .02 eV/angstrom of independent corrections, beats shared and sparse force MAE by 10% and reduces storage.

T (fact) Official MACE-MP small, PySCF PBE, BLYP, PBE0 and B3LYP. Seeds 100201–03, 10 fit and 10 held distances each. 240 reference calls including held evaluation. Mean reference cost 5.41 s per world. Shared checkpoint 32,581,838 bytes. CPU features average 154.94 ms per geometry.

|method|extra bytes|energy MAE eV|force MAE eV/angstrom|head us|
|---|---:|---:|---:|---:|
|frozen offset|160|.27497|1.40882|1.64|
|shared|288|.04054|.45362|2.26|
|private|672|.00884|.31324|1.57|
|sparse refit|304|.01192|.33556|2.02|
|rank one|448|.00962|.31628|2.08|
|rank two|608|.00884|.31324|2.21|

D (interpretation) NOT ESTABLISHED. Rank one improves force MAE by 5.75% over sparse, short of 10%. It saves one third of independent adaptation bytes, only .00069% of complete payload. Rank two matches independent within displayed precision.

C (hypothesis) A single bond and related references favor low-dimensional calibration. Sparse refit costs fewer bytes. Low absolute storage gains limit value even where fidelity holds.

U (unknown) Other molecules, larger basis sets, chemical extrapolation, foundation-model tuning and MD stability.
