# MA-975

H (hypothesis) A rank-four code retains native accuracy within two points and saves storage and switch energy.

T (fact) Seeds 97501–03, 16 detector permutations, Adam 120 updates, 32 train and 512 held spots per task. Two fixed plates and one programmable layer, zero repositioning.

|method|bytes|accuracy|changed pixels|CPU us|
|---|---:|---:|---:|---:|
|native|4736|1|63.84|3.20|
|byte|1664|1|63.82|2.87|
|four bit|1152|1|59.91|3.56|
|shared|768|.2568|0|3.79|
|Mirror|1408|.6807|63.87|3.08|
|rank eight|2048|.9436|63.78|3.10|

D (interpretation) FAIL on simulated quality. Four-bit quantization beats rank four on storage, accuracy and changed pixels. It takes longer in this CPU run.

C (hypothesis) Independently optimized phase maps may lack a common linear basis, and centering phases in Euclidean space ignores wrapping. Joint constrained training might change the result.

U (unknown) Full MDR-HDONN, fabrication variation and actual joules.
