# MA-976

H (hypothesis) Four private overrides per task restore fidelity with at most 16 extra tunable sites and fewer bytes than full.

T (fact) Seeds 97601–03. Results for 32 tasks drawing exceptions from 56 sites, with eight common sites.

|method|bytes|varying sites|relative RMS|CPU us|
|---|---:|---:|---:|---:|
|full|4192|58|.0012|35.89|
|common eight|744|8|.8917|44.50|
|common twelve|1004|12|.8111|36.31|
|one exception|840|31.33|.6826|50.18|
|two|936|47.67|.4354|34.98|
|four|1128|58|.0012|36.66|
|eight|1512|58|.0012|37.93|
|local twelve|1376|58|.0012|35.79|

D (interpretation) FAIL. Four exceptions need 50 extra sites on average. Restricting the pool to 12 yields 20 total sites and .0013 error. Independent phases give 1.4061 error with four exceptions. Random nonunitary targets have a .5404 ideal unitary lower bound. At assumed .1 dB per cell, primary four-exception loss is .699 dB and error .0782.

C (hypothesis) Sparse encoding explains storage savings. Alternative decompositions may reduce the union. MA-975 failed on approximation, this test fails on actuator footprint. Next evaluate actual decoded transitions separately from storage.

U (unknown) Physical power, fabrication, actuator routing and calibrated loss.
