# MA-1022

H (hypothesis) Joint readout reduces shot and entangling cost beyond native grouping at matched marginal variance.

T (fact) Seeds 102201–03, 32 two-qubit states, 64 repetitions of 256 shots per basis. Bell family means per seed.

|method|shots|CNOT executions|RMS|sum RMS|CPU ms|
|---|---:|---:|---:|---:|---:|
|independent|1572864|3145728|.05255|.09091|8.40|
|local|1572864|3145728|.05255|.09091|6.47|
|Clifford|524288|1572864|.05287|.09187|3.69|
|Mirror|524288|1572864|.05287|.09187|4.17|

D (interpretation) FAIL for specificity. Marginal variance .002778 for every arm. Native grouping matches all statistical and circuit savings at identical 617 bytes. Local compatible tasks also permit threefold reuse. Incompatible single-qubit axes require all three bases in this protocol.

C (hypothesis) Commuting observables and a common eigenbasis explain reuse. Covariance affects sums even at equal marginal variance.

U (unknown) Noise sensitivity of the extra CNOT, larger groupings and device costs.
