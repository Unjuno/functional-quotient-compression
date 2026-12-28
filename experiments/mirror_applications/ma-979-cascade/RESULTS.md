# MA-979

H (hypothesis) Stage reuse saves at least fourfold storage within .02 extra lossy relative error.

T (fact) Seeds 97901–03, 64 pairs, direct compilation. Primary phase perturbation std .05.

|method|bytes|ideal error|lossy error|CPU us/map|
|---|---:|---:|---:|---:|
|native|2144|.00063|.07743|5.81|
|byte|1120|.01000|.07802|5.05|
|shared|128|1.36023|1.30880|4.31|
|merged|1120|1.32288|1.29709|2.35|
|Mirror|352|.06777|.10116|5.42|

D (interpretation) NOT ESTABLISHED. The .02373 gap misses the .02 margin. Without drift shared stages match native. At .4 drift their lossy error reaches .50839. Two traversals transmit 85.1% at assumed .35 dB per stage, requiring 1.175 times input power for equal output and two serial slots per map.

C (hypothesis) The Cartesian design explains savings. The intermediate Fourier transform prevents trivial merging of phase masks.

U (unknown) Hardware insertion loss, absolute throughput and power, non-Cartesian task distributions.
