# MA-989

H (hypothesis) Per-block selection improves net spectral efficiency and modeled bits/J over fixed methods by over 1% on both channel types.

T (fact) Seeds 98901–03. 1024 training and 256 held blocks each, 120 autoencoder updates. Primary 10 dB and 128 symbols. Pairs are ULA / isotropic.

|method|bytes|feedback bits|net bits/symbol|modeled Mbit/J|CPU us|
|---|---:|---:|---:|---:|---:|
|beam|131|4|2.870 / 2.007|28.52 / 19.94|1.53 / 1.28|
|PCA|259|16|1.172 / 1.343|11.44 / 13.11|1.59 / 1.33|
|neural|723|16|1.448 / 1.478|14.12 / 14.42|.68 / 1.45|
|RIS|131|12|2.690 / 2.178|26.39 / 21.37|83.16 / 106.05|
|selector|851|9.01 / 12.34|2.837 / 2.182|27.97 / 21.40|76.45 / 82.59|

D (interpretation) FAIL. Development winners remain strongest fixed policies. At 128 symbols the selector changes ULA rate by +1.51%, -1.14%, -1.90% at 0, 10, 20 dB. Isotropic changes are -.76%, +.17%, -.18%. All 512-symbol differences stay within .32%. Testing 4114 choices on the host consumes a substantial fraction of a 128 us block.

C (hypothesis) The two-bit selector and noisy estimates can erase small gross gains. MA-986 also missed a strong simple baseline. Further temporal experiments should isolate signaling from prediction with matched search work.

U (unknown) RF and baseband energy, realistic pilot estimation, codebook learning, switching and measured channels.
