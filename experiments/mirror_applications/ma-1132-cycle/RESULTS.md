# MA-1132

H (hypothesis) Signed device coordinates improve cycle error without sacrificing independent directional quality.

T (facts) 31 training and 14 test captures from three Nikon devices. Seeds 113201–113203. 90 TIFF hashes distinct from MA-1126, 1127 and 1129. Mean PSNR and mean absolute cycle error.

|Model|Forward dB|Inverse dB|Cycle|Forward CIE76|Bytes|CPU µs|
|---|---:|---:|---:|---:|---:|---:|
|Signed|19.664|31.942|.05652|21.223|1660|314|
|Unsigned|19.403|31.224|.05738|20.989|1660|307|
|Separate codes|19.578|33.737|.05419|21.286|1708|328|
|Independent|20.969|33.302|.05994|18.568|3064|283|
|Cycle loss|19.387|32.806|.05205|21.088|1660|288|

D (interpretation) FAIL. Signed reduces payload by 45.8 percent but loses over 1.3 dB both ways against independent. Separate directional codes cost 48 extra bytes and improve inverse by 1.80 dB. Cycle training at unchanged storage is stronger on round trips.

C (alternative) Two networks may specialize faster at this budget. Small round-trip error can coexist with a biased color mapping. Signed raw cycle MAE rises from .02838 to .05875 after saturation and quantization. Values .6 and .9 both become .5 so no deterministic inverse can recover both.

U Full-resolution native models, convergence and independent new captures untested. Cycle loss requires extra training compute. This tests a proxy on reused captures with distinct patches.
