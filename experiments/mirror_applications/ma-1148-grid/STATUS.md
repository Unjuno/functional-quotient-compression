# MA-1148

H (hypothesis) Source and receiver offsets improve spatial prediction beyond a room intercept and continuous coordinate regression.

T (facts) RWCP e2b and jr2. Seeds 114801–114803. Nine held intersections per configuration per seed. 63 and 47 measured training pairs respectively. Means over six correlated room-split combinations.

|Method|Total B|LSD dB|RT60 error s|Decay dB|CPU µs|
|---|---:|---:|---:|---:|---:|
|View|48424|6.562|.0131|.474|277|
|Spectral only|40744|5.487|.7994|4.449|212|
|Room only|34088|6.472|.0206|.512|274|
|Coordinate ridge|39208|6.477|.0174|.481|269|
|Shared rank four|35592|6.713|.0724|.780|278|
|Nearest|3604988|7.396|.0323|.603|5|

D (interpretation) FAIL. Explicit block scaling sharply reduces decay error in both rooms versus spectral only. It raises LSD in both. Room-only beats View on LSD in both configurations. Phase agreement remains weak.

C (alternative) Scaling after inverse FFT changes the spectrum. Most decay information may come from the room itself. In jr2 the room mean already gives .0093 s RT60 error versus .0099 for View. In e2b the error drops from .0319 to .0163.

U Known rooms only. Channel IDs do not encode actual distances. No native NAF or TA-RIR comparison. RT60 uses a truncated-window proxy and does not establish perceptual fidelity.
