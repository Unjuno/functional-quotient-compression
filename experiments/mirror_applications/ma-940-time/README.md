# MA-940 | Continuous frame queries
Download https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi (SHA256 45cddc9490be69345cbdab64ca583be65987e864ca408038e648db99e10516cf). Export VIDEO to a raw output path and run
```
ffmpeg -loglevel error -i vtest.avi -vf scale=32:24:flags=area -frames:v 132 -pix_fmt rgb24 -f rawvideo "$VIDEO"
python source/bench.py development
python source/bench.py fresh
```
PA266 motivates the small NeRV-style subpixel decoder. PA267 motivates a content-dependent score table fit by training-frame PCA. Scores alone are needed at inference. No official HNeRV replication. Test frames are accessed only for metrics. Temporal knot spacing is four frames for nearest, linear and Catmull-Rom. Training starts from identical decoder weights and uses matched batch schedules. Known split and layout are decoder constants. Raw blend stores all training frames. PSNR uses pooled unit-range RGB MSE. Smooth measures RMS second-difference error with exact observed neighbors for isolated queries (twice RMS pixel error), and interior second differences within the missing block. MAC per frame covers dense and convolution layers only. Timing includes coordinate evaluation. CPU batches contain 33 or 16 queries. Seeds vary optimization on the same video.
