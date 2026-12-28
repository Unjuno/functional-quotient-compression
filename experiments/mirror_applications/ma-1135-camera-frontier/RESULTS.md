# MA-1135

H (hypothesis) A learned two-axis device basis retains full bias adaptation quality with lower storage.

T (facts) 45 Nikon source images. S7 excluded from source training. Four enrollment and nine test captures. 116 TIFF hashes distinct from MA-1126/27/29/30/32. Seeds 113501–113503. Mean held results.

|Method|B|PSNR|CIE76|CPU µs|
|---|---:|---:|---:|---:|
|Plain|716|13.918|28.710|70|
|EXIF|844|14.556|24.424|85|
|Scene|1036|14.368|26.677|108|
|Local|1036|15.043|25.100|136|
|Full|1100|20.585|17.889|150|
|Tile|876|18.323|24.800|144|
|View|1004|20.678|16.043|164|
|Private|844|16.074|25.971|96|

D (interpretation) NOT ESTABLISHED. Numerical screen met. View removes full from the mean storage and quality frontier. Including time restores full. View reduced color error on all seeds but lost 1.48 dB on seed 113501. Calibration and latent basis cost included.

C (alternative) Regularization or optimization may explain the gain. After evaluation, freezing the initial random basis at 1004 B yielded 19.289 dB and 18.139 CIE76. This supports learning the basis on this sample. No mechanism unique to Mirror established. No-code baselines lack enrollment. Private covers one device.

U New patch positions within previously seen captures. One target phone. CPU proxies only. Missing LPIPS, full scene resolution, matched native architectures, lens calibration and independent confirmation. No ranking of native methods.
