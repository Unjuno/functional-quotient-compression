# MA-1131

H (hypothesis) Affine detector coordinates over four residual modes improve held-camera response recovery and image reconstruction.

T (facts) TESS cameras 1–3 source, camera 4 held out with nine calibration points and 16 disjoint queries. Seeds 113101–113103 vary synthetic scenes and noise only. 100 input hashes verified. Mean relative L2, PSNR and serialized bytes follow.

|Method|Relative L2|dB|Bytes|
|---|---:|---:|---:|
|View|.0730|28.751|19908|
|Constant residual|.0890|28.577|19876|
|Direct PCA|.0946|29.175|3684|
|Source mean|.1665|28.602|17156|
|Bilinear|.0424|29.720|6340|
|Full target|<.000001|29.709|17156|

D (interpretation) FAIL. Bilinear beat View in each seed with 165 vs 182 microseconds mean per image. Full target also costs less. Additional slots cost 48 bytes each. Simulated storage crosses below full at two slots and below bilinear at four. Quality at multiple independent targets is unknown.

C (alternative) Smooth local interpolation may preserve detail missed by global affine coefficients. A fixed regularizer and noisy inputs allow approximate kernels to slightly outperform exact calibration in PSNR. This difference cannot establish superior optics.

U No independent lens replicates, pure optical PSFs, real scene recovery or native OmniLens++ comparison. No broad rejection of latent lens models.
