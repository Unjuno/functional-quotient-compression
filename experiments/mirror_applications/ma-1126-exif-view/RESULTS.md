# MA-1126

H (hypothesis) EXIF-generated residual rotations improve both directions over matched additive and gain conditioning.

T (facts) 45 RAISE training captures. Six unseen S7 ISO64 captures with unseen shutter times. Seeds 112601–112603. A split guard rejected ISO640 before training. See FREEZE.md. Mean forward / inverse PSNR at 4856 B was 16.40 / 20.59 for rotation, 21.93 / 20.42 for addition and 22.81 / 27.98 for gain. Rotation disabled at inference gave 19.48 / 20.90. Base 4096 B scored 21.40 / 20.27. Each query uses 8 EXIF bytes. Rotation took 356 microseconds per paired prediction vs gain 237.

D (interpretation) FAIL screen. Gain beats rotation on both axes. Second consecutive forward loss for paired hidden rotations. Suspend that operator in this pointwise family. Next screen requires spatially varying optics.

C (alternative) Norm preservation before tanh may limit intensity scaling. Inference ablation implicates the learned rotation on this split but cannot separate optimization, distribution shift and geometry. MA-1127 inverse results differed.

U Six samples from one phone, previously used captures with different crops. No native ParamISP, full resolution or calibrated color result. A future redesign should separate radiometric gains from spatial residuals.
