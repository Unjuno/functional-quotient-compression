# MA-1127

H (hypothesis) Eight rotations improve both directions over equally priced additive and gain codes.

T (facts) Seeds 112701–112703. Three source cameras, 43 captures. D90 excluded from pretraining, four enrollment images, eleven test images. All 116 TIFF hashes distinct. Mean PSNR forward / inverse at 2892 bytes each was 16.76 / 28.39 dB for rotation, 16.71 / 25.94 for addition and 17.40 / 23.45 for gain. Joint time per pair was 254, 125 and 134 microseconds respectively. Gain won forward and rotation won inverse in every seed. No code achieved 14.93 / 25.90 at 2576 bytes. Target-only private achieved 13.10 / 21.05.

D (interpretation) FAIL screen. The inverse improvement comes with a forward deficit and slower evaluation. No general gain. D40 development favored gain over rotation in both directions.

C (alternative) The shared direction code, different device scene distributions and joint loss may shift error between directions. Pixel averages remove fine structure. Unknown near-duplicate scenes remain possible.

U Native Uni-ISP, full-resolution reconstruction, calibrated color and other devices remain unresolved. FiveCam requires manual access. This uses official ParamISP sample pairs without synchronized devices. No native model rejection.
