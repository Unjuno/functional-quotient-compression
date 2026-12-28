# MA-1129

H (hypothesis) One full local exception rescues a rank-two dynamic tone controller while preserving control bandwidth savings.

T (facts) 30 D7000 and D40 training captures, 15 D90 test. Seeds 112901–112903. All 90 input TIFF hashes distinct from MA-1126 and MA-1127. Mean PSNR under clean input and synthetic vignette with exposure stress.

|Controller|Clean|Stress|Model B|Control bits|CPU µs|
|---|---:|---:|---:|---:|---:|
|View|15.213|13.109|4860|1416|41.2|
|Random exception|14.419|12.503|4860|1416|35.7|
|Rank two|16.249|13.749|3652|1024|33.0|
|Rank four|16.820|14.003|3844|2048|30.5|
|Full|16.865|14.000|3660|6144|30.0|
|Global|16.296|13.700|3660|384|34.5|

D (interpretation) FAIL for this screen. Full wins clean and stress over View in every seed. Even removing the exception improves both means. Rank four reduces transient bits threefold with a .045 dB clean mean deficit but costs 184 more persistent bytes. No speed gain established.

C (alternative) The brightest deviation may be scene content. Seed 112902 accounts for substantial variation. Rank four clean deficit reaches .177 dB on that seed, so average proximity does not imply equivalence.

U No mobile device connected. Native PQDynamicISP, LPIPS, independent captures beyond these reused scenes and production resolution remain untested. CPU proxy cannot settle mobile adoption.
