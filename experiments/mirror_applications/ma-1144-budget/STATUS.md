# MA-1144

H (hypothesis) Four-step refresh preserves tracking while reducing online computation and output traffic.

T (facts) Seeds 114401–114403, 288 episodes per configuration, four physical changes each. No overspeed events.

|Estimator|Period|Return|Recovery steps|Success %|CPU µs|
|---|---:|---:|---:|---:|---:|
|RMA analogue|1|-.11987|5.53|56.94|2.95|
|RMA analogue|2|-.12067|5.56|56.60|2.25|
|RMA analogue|4|-.12230|5.76|56.94|1.62|
|RMA analogue|8|-.12641|5.99|56.94|1.32|
|Explicit ID|1|-.12046|5.13|55.90|2.04|
|Explicit ID|4|-.12258|5.31|56.25|1.76|
|Rank one|4|-.11535|5.52|67.71|1.39|
|Constant|0|-.12421|4.74|56.60|.50|

D (interpretation) NOT ESTABLISHED. Period four meets return and recovery tolerances. Observer linear FLOPs drop from 155648 to 38912 and logical outputs from 2048 to 512 bytes. CPU time decreases in all seeds. Both models cost 1440 bytes. Working state increases from 64 to 72 bytes. Ring writes remain 2048 bytes and persistent cache writes increase from zero to 512. No persistent write saving.

C (alternative) Rank one already performs better at period four with 1372 bytes. The held diagonal shifts align with its fixed direction. Refresh scheduling is available to simpler methods too. Timing variation is substantial.

U No native replication or measured energy. Scalar speed tracking only. No extrapolation to hardware.
