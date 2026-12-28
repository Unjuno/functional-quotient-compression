# MA-1023

H (hypothesis) Joint parity matches independent accuracy within two points, beats rank one and postselection by two points and costs fewer bytes.

T (fact) Seeds 102301–03, 256 train and 512 held inputs, 160 Adam steps. 98304 attempts per method and seed. Primary synthetic noise.

|method|bytes|accuracy|accepted|CNOT/attempt|serial depth|CPU ms|
|---|---:|---:|---:|---:|---:|---:|
|independent|227|.92665|98304|2|14|3.43|
|rank one|175|.75846|98304|2|14|3.26|
|postselect|259|.82813|24621|34|72|2.89|
|native grouped|163|.94358|98304|2|14|4.17|
|Mirror|163|.94358|98304|2|14|3.91|

D (interpretation) PROMISING for sharing, no Mirror-specific gain. Each joint shot serves all three tasks. Total ordinary CNOT execution count matches independent under the fixed attempt budget. Ideal accuracies .94444 joint and .92904 independent. CPU times simulate distributions and do not reflect physical shot costs.

C (hypothesis) The product label is determined by the other two, and compatible parity measurements exploit that relation. Ordinary grouped measurement matches exactly.

U (unknown) Unrelated tasks, measurement errors, routing and calibration overhead.
