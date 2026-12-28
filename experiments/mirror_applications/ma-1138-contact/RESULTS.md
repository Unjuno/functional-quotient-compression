# MA-1138

H (hypothesis) Separate compact contact and terrain prediction preserves tracking and reduces slip against joint contrastive conditioning.

T (facts) Seeds 113801–113803, 432 rollouts per method. Three unseen contact and terrain pairs. At step 100 both the pair and command change. Success 2/3 for every method, no wheel speed violations.

|Method|Return|Slip %|Recovery s|Bytes|
|---|---:|---:|---:|---:|
|View|-.49566|.929|1.461|1808|
|Contrast|-.50384|.714|1.482|2192|
|Joint|-.49872|1.333|1.475|2192|
|RMA analogue|-.49484|.972|1.460|1872|
|Fixed|-.55509|10.968|1.564|136|
|Feedback|-.51023|27.742|1.354|136|

D (interpretation) FAIL screen. Saves 384 B and improves return in all seeds against contrast, but worse mean slip. The reduction in adapter MACs does not establish a latency gain.

C (alternative) Seed 113802 drives the miss with 1.858 percent vs .597 percent slip. View had less slip in the other two. Tracking aggressiveness may trade against traction. The previous rank truncation failure mechanism cannot explain this result on its own.

U Single simulated wheel. Neither native CoRMA nor quadruped deployment tested. Command reversal confounds recovery time with adaptation. More independent training seeds needed.
