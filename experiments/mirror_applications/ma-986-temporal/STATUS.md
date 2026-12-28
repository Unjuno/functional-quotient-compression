# MA-986

H (hypothesis) Neural delta feedback beats linear delta and delayed absolute net rates by over 1% below five feedback bits and within one recovery slot of linear.

T (fact) Seeds 98601–03. 128 training and 64 held tracks per seed, 256 slots, Adam 150 updates or least squares. Primary velocity correlation time 16 slots, delay two.

|method|bytes|bits|net bits/symbol|recovery slots|CPU us|
|---|---:|---:|---:|---:|---:|
|absolute|154|6|2.8069|2.304|.014|
|last delta|154|3.199|2.8719|2.304|.249|
|linear delta|170|3.386|3.1318|1.984|.218|
|neural absolute|542|6|3.0619|1.986|.065|
|Mirror|542|3.344|3.1290|1.986|.271|

D (interpretation) FAIL. Mirror reduces feedback against neural absolute but trails linear delta in mean rate. At five-slot delay rates are 2.4094 vs 2.4368. At two-slot correlation and delay they are 2.9878 vs 2.9895.

C (hypothesis) Linear dynamics favor linear prediction. Differential encoding alone explains the gain over the identical neural predictor with absolute reports.

U (unknown) Packet loss, field mobility, nonlinear dynamics and channel estimation costs.
