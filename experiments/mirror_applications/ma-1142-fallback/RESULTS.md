# MA-1142

H (hypothesis) A four-scalar private contact correction improves stressed tracking at less than 15 percent activation while retaining common performance.

T (facts) Seeds 114201–114203. 432 episodes per stratum per policy. Extreme traction .35 during steps 65 through 144. No wheel overspeed failures. Stress results except first return column.

|Policy|Common return|Stress return|Slip %|Activation %|B|
|---|---:|---:|---:|---:|---:|
|Base|-.49248|-.80645|21.55|0|1808|
|View|-.48955|-.75743|1.76|21.41|1824|
|Brake|-.48940|-.76529|5.00|21.72|1808|
|Always|-.86508|-.92214|0|100|1824|
|Gated specialist|-.48955|-.75610|1.12|16.15|1908|
|Solo|-.95536|-.95645|0|100|228|
|RMA analogue|-.49568|-.81035|24.46|0|1872|
|Contrast|-.50416|-.81285|24.19|0|2192|

D (interpretation) FAIL. View beats brake on return and slip in all seeds and uses only 16 additional bytes. Common activation is 2.93 percent, but stressed activation exceeds the budget in every seed. Stress success is zero except RMA at 2.08 percent. Common View success is 66.67 percent.

C (alternative) Reduced slip can come from under-driving. Removing the gate eliminates slip but harms tracking. The stressed reversal leaves limited time for recovery, making terminal success insensitive.

U Single-wheel proxy only. No native RMA or CoRMA adoption evidence. No threshold tuning after evaluation.
