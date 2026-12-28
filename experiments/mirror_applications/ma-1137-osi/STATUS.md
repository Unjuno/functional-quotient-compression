# MA-1137

H (hypothesis) Rank two preserves estimated-dynamics control within .005 return and beats simpler strategies.

T (facts) Seeds 113701–113703. 18 source and nine held settings. 432 rollouts per method. No speed-limit violations. Higher return is better.

|Method|Return|Success|Recovery s|Bytes|
|---|---:|---:|---:|---:|
|Dense|-.10680|.583|.772|4564|
|Rank two|-.12757|.479|1.122|4524|
|Rank one|-.12106|.477|1.067|4448|
|Constant|-.09881|.576|.672|712|
|Sparse|-.10920|.595|.778|4492|
|Oracle dense|-.10122|.757|.506|4564|
|Oracle rank two|-.12847|.611|.746|4524|

D (interpretation) FAIL. The 40-byte saving costs .02077 return. With exact physics the gap remains .02725, so estimation error alone cannot explain it. Sparse saves more and retains more quality. Together with MA-1136 this argues against further global context reduction on this task. Move to contact-specific adaptation.

C (alternative) SVD minimizes weight error, which may discard an important torque direction. The constant has higher return than the dense oracle but lower success. Return emphasizes transients and the teacher is not an optimal return bound.

U No native UP-OSI replication, legged hardware or policy fine tuning. Friction estimates and mass errors are reported separately per seed. Privileged rows are diagnostics only.
