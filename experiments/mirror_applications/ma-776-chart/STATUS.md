# MA-776 · FAIL

H (hypothesis) — A shared chart matches per-behavior charts while improving transfer over mean and affine directions.

T (fact) — Freeze da1a3352. 64 training prompts, 16 development, 32 new per seed 77601–03. Four directions, 150 updates for learned methods. Three tests, 15 reload checks. All six posthoc chart payload hashes matched.

D (fact) — Mean transfer error relative to target displacement, off-target change relative to unrelated state norm and desired-token logit lift.

|Method|Total B|Adapter B|Error|Off-target|Lift|µs/direction|
|---|---:|---:|---:|---:|---:|---:|
|Identity|168144257|128|1|0|0|.016|
|Mean|168152449|8320|.4924|.0473|.114|.222|
|Affine|168217985|73856|.4940|.0023|.110|.670|
|Independent|168283521|139392|.5034|.0390|.075|2.726|
|Mirror|168185217|41088|.5034|.0390|.075|2.342|

Mirror maximum inverse deviation 1.91e-6. All evaluated forward tanh units exceeded .999 absolute activation for both chart methods. Within-direction shift variation relative to shift norm was below 3.3e-7.

D (interpretation) — FAIL. Sharing saves 98304 B over separate charts while both behave almost like constant offsets. This does not establish useful nonlinear multiplicity.

C (counter-hypothesis) — Large common components in frozen activations may saturate both networks. Centering is a distinct test for MA-777.

U — Final-state proxy, one template family. No free generation, published INNSteer training replication or claim of behavioral reliability.
