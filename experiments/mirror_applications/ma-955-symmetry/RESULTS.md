# MA-955

H (hypothesis) Two task coordinates in dense stochastic logits close the private accuracy gap within two points while beating linear rank two and cyclic convolution.

T (fact) Seeds 95501–03, 16 tasks, 64 train and 256 held each, Adam 300 updates. Primary drift .6 means.

|map|bytes|accuracy|shift discrepancy|us/example|
|---|---:|---:|---:|---:|
|private Sinkhorn|4224|.99292|.518|.0468|
|shared|384|.21232|.182|.0366|
|private dense|4224|.99992|.518|.0116|
|cyclic|640|.59147|0|.0205|
|rank two|1024|.40267|.301|.0103|
|Mirror|1024|.54378|.404|.0434|

D (interpretation) FAIL. Cyclic dominates on mean bytes, accuracy and time. Mirror beats matched linear coding but finite Sinkhorn residual .0819 misses .01. Even clean accuracy .622 trails cyclic 1.0.

C (hypothesis) Independent filters may need more task dimensions. Eight normalizations may compound optimization error. Dense coupling alone did not fix MA-954's broader fidelity problem. Next isolate post-training policy compression from discovery.

U (unknown) Longer normalization, task rank sweep and real data transfer.
