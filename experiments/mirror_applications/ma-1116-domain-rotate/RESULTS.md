# MA-1116 | FAIL

## H · Hypothesis
Two private phase coordinates per seen relation-region cell beat native RotatE and a geographic head offset by .01 MRR on unseen cells, exceed simple phases and cost fewer bytes than full corrections.

## T · Facts
Seeds 111601–111603 with 54 cells withheld each and 441, 436 and 416 test facts. Mean filtered ranks over splits. Full inference bytes include mappings. CPU rates in million candidate scores per second before filtering.

|Method|MRR|Head|Tail|Hits@10|Bytes|M/s|
|---|---:|---:|---:|---:|---:|---:|
|RotatE|.51859|.49261|.54456|.98224|4704|.558|
|ComplEx|.67232|.68107|.66356|.98059|6464|127.73|
|Offset|.53154|.49262|.57046|.98429|4974|.545|
|Phase|.49761|.47972|.51551|.98344|4846|.514|
|View|.45987|.45153|.46821|.97421|6196|.500|
|Full|.34669|.35204|.34135|.96214|9436|.566|

## D · Interpretation
FAIL. View saves 3240 bytes versus full but trails simpler phase in every split. Head offset improves mean tail MRR over RotatE while head MRR stays almost unchanged. ComplEx costs just 268 bytes more than View and ranks best overall.

## C · Counter-hypothesis
Training-only corrections can absorb information that would otherwise train transferable relation phases. More private state coincides with poorer unseen-cell scores. The effect may also depend on arbitrary fixed coordinate selection.

## U · Limits
Three overlapping partitions of a single graph. Coarse region proxy, no independent cross-domain corpus. Throughput depends heavily on tensor kernels. No claim that private corrections fail for in-domain queries.
