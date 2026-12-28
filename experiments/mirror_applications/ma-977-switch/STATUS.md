# MA-977

H (hypothesis) Sparse settings reduce resident switching energy and increase throughput versus change-aware full storage.

T (fact) Seeds 97701–03, 32 transitions per cycle. Primary eight varying sites, 64 vectors and assumed 1 us settling. All relative matrix errors average .001265.

|method|bytes|writes|host us|modeled M vectors/s|modeled pJ/vector|dwell90|
|---|---:|---:|---:|---:|---:|---:|
|full|4224|64|.388|28.07|462.25|1476|
|aware|4224|8|1.284|37.21|331|972|
|delta|1024|8|1.919|37.21|331|972|
|Mirror|760|8|2.314|37.21|331|972|

D (interpretation) FAIL in the specified model. No dwell can separate methods with identical decoded transitions and identical switch costs. MA-976 and MA-977 both expose the distinction between program compression and actuator savings. Next test precision changes that actually alter the decoded program.

C (hypothesis) External memory bandwidth could favor smaller tables. Host decoding cost could offset savings.

U (unknown) Actual thermal settling, driver energy and hardware break-even.
