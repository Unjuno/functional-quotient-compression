# MA-348 | Joint routing and expert personalization

PA38 and PA02 motivate conditioning both routing and expert functions. Each client has two floats that generate four router biases and sixteen expert output gains through shared linear maps. Split uses two independent codes. Private stores a dense delta per expert plus router biases. All models use the same frozen backbone. Stress separates routing and gain latents.

Run python source/bench.py development and then fresh on single-threaded CPU PyTorch. The 32-client bank includes a 128-byte header and FP32 state. Shared deployment excludes personalized rows. Each refresh serializes one row with a 16-byte header after deployment. These are message sizes for centrally fitted models. No network traffic was generated. MACs count router, experts and weighted sum separately from code projections. Timing includes softmax and gains.
