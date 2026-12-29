# MA-370 | Latency-conditioned supernet

PA52 motivates using a common bank across deployments. On one Intel Xeon Platinum 8573C, measure the bare model at each width and freeze standardized log times. Generate a channel scale and offset from that scalar. Log width is an equal-generator control. Lookup stores corrections independently. Private stores independent matrices for all widths.

Run python source/bench.py development to reprofile or fresh with the committed runs/profile.json for the original targets. CPU PyTorch uses one thread. Reprofiling changes the target coordinates. MAC counts include the two projections. Timing includes slicing and correction. Bank bytes and training time repeat across widths. The preset cap was infeasible since the largest width alone exceeds half the sum. This tests within-device latency conditioning only.
