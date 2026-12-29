# MA-094
H Thresholded GELU improves aligned excess NLL by .001 vs ordinary role biases at equal bytes.
T [94011, 94012, 94013]. Threshold and bias equal in all six cells. Aligned excess 0.0043203, independent 0.067767. Both 1408 B. 200 full batch Adam updates. Mean eval 0.078 vs bias 0.117 ms per 512 inputs across four roles.
D FAIL. Activation and output variance also match.
C A threshold is a sign-reversed bias. The two models follow equivalent updates from matched initialization.
U Nonlinear changes in activation shape remain open.
