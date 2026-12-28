# MA-025
H Top-two generated adapters improve recovery beyond generic sparse coding.
T 25011–13. Aligned MSE 7.536e-6 for both generated and explicit dictionary vs dense 2.766e-5 and top-one .006522. Adapter bytes 1232 vs explicit 1744. Mean eval .986 ms generated. Private .06557 vs independent .000768.
D FAIL for distinct quality. Saving comes from omitting eight 4x4 matrices.
C Ordinary sparse coding can regenerate these deterministic matrices at exactly the same bytes. No specific compression benefit over that implementation.
U Learned dictionary, unknown support size and noisy task labels.
