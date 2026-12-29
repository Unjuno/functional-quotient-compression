# MA-087
H Continuous residual views beat binary skip by .001 pooled excess NLL with same active steps and bytes.
T [87011, 87012, 87013]. Scalar skip excess 0.050443 vs binary 0.24916, generated 0.050749. Both static arms 408 B and 256 MACs. Mean eval 0.138 vs binary 0.115 vs always-on 0.195 ms per 512 inputs. Removing step six adds 0.01072 NLL.
D PROMISING vs binary with known skips. Aligned 1.998e-15, independent 0.10089 vs untied 5.1973e-06.
C Ordinary scalar gating reproduces this result. Negative and fractional teacher gains favor it. Hard masks can be packed more tightly.
U Learned skip placement, optimized kernels and language modeling remain open.
