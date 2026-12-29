# MA-102
H Temperature SiLU beats reciprocal input/output scale control by .001 at equal bytes.
T [102011, 102012, 102013]. temperature aligned excess 0.000894113 vs equivalent gate 0.000894113. Both 1408 B. 200 full batch Adam updates. Mean eval 0.095 vs control 0.144 ms per 512 inputs across four roles.
D FAIL. Independent excess 0.091514 vs 0.091514.
C Reciprocal scaling gives the same SiLU family. Like MA-101 this is an algebraic reparameterization. Ordering can affect numerical optimization.
U A mixture of distinct nonlinearities may escape single-function scaling. Test against a full coefficient table.
