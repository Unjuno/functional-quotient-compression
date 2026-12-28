# MA-042
H Shared rotated Q preserves head utility and reduces aligned loss per byte.
T 42011–13. Excess NLL .000785 vs full .002133, hyper .003697, tie .02203, three .05763. Bytes 3584 vs full 4224. Mean removal cost .05887. Eval 5.86 vs 5.92 ms bank. Private .07253 vs full .002062.
D PROMISING for aligned Q. No matched-byte superiority or speed inference.
C Matching the generator denoises four projection observations. Utility can reflect readout dependence as well as routing.
U Learned KV, real NLL and exact byte matching.
