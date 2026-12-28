# MA-1044
H Mean shift compresses updates while beating native dynamic update time.
T 104401–3, 8 windows each. 11,796,480 checks, zero errors. Mean final bytes dynamic/rebuild 262168, explicit 327832, first 278568, mean 327709. Mean cumulative update ms respectively 2.289, 28.453, .041, .071, .029.
D NOT ESTABLISHED. Mean saves only 123 bytes vs explicit and exceeds native. First displacement saves bytes but does not dominate measured mean update time.
C Positive outliers move the rounded average away from the modal displacement. Exact exceptions then cover almost all keys. The first shift can also be an outlier.
U Robust median, cross-bucket movement and isolated latency.
