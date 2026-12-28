# MA-1054
H Separate scales improve risk calibration beyond temperature and ordinary split.
T 768 one-step forecasts, seeds 105401–3. Native CRPS .55808, global and family .55635, Mirror and split .55354, empirical .54546. Tail error .04688 for Mirror vs family .05990 and empirical .01406. Coverage .89063, zero crossings. Mirror 29,488,899 bytes, 776 fewer than empirical. Shared CPU forward pipeline 1.762 s per seed.
D FAIL. A small calibration gain versus scalar temperature transfers to ordinary split.
C Quantile sign is the same address as the sign of the standardized Student quantile. The scale tables are identical.
U Multi-step propagation, calendar features and natural series.
