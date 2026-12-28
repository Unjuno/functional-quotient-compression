# MA-978

H (hypothesis) Bounded residuals save at least 25% versus the smallest qualifying direct program while costing less than site-specific affine ranges.

T (fact) Seeds 97801–03. 32 settings, 64 controls, 2–12 bits. Cheapest mean relative RMS <=.03 at ±.2 radians.

|method|bits|bytes|relative RMS|stress RMS|CPU us|
|---|---:|---:|---:|---:|---:|
|direct|8|2432|.02000|.08066|49.75|
|affine|4|1920|.02165|.08105|37.04|
|Mirror|4|1668|.02572|.08214|47.82|

D (interpretation) PROMISING for nominal bounded variation. All three four-bit residual errors lie between .0254 and .0260. Savings are 31.4% against direct. Full-circle inputs need eight bits in all arms and Mirror costs 2692 versus 2432 direct. With simulated .698 dB loss none of these nominal winners meets .03.

C (hypothesis) Ordinary residual quantization explains the gain. Sharing one range saves 252 bytes against affine at higher error.

U (unknown) Actual calibration precision, drift, controller footprint and energy.
