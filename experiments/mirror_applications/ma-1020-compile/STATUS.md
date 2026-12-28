# MA-1020

H (hypothesis) Initial layout addresses cut modeled error by 5% against default and 1% against matched native search without greater depth.

T (fact) Seeds 102001–03, eight held crossed-entangler circuits, path, ring and star each in CX and CZ bases. All decoded Z expectations agree with ideal within 1e-6.

|method|bytes|modeled error|two-qubit gates|depth|compile s per target|gradient variance|
|---|---:|---:|---:|---:|---:|---:|
|default|544|.13535|8|21|.090|.22121|
|identity|544|.15879|10|24|.079|.20972|
|portfolio|544|.12840|8|21|.243|.22518|
|independent|13168|.12840|8|21|.243|.22518|
|Mirror|544|.12840|8|21|.243|.22518|

D (interpretation) FAIL. Modeled error falls 5.13% versus default, but matched native selection is identical by construction. Shot variance .000361 versus default .000363. The selected compiled bank uses 12928 bytes when fully materialized.

C (hypothesis) Ordinary compiler search and deterministic regeneration explain the gains. MA-1019 and MA-1020 both reduce to native dispatch. Next separate estimating unknown drift from circuit selection and charge calibration samples.

U (unknown) Calibration reliability, real compilation targets, physical noise and optimizer convergence.
