# MA-1019

H (hypothesis) Order addresses beat fixed and native ordered controls on complementary gate compositions with lower storage than independent and fewer attempts than postselection.

T (fact) Seeds 101901–03, 16 held circuits per seed, six Pauli inputs and three observables. 256 accepted shots per setting. Sign accuracy scored only on absolute ideal expectations at least .2.

|method|bytes|accuracy|expectation MAE|attempts|host us|
|---|---:|---:|---:|---:|---:|
|fixed XY|160|.9553|.1368|73728|34.44|
|native order|164|1|2.42e-8|73728|22.90|
|independent|384|1|2.42e-8|73728|64.43|
|coherent|384|1|2.42e-8|295241|2439.00|
|Mirror|164|1|2.42e-8|73728|40.85|

D (interpretation) FAIL. Noncommuting order changes improve accuracy against fixed XY but native order dispatch matches Mirror bitwise in decoded expectations at equal bytes. Uniform selection requires about four attempts per success.

C (hypothesis) If all branches are requested together, reusing other address outcomes could reduce waste. This protocol models a specific requested output.

U (unknown) Physical memory initialization, gate noise and compiled device schedules.
