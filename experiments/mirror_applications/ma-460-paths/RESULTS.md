# MA-460
H Signed cosine merging 16 to four modules beats unsigned and small-from-start by 5% MSE at <=40% of private bytes and within .001 of private MSE.
T [460011, 460012, 460013]. MSE 0.002111 vs small 0.002111, private 0.008156. Stress 0.123781 vs private 0.008156. 2240 vs private 8320 B. Gate wins 0/3. Means (MSE, stress MSE, bytes, aligned training and inference ms) {'private': (0.0081564, 0.0081564, 8320, 0.2704523, 0.0295057), 'unsigned': (0.3387653, 0.4473321, 2240, 1.542872, 0.0437213), 'small': (0.0021112, 0.1237806, 2240, 1.5477537, 0.043819), 'oracle': (0.0021112, 0.1237806, 2240, 0.2897993, 0.041446), 'mirror': (0.0021112, 0.1237806, 2240, 1.310841, 0.0432167)}
D FAIL for specialization advantage on CPU.
C Shared inputs expose group similarity directly in responses. The same signed partition gives identical pooled regression without private training.
U Disjoint inputs and nonlinear specialization.
