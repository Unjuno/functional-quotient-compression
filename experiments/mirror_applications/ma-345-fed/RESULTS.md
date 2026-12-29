# MA-345
H Normalized rank-two PCA midpoint lowers zero-step NMSE by .002 vs linear PCA and learned embedding hypernetwork, within .005 of Fourier fit, <=half dense interpolation bytes. After five steps within .005 of linear PCA.
T [345011, 345012, 345013]. Midpoint NMSE 0.002232, linear 0.004740, hyper 0.005759, Fourier 0.001666. Five steps 0.001430. 1728 vs dense 4224 B. Means (aligned NMSE at 0/1/5 steps, stress zero-step NMSE, bytes, us per 4096 queries) {'dense': (0.00493, 0.003973, 0.0030701, 1.4650706, 4224, 32.1913321), 'fourier': (0.0016663, 0.0013647, 0.0010681, 1.3411062, 1664, 48.3463336), 'hyper': (0.0057589, 0.0046517, 0.003551, 2.2083699, 9088, 42.7413324), 'linear': (0.0047396, 0.0038222, 0.0029525, 1.2412967, 1728, 37.9583325), 'mirror': (0.0022318, 0.0018344, 0.0014303, 1.3782206, 1728, 60.1243325), 'nearest': (0.0816191, 0.0643743, 0.0480531, 1.4302628, 1728, 36.611668)}.
D PROMISING on CPU.
C Known ordering favors circular interpolation. Fourier regression directly encodes the teacher family.
U Unknown metadata and noisy client fitting.
