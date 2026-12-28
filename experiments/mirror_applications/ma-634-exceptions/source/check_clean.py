from edit import *

for seed in [63401, 63402, 63403]:
    _, _, y = next(run(seed))
    for m in ["ls", "robust", "mirror2"]:
        err = np.linalg.norm(y - render(fit(m, y)), axis=1) / np.linalg.norm(y, axis=1)
        print(seed, m, err[T].mean(), err[H].mean())
