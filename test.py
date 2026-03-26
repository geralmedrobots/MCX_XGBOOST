import numpy as np

arr = np.array([
    [[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]],
    [[13, 14, 15, 16, 17, 18], [19, 20, 21, 22, 23, 24]]
], dtype=float)

n_trials = 50000

empirical = []
theoretical = []

for lam in arr.ravel():
    samples = np.random.poisson(lam, size=n_trials)
    empirical.append(np.mean(samples) / np.std(samples))
    theoretical.append(np.sqrt(lam))

print(np.column_stack([arr.ravel(), empirical, theoretical]))