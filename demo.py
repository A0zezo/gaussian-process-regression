"""Fit a noisy sine with a GP: predictions, uncertainty, and the length scale chosen by the evidence."""
import math
import random
import time

from gpr import fit, log_marginal_likelihood, predict

rng = random.Random(0)
train_x = [[index * 0.2] for index in range(20)]
train_y = [math.sin(point[0]) + rng.gauss(0, 0.05) for point in train_x]
test_x = [[index * 0.1 + 0.05] for index in range(40)]

print("length scale chosen by the marginal likelihood")
print(f"  {'length scale':>13} {'log evidence':>13}")
best = None
for length_scale in (0.05, 0.1, 0.2, 0.4, 0.6, 1.0, 2.0, 5.0, 10.0):
    model = fit(train_x, train_y, length_scale=length_scale, noise=0.05)
    score = log_marginal_likelihood(model)
    print(f"  {length_scale:>13} {score:>13.2f}")
    if best is None or score > best[1]:
        best = (length_scale, score)

model = fit(train_x, train_y, length_scale=best[0], noise=0.05)
start = time.perf_counter()
means, variances = predict(model, test_x)
predict_seconds = time.perf_counter() - start
error = math.sqrt(sum((mean - math.sin(point[0])) ** 2 for mean, point in zip(means, test_x)) / len(test_x))
print()
print(f"best length scale {best[0]}, test RMSE against the true sine {error:.3f}, predict took {predict_seconds:.4f} s")
print()
print(f"  {'x':>5} {'prediction':>11} {'std':>7} {'true':>7}")
for index in (0, 4, 9, 19, 25, 33, 39):
    point = test_x[index]
    print(f"  {point[0]:>5.2f} {means[index]:>11.3f} {math.sqrt(variances[index]):>7.3f} {math.sin(point[0]):>7.3f}")

far_means, far_variances = predict(model, [[6.0], [10.0]])
print()
print(f"extrapolating: at x=6.0 the mean is {far_means[0]:.3f} with std {math.sqrt(far_variances[0]):.3f}, "
      f"at x=10.0 mean {far_means[1]:.3f} with std {math.sqrt(far_variances[1]):.3f}")
print("  far from the data the mean returns to zero and the std approaches the prior signal of 1.0")
