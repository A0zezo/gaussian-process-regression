import math
import random

import pytest

from gpr import cholesky, cholesky_solve, fit, log_marginal_likelihood, predict, rbf


def test_cholesky_solves_a_known_system():
    matrix = [[4.0, 2.0], [2.0, 3.0]]
    factor = cholesky(matrix)
    solution = cholesky_solve(factor, [1.0, 2.0])
    # verify A x = b
    assert matrix[0][0] * solution[0] + matrix[0][1] * solution[1] == pytest.approx(1.0)
    assert matrix[1][0] * solution[0] + matrix[1][1] * solution[1] == pytest.approx(2.0)


def test_cholesky_rejects_non_positive_definite():
    with pytest.raises(ValueError):
        cholesky([[1.0, 2.0], [2.0, 1.0]])


def test_kernel_is_one_at_zero_distance():
    assert rbf([1.0, 2.0], [1.0, 2.0], 1.0, 2.0) == pytest.approx(4.0)
    assert rbf([0.0], [1.0], 1.0, 1.0) == pytest.approx(math.exp(-0.5))


def test_interpolates_training_points_with_small_noise():
    points = [[0.0], [1.0], [2.0], [3.0]]
    targets = [0.0, 1.0, 0.0, -1.0]
    model = fit(points, targets, noise=0.001)
    means, variances = predict(model, points)
    for mean, target in zip(means, targets):
        assert mean == pytest.approx(target, abs=1e-2)
    assert max(variances) < 1e-3


def test_variance_grows_away_from_the_data():
    points = [[0.0], [0.1], [0.2]]
    targets = [1.0, 1.0, 1.0]
    model = fit(points, targets, length_scale=0.5, noise=0.05)
    means, variances = predict(model, [[0.1], [5.0]])
    assert variances[0] < variances[1]
    assert variances[1] == pytest.approx(model["signal"] ** 2, rel=0.05)
    assert means[1] == pytest.approx(0.0, abs=0.2)


def test_recovers_a_smooth_function():
    rng = random.Random(0)
    train_x = [[index * 0.2] for index in range(20)]
    train_y = [math.sin(point[0]) + rng.gauss(0, 0.05) for point in train_x]
    model = fit(train_x, train_y, length_scale=0.6, noise=0.05)
    test_x = [[index * 0.1 + 0.05] for index in range(38)]
    means, _ = predict(model, test_x)
    error = math.sqrt(sum((mean - math.sin(point[0])) ** 2 for mean, point in zip(means, test_x)) / len(test_x))
    assert error < 0.15


def test_marginal_likelihood_prefers_a_sensible_length_scale():
    train_x = [[index * 0.2] for index in range(20)]
    train_y = [math.sin(point[0]) for point in train_x]
    scores = {}
    for length_scale in (0.05, 0.6, 10.0):
        model = fit(train_x, train_y, length_scale=length_scale, noise=0.05)
        scores[length_scale] = log_marginal_likelihood(model)
    assert scores[0.6] == max(scores.values())


def test_validation():
    with pytest.raises(ValueError):
        rbf([0.0], [1.0], length_scale=0)
    with pytest.raises(ValueError):
        fit([], [])
    with pytest.raises(ValueError):
        fit([[0.0]], [1.0, 2.0])
    with pytest.raises(ValueError):
        fit([[0.0], [0.0, 1.0]], [1.0, 2.0])
    with pytest.raises(ValueError):
        fit([[0.0]], [1.0], noise=-1)
