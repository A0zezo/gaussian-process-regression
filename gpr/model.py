"""Gaussian process regression with an RBF kernel, solved through a Cholesky factorisation.

A GP is a distribution over functions: the prior says nearby inputs have similar outputs, and conditioning
on data narrows it. In practice that means building the kernel matrix K, adding the noise variance on the
diagonal, and factorising it once with Cholesky. The factor then gives both the predictive mean (one
triangular solve) and the predictive variance (a second), which is the part a plain regression cannot tell
you: where the model has no data, the variance grows back towards the prior.
"""
from __future__ import annotations

import math


def rbf(first, second, length_scale: float = 1.0, signal: float = 1.0) -> float:
    if length_scale <= 0 or signal <= 0:
        raise ValueError("length_scale and signal must be positive")
    squared = sum((a - b) ** 2 for a, b in zip(first, second))
    return signal * signal * math.exp(-0.5 * squared / (length_scale * length_scale))


def cholesky(matrix, jitter: float = 0.0):
    size = len(matrix)
    if any(len(row) != size for row in matrix):
        raise ValueError("the matrix must be square")
    factor = [[0.0] * size for _ in range(size)]
    for row in range(size):
        for column in range(row + 1):
            total = matrix[row][column] - sum(factor[row][k] * factor[column][k] for k in range(column))
            if row == column:
                total += jitter
                if total <= 0:
                    raise ValueError("the matrix is not positive definite")
                factor[row][column] = math.sqrt(total)
            else:
                factor[row][column] = total / factor[column][column]
    return factor


def cholesky_solve(factor, vector):
    size = len(factor)
    if len(vector) != size:
        raise ValueError("vector length does not match the factor")
    forward = [0.0] * size
    for row in range(size):
        total = vector[row] - sum(factor[row][k] * forward[k] for k in range(row))
        forward[row] = total / factor[row][row]
    answer = [0.0] * size
    for row in range(size - 1, -1, -1):
        total = forward[row] - sum(factor[k][row] * answer[k] for k in range(row + 1, size))
        answer[row] = total / factor[row][row]
    return answer


def _as_points(points):
    rows = [list(map(float, point)) for point in points]
    if not rows:
        raise ValueError("no points")
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError("all points must have the same dimension")
    return rows


def fit(points, targets, length_scale: float = 1.0, noise: float = 0.1, signal: float = 1.0, jitter: float = 1e-10):
    rows = _as_points(points)
    values = [float(value) for value in targets]
    if len(rows) != len(values):
        raise ValueError("one target per point")
    if noise < 0:
        raise ValueError("noise must be non-negative")
    size = len(rows)
    kernel = [[rbf(rows[i], rows[j], length_scale, signal) for j in range(size)] for i in range(size)]
    for index in range(size):
        kernel[index][index] += noise * noise
    factor = cholesky(kernel, jitter)
    alpha = cholesky_solve(factor, values)
    return {
        "points": rows,
        "targets": values,
        "factor": factor,
        "alpha": alpha,
        "length_scale": length_scale,
        "noise": noise,
        "signal": signal,
    }


def predict(model, points):
    rows = _as_points(points)
    means = []
    variances = []
    for point in rows:
        cross = [rbf(point, training, model["length_scale"], model["signal"]) for training in model["points"]]
        mean = sum(a * b for a, b in zip(cross, model["alpha"]))
        weights = cholesky_solve(model["factor"], cross)
        variance = model["signal"] ** 2 - sum(a * b for a, b in zip(cross, weights))
        means.append(mean)
        variances.append(max(variance, 0.0))
    return means, variances


def log_marginal_likelihood(model) -> float:
    values = model["targets"]
    alpha = model["alpha"]
    factor = model["factor"]
    data_fit = -0.5 * sum(value * weight for value, weight in zip(values, alpha))
    complexity = -sum(math.log(factor[index][index]) for index in range(len(factor)))
    constant = -0.5 * len(values) * math.log(2 * math.pi)
    return data_fit + complexity + constant
