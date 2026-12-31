# gaussian-process-regression

Gaussian process regression with an RBF kernel, solved through a Cholesky factorisation. The kernel matrix
plus a noise term on the diagonal is factorised once; the factor then gives the predictive mean with one
triangular solve and the predictive variance with a second. The variance is the part a plain regression
cannot tell you: where the model has no data, it grows back towards the prior.

## Layout

```
gpr/model.py        rbf, cholesky, cholesky_solve, fit, predict, log_marginal_likelihood
tests/test_model.py Cholesky against a known system, interpolation, variance growth, a sine fit, errors
demo.py             a noisy sine, the length scale chosen by the evidence, and extrapolation
```

## Run it

```
python3 -m pytest -q
python3 demo.py
```

## Real output

```
length scale chosen by the marginal likelihood
   length scale  log evidence
           0.05        -22.62
            0.1        -21.60
            0.2        -14.19
            0.4         -0.35
            0.6          5.73
            1.0         12.10
            2.0         15.70
            5.0        -57.75
           10.0       -447.62

best length scale 2.0, test RMSE against the true sine 0.025, predict took 0.0020 s

      x  prediction     std    true
   0.05       0.059   0.034   0.050
   0.45       0.415   0.022   0.435
   0.95       0.782   0.021   0.813
   1.95       0.927   0.020   0.929
   2.55       0.575   0.020   0.558
   3.35      -0.207   0.022  -0.207
   3.95      -0.804   0.053  -0.723

extrapolating: at x=6.0 the mean is -1.310 with std 0.596, at x=10.0 mean -0.041 with std 1.000
  far from the data the mean returns to zero and the std approaches the prior signal of 1.0
```

Tests:

```
........                                                                 [100%]
8 passed in 0.01s
```

## What the numbers say

- The marginal likelihood picks a length scale of 2.0 out of the grid and rejects both extremes hard: -22.6
  at 0.05, where the model cannot explain any correlation, and -447.6 at 10.0, where the kernel matrix is
  nearly all ones and the noise term has to explain everything.
- Test RMSE against the true sine is 0.025, and the predictive standard deviation is about 0.02 inside the
  data, so the model is confident where it should be.
- Extrapolating: at x=6.0 the mean is -1.310 with std 0.596, at x=10.0 the mean is -0.041 with std 1.000.
  Far from the data the prediction returns to the prior mean of zero and the uncertainty reaches the prior
  signal, which is the honest answer rather than a confident line.
- Predicting 40 points takes 0.002 s once the factor exists, which is the point of factorising once.

## Limits

- One kernel (RBF) with fixed signal and noise. Hyperparameters are chosen by a grid search over the
  marginal likelihood in the demo, not by gradient optimisation, and nothing here tunes the noise.
- O(n^3) in the number of training points, dense in memory. A few thousand points is the ceiling; sparse GPs
  or inducing points are the next step.
- Inputs are small dense vectors with a squared-distance kernel; no ARD, no categorical or periodic kernels.
- The Cholesky factor is recomputed for every `fit`, so a rolling forecast pays the full factorisation each
  time.
- No gradients of the marginal likelihood, so no automatic relevance determination and no integration with
  an optimiser.
