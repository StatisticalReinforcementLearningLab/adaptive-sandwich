# Two-cohort example

This folder reproduces the second workflow example in Section 4 of the lifejacket article
in the Journal of Statistical Software (the subsection "A second example: two cohorts and an
exactly known target"). Everything is in one script, `two_cohort_example.py`.

## The example in brief

Each of `n` subjects has a covariate `X ~ Unif[-1, 1]` and takes part at one of two decision
times.

* Cohort 1, the first `n1 = rho * n` subjects, takes part at time 1. They are treated with
  probability 1/2, and their outcome `R = X / 4 + U`, with `U ~ N(0, 1)`, ignores the action.
* After time 1 the algorithm fits least squares through the origin,
  `beta_hat = sum(X R) / sum(X^2)`, whose limit is `beta* = 1/4`.
* Cohort 2 takes part at time 2. They are treated with probability
  `1/2 + clip(beta_hat, -0.4, 0.4) X`, and their outcome is `Y = A (1 + X^2) + eps`, with
  `eps ~ N(0, 1)`.
* The analysis fits a constant treatment effect to cohort 2 with the action-centred estimating
  function `psi = (A - p) (Y - (A - p) theta)`.

The constant-effect model is misspecified, but its target is known exactly:
`theta* = theta*(1/4) = 72/55`, where
`theta*(beta) = (1/3 - 8 beta^2 / 15) / (1/4 - beta^2 / 3)`. Because
`d theta* / d beta = -128/605` is not zero, the error in `beta_hat` enters `theta_hat` at first
order. The asymptotic variance of `sqrt(n) (theta_hat - theta*)` is
`6.5004 / (1 - rho) + 3 (128/605)^2 / rho`, and the standard (classical) sandwich estimates only
the first term. At `rho = 0.1` the standard 95% interval therefore covers `theta*` only about
92.8% of the time, however large `n` is.

The *oracle* condition treats cohort 2 with the fixed policy `1/2 + X / 4` instead. It has the
same target, the standard sandwich is correct there, and lifejacket's adjusted sandwich equals
it up to rounding error. For a given replication both conditions use the same random numbers.

## Reproducing the article's results

Run everything from the repository root after `uv sync`. Each command writes to
`examples/two_cohort/output/`, which git ignores.

| Result in the article | Command | Time |
|---|---|---|
| Exact asymptotic quantities (Table "Exact asymptotic quantities") | `uv run python examples/two_cohort/two_cohort_example.py exact` | seconds |
| The walkthrough: DataFrame excerpt, argument dictionaries, lifejacket's output and diagnostics, joint bread | `uv run python examples/two_cohort/two_cohort_example.py single` | about 25 s |
| Repeated deployments (Table "Repeated deployments") | `uv run python examples/two_cohort/two_cohort_example.py study --ns 1000,5000 --reps 1000` then `uv run python examples/two_cohort/two_cohort_example.py summarize --latex` | about 25 CPU-hours: 4 h with 6 workers |
| Closed-form check over a larger grid (quoted in the text) | `uv run python examples/two_cohort/two_cohort_example.py study --backend closed_form --ns 1000,5000,10000,50000,100000 --reps 10000 --results examples/two_cohort/output/study_closed_form.csv` then `uv run python examples/two_cohort/two_cohort_example.py summarize --results examples/two_cohort/output/study_closed_form.csv` | about 5 min |

`single` defaults to the walkthrough's deployment (`--n 5000 --rho 0.1 --regime adaptive
--seed 2026`). `study` defaults to `rho` in {0.10, 0.25, 0.50}, both conditions, seed
20261218, and one worker per core less two (`--workers`). It appends one CSV row per
deployment and skips deployments already in the file, so an interrupted run can be restarted
with the same command. `--diagnostics` adds lifejacket's diagnostic suite to every deployment,
about doubling the time.

### Two backends

`study --backend lifejacket` (the default) analyzes every deployment with
`lifejacket.post_deployment_analysis.analyze_dataset`, exactly as in the article.
`study --backend closed_form` uses `closed_form_sandwiches`, an independent NumPy
implementation of the same two variance estimates. For this design the adjusted variance reduces
to

    Var_adjusted = Var_standard + (B_theta_beta / B_theta_theta)^2 * Var(beta_hat),

where `B_theta_beta` is the coupling entry of the joint bread and `-B_theta_beta / B_theta_theta`
estimates `d theta* / d beta`. The lifejacket backend records both, and `summarize` reports the
largest relative difference between them (`max_rel_diff_closed_form`); in the article's runs it
is at most `4e-6`, consistent with the float32 arithmetic lifejacket uses. The two backends
simulate identical deployments for the same seed, `n`, `rho` and replication, so the first 1,000
replications of the closed-form study are the deployments of the lifejacket study. The
closed-form backend is thousands of times faster,
which makes 10,000 replications for every `n` up to 100,000 practical. (Its `seconds` column
times only the bookkeeping after the closed-form computation, so ignore it.)

### Runtime

With the lifejacket backend one deployment takes about 1 s at `n = 1,000`, 6 s at `n = 5,000`
and about 1 min at `n = 50,000` on an idle 8-core Apple M2 laptop. With every core busy, as in
a parallel study, it takes about twice as long: in the article's study the median was 2.4 s at
`n = 1,000` and 11.5 s at `n = 5,000`, 25 CPU-hours in all. The closed-form grid above, 10,000
replications for every `n` up to 100,000, would take months of CPU time with this backend; use a
cluster for grids of that size. Most of the time goes to
lifejacket's per-subject preparation of the inference function's arguments, which grows faster
than linearly in `n`.

### Diagnostics and float32

lifejacket runs in JAX's default float32. In the walkthrough deployment the diagnostic suite
returns NOT CERTIFIED: the local nonlinearity screen warns (0.36 SE against a 0.1 SE rule of
thumb), which triggers the multiplier bootstrap, and 3 of its 200 re-solves do not reach the
solver's relative tolerance of `1e-5`. With `JAX_ENABLE_X64=1 uv run python
examples/two_cohort/two_cohort_example.py single` all 200 re-solves converge and the verdict is
CERTIFIED (basis: bootstrap). The estimating equations here have a unique root for every
bootstrap draw, so the failures appear to be a float32 precision artifact.

The artifact is common. With `--diagnostics` the study CSV gains a `diagnostic_verdict` column;
for the first 100 deployments with `rho = 0.1` and `n = 5,000`:

| condition | precision | CERTIFIED or CONSERVATIVE | NOT CERTIFIED | INVALID |
|---|---|---:|---:|---:|
| adaptive | float32 (default) | 11 | 33 | 56 |
| adaptive | float64 (`JAX_ENABLE_X64=1`) | 93 | 0 | 7 |
| oracle | float32 (default) | 100 | 0 | 0 |

The estimates and variances agree between the two precisions to a few parts per million. In the
float32 runs inspected, the flagged verdicts came from 1 to 3% of the 200 bootstrap re-solves
not converging. Two of the 7 float64 INVALID deployments are clipped, and an unclipped one
inspected failed the bootstrap/sandwich standard-error ratio bound. At `n = 1,000` (float32,
first 200 deployments), 47% were CERTIFIED or CONSERVATIVE and 45% INVALID, in the runs
inspected through the bootstrap mean-shift criterion, which detects the curvature bias of
`theta_hat`; it fired in float64 too in the one run rechecked. The command, with or without
`JAX_ENABLE_X64=1`:

    uv run python examples/two_cohort/two_cohort_example.py study --diagnostics --ns 5000 \
        --rhos 0.1 --reps 100 --results examples/two_cohort/output/study_diagnostics.csv

## Results

In both tables coverage is of nominal 95% Wald intervals for `theta* = 72/55`. "SE/SD" is the
square root of the mean variance estimate over the empirical standard deviation of `theta_hat`.
"clipped" is the fraction of deployments with `|beta_hat| >= 0.4`; clipping does not affect the
oracle policy. The condition the script calls `adaptive` is the article's learned policy.

### lifejacket backend: 1,000 replications per row (the article's table)

These are the first 1,000 deployments of the matching rows of the closed-form table below. The
Monte Carlo standard error is about 0.7 percentage points for coverage and about 0.02 for SE/SD.
"limit" is the limiting coverage of the standard interval as `n` grows (Table "Exact asymptotic
quantities" in the article).

| condition | rho | n | coverage adjusted | coverage standard | limit | SE/SD adjusted | SE/SD standard | bias | clipped |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| adaptive | 0.10 | 1,000 | 95.0% | 93.4% | 92.8% | 1.010 | 0.931 | -0.0055 | 16.6% |
| adaptive | 0.10 | 5,000 | 94.8% | 92.3% | 92.8% | 1.009 | 0.909 | -0.0045 | 2.8% |
| adaptive | 0.25 | 1,000 | 96.1% | 95.2% | 94.3% | 1.047 | 1.008 | -0.0036 | 8.8% |
| adaptive | 0.25 | 5,000 | 95.5% | 94.7% | 94.3% | 1.003 | 0.969 | -0.0003 | 0.1% |
| adaptive | 0.50 | 1,000 | 94.9% | 94.6% | 94.8% | 1.000 | 0.986 | -0.0008 | 2.5% |
| adaptive | 0.50 | 5,000 | 95.5% | 95.1% | 94.8% | 1.013 | 1.001 | -0.0010 | 0.0% |
| oracle | 0.10 | 1,000 | 96.3% | 96.3% | 95.0% | 1.014 | 1.014 | +0.0014 | - |
| oracle | 0.10 | 5,000 | 95.0% | 95.0% | 95.0% | 1.004 | 1.004 | -0.0011 | - |
| oracle | 0.25 | 1,000 | 95.5% | 95.5% | 95.0% | 1.038 | 1.038 | +0.0017 | - |
| oracle | 0.25 | 5,000 | 95.4% | 95.4% | 95.0% | 1.011 | 1.011 | +0.0014 | - |
| oracle | 0.50 | 1,000 | 94.2% | 94.2% | 95.0% | 0.989 | 0.989 | +0.0037 | - |
| oracle | 0.50 | 5,000 | 95.3% | 95.3% | 95.0% | 1.017 | 1.017 | -0.0009 | - |

The adjusted variance is never smaller than the standard one here, so the adjusted interval
always contains the standard interval. In the oracle condition the two variances agree to within
`7e-7` (relative) in every deployment.

### Closed-form backend: 10,000 replications per row

The Monte Carlo standard error is about 0.2 percentage points for coverage.

| condition | rho | n | coverage adjusted | coverage standard | SE/SD adjusted | SE/SD standard | bias | clipped |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| adaptive | 0.10 | 1,000 | 95.0% | 93.6% | 1.030 | 0.948 | -0.0087 | 19.4% |
| adaptive | 0.10 | 5,000 | 95.3% | 92.8% | 1.011 | 0.913 | -0.0027 | 2.9% |
| adaptive | 0.10 | 10,000 | 95.2% | 92.5% | 1.011 | 0.917 | -0.0023 | 0.3% |
| adaptive | 0.10 | 50,000 | 95.4% | 93.1% | 1.008 | 0.924 | -0.0006 | 0.0% |
| adaptive | 0.10 | 100,000 | 95.3% | 93.0% | 1.007 | 0.923 | -0.0000 | 0.0% |
| adaptive | 0.25 | 1,000 | 95.4% | 94.7% | 1.022 | 0.984 | -0.0052 | 8.7% |
| adaptive | 0.25 | 5,000 | 95.0% | 94.2% | 1.003 | 0.968 | -0.0014 | 0.1% |
| adaptive | 0.25 | 10,000 | 95.0% | 94.3% | 1.009 | 0.977 | -0.0009 | 0.0% |
| adaptive | 0.25 | 50,000 | 95.1% | 94.3% | 1.000 | 0.970 | -0.0003 | 0.0% |
| adaptive | 0.25 | 100,000 | 94.9% | 94.2% | 1.000 | 0.970 | -0.0001 | 0.0% |
| adaptive | 0.50 | 1,000 | 94.7% | 94.4% | 0.994 | 0.980 | -0.0030 | 3.3% |
| adaptive | 0.50 | 5,000 | 94.9% | 94.7% | 0.997 | 0.986 | -0.0000 | 0.0% |
| adaptive | 0.50 | 10,000 | 95.0% | 94.8% | 1.001 | 0.991 | -0.0001 | 0.0% |
| adaptive | 0.50 | 50,000 | 94.7% | 94.4% | 0.991 | 0.981 | +0.0002 | 0.0% |
| adaptive | 0.50 | 100,000 | 95.3% | 95.0% | 1.010 | 0.999 | +0.0000 | 0.0% |
| oracle | 0.10 | 1,000 | 94.6% | 94.6% | 0.990 | 0.990 | -0.0010 | 0.0% |
| oracle | 0.10 | 5,000 | 95.2% | 95.2% | 0.997 | 0.997 | +0.0007 | 0.0% |
| oracle | 0.10 | 10,000 | 95.2% | 95.2% | 1.002 | 1.002 | -0.0003 | 0.0% |
| oracle | 0.10 | 50,000 | 95.2% | 95.2% | 1.007 | 1.007 | -0.0002 | 0.0% |
| oracle | 0.10 | 100,000 | 95.0% | 95.0% | 0.999 | 0.999 | +0.0001 | 0.0% |
| oracle | 0.25 | 1,000 | 95.4% | 95.4% | 1.010 | 1.010 | +0.0002 | 0.0% |
| oracle | 0.25 | 5,000 | 95.0% | 95.0% | 1.000 | 1.000 | -0.0000 | 0.0% |
| oracle | 0.25 | 10,000 | 94.9% | 94.9% | 1.004 | 1.004 | -0.0002 | 0.0% |
| oracle | 0.25 | 50,000 | 95.0% | 95.0% | 0.995 | 0.995 | -0.0001 | 0.0% |
| oracle | 0.25 | 100,000 | 95.1% | 95.1% | 1.002 | 1.002 | -0.0001 | 0.0% |
| oracle | 0.50 | 1,000 | 94.9% | 94.9% | 0.994 | 0.994 | +0.0008 | 0.0% |
| oracle | 0.50 | 5,000 | 95.0% | 95.0% | 1.004 | 1.004 | +0.0007 | 0.0% |
| oracle | 0.50 | 10,000 | 94.8% | 94.8% | 0.996 | 0.996 | +0.0000 | 0.0% |
| oracle | 0.50 | 50,000 | 94.5% | 94.5% | 0.992 | 0.992 | +0.0002 | 0.0% |
| oracle | 0.50 | 100,000 | 95.1% | 95.1% | 1.009 | 1.009 | +0.0000 | 0.0% |

The negative bias at `rho = 0.1` comes from the curvature of `theta*(beta)`: to second order
it is `(1/2) theta*''(1/4) Var(beta_hat) = -1.73 / (rho n)`.

Clipping matters at `n = 1,000` when `rho` is small. In a clipped deployment the adjustment is
zero, because the derivative of the clip is zero there, yet `theta_hat` estimates
`theta*(0.4) = 1.261` rather than `theta* = 1.309`. With `rho = 0.1` and `n = 1,000`, the
adjusted interval covers in 90.9% of the clipped deployments and in 96.0% of the others; the
overall 95.0% is partly these two departures offsetting each other.
