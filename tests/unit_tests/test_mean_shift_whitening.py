"""
Regression tests for the whitening behind the mean-shift gate of both re-solve checks
(_mean_shift_se, used by check_exact_nonlinear_perturbations and check_multiplier_bootstrap).

b_L = ||V_L^{-1/2} mean_j(z_j)|| is the re-solved estimates' average displacement in units of the
targets' standard errors, so it must not depend on the units a target is reported in. It used to
be whitened with matrix_inv_sqrt, which clips V_L's eigenvalues at an absolute 1e-12: for a target
whose variance is below that -- an SE under 1e-6, e.g. the coefficient on a covariate measured in
large units -- b_L came out sqrt(variance / 1e-12) times too small, and a real displacement passed
the gate.
"""

import math

import jax.numpy as jnp
import numpy as np
import pytest

from lifejacket import diagnostics as d
from lifejacket.constants import CheckStatuses
from lifejacket.helper_functions import matrix_inv_sqrt

RANK_TOLERANCE = d.DiagnosticConfig().rank_tolerance


def _scalar_inputs(bread=1.0, seed=0, n=50, stack_scale=3.0):
    """
    A one-parameter estimating problem rooted at 0: bread [[bread]], per-subject stacks
    ~ N(0, stack_scale^2), and V_hat = M_hat / (n bread^2) exactly. Raising the bread is what
    measuring a covariate in larger units does to its coefficient: the estimate and its SE shrink
    by the same factor, and nothing else about the problem changes.
    """
    rng = np.random.default_rng(seed)
    stacks = rng.standard_normal((n, 1)) * stack_scale
    M_hat = float((stacks.T @ stacks)[0, 0]) / n
    B = np.array([[bread]])
    V_hat = np.array([[M_hat / (n * bread * bread)]])
    return stacks, B, V_hat


def _displacing_map(bread, w, curvature=1.10):
    """
    g(eta) = bread * (eta + c w (1 - exp(-(eta / w)^2))): monotone, hence globally solvable, for
    c < 1.16, with derivative `bread` at its root 0 and a bounded even part that displaces every
    re-solved root the same way. With w set to the target's SE the mean shift is ~0.57 SE at
    c = 1.10 -- past the mean-shift floor -- whatever the bread, because eta / w is unit-free.
    """

    def g_tilde(eta):
        return bread * (eta + curvature * w * (1.0 - jnp.exp(-((eta / w) ** 2))))

    return g_tilde


def _run_exact_check(g_tilde, stacks, B, V_hat, L=None, labels=None):
    dim = B.shape[0]
    return d.check_exact_nonlinear_perturbations(
        g_tilde,
        jnp.zeros(dim),
        np.zeros(dim),
        B,
        d.factor_bread(B),
        stacks,
        stacks.shape[0],
        np.eye(dim) if L is None else L,
        labels or [f"theta_{i}" for i in range(dim)],
        V_hat,
        # The quantile gate is opened up (a displacement moves the tail quantiles too), so that
        # on the exact check the mean-shift gate is the only one _displacing_map can trip.
        d.DiagnosticConfig(
            num_exact_directions=15,
            nonlinear_solver_max_iterations=200,
            quantile_shift_tolerance_se=1e6,
        ),
    )


def _run_bootstrap_check(g_tilde, stacks, B, V_hat, L=None, labels=None):
    dim = B.shape[0]
    return d.check_multiplier_bootstrap(
        g_tilde,
        jnp.zeros(dim),
        np.zeros(dim),
        d.factor_bread(B),
        stacks,
        stacks.shape[0],
        np.eye(dim) if L is None else L,
        labels or [f"theta_{i}" for i in range(dim)],
        V_hat,
        d.DiagnosticConfig(
            num_bootstrap_draws=100, nonlinear_solver_max_iterations=200
        ),
    )


both_resolve_checks = pytest.mark.parametrize(
    "run_check", [_run_exact_check, _run_bootstrap_check], ids=["exact", "bootstrap"]
)


# ---------------------------------------------------------------------------
# The statistic itself.
# ---------------------------------------------------------------------------


def test_one_se_shift_reads_as_one_se_at_a_variance_of_1e_minus_16():
    # The case the absolute clip got wrong by a factor of 100: an SE of 1e-8, every row displaced
    # by exactly one SE. Clipped to 1e-12 the variance reads as an SE of 1e-6, and the shift as
    # 0.01 SE.
    V_L = np.array([[1e-16]])
    rows = np.full((6, 1), 1e-8)

    assert d._mean_shift_se(V_L, rows, RANK_TOLERANCE) == pytest.approx(1.0)
    clipped = float(np.linalg.norm(matrix_inv_sqrt(V_L) @ rows.mean(axis=0)))
    assert clipped == pytest.approx(0.01)


def test_joint_statistic_is_the_mahalanobis_norm_when_every_variance_is_below_the_old_clip():
    # Two correlated targets with SEs of 3e-8 and 2e-9. The reference is computed in standardized
    # coordinates, where no small number is ever inverted.
    sd = np.array([3e-8, 2e-9])
    corr = np.array([[1.0, 0.4], [0.4, 1.0]])
    V_L = corr * np.outer(sd, sd)
    assert np.all(np.linalg.eigvalsh(V_L) < 1e-12)
    rng = np.random.default_rng(3)
    rows = (0.1 * rng.standard_normal((12, 2)) + np.array([0.6, -0.3])) * sd

    standardized_mean = rows.mean(axis=0) / sd
    expected = math.sqrt(standardized_mean @ np.linalg.solve(corr, standardized_mean))

    assert expected > 0.5
    assert d._mean_shift_se(V_L, rows, RANK_TOLERANCE) == pytest.approx(
        expected, rel=1e-9
    )


def test_statistic_is_unchanged_where_the_old_clip_never_bound():
    # Ordinary scales: every eigenvalue far above 1e-12, so the two whitenings are the same matrix.
    rng = np.random.default_rng(5)
    A = rng.standard_normal((3, 3))
    V_L = A @ A.T / 40 + 0.01 * np.eye(3)
    rows = rng.standard_normal((10, 3)) * 0.2 + 0.05

    old = float(np.linalg.norm(matrix_inv_sqrt(V_L) @ rows.mean(axis=0)))
    assert d._mean_shift_se(V_L, rows, RANK_TOLERANCE) == pytest.approx(old, rel=1e-12)


def test_rescaling_a_target_by_1e_minus_4_leaves_the_statistic_unchanged():
    # Reporting the first target in units 1e4 times larger takes its variance from 1e-6 to 1e-14,
    # across the old clip, which then understated the joint statistic.
    sd = np.array([1e-3, 1e-5])
    corr = np.array([[1.0, -0.3], [-0.3, 1.0]])
    V_L = corr * np.outer(sd, sd)
    rng = np.random.default_rng(7)
    rows = (0.1 * rng.standard_normal((12, 2)) + np.array([0.8, 0.2])) * sd

    rescale = np.diag([1e-4, 1.0])
    V_L_rescaled = rescale @ V_L @ rescale
    assert V_L[0, 0] > 1e-12 > V_L_rescaled[0, 0]

    original = d._mean_shift_se(V_L, rows, RANK_TOLERANCE)
    rescaled = d._mean_shift_se(V_L_rescaled, rows @ rescale, RANK_TOLERANCE)

    assert original > 0.5
    assert rescaled == pytest.approx(original, rel=1e-9)
    clipped = float(
        np.linalg.norm(matrix_inv_sqrt(V_L_rescaled) @ (rows @ rescale).mean(axis=0))
    )
    assert clipped < 0.5 * original


@pytest.mark.parametrize(
    "V_L",
    [
        np.array([[math.nan]]),
        np.array([[math.inf]]),
        np.array([[1.0, math.nan], [math.nan, 1.0]]),
        np.array([[0.0]]),
        np.array([[-1e-9]]),
        np.diag([1.0, 0.0]),
        # Rank-deficient by the suite's own criterion: the smallest eigenvalue AT rank_tolerance
        # times the largest, and below it.
        np.diag([1.0, RANK_TOLERANCE]),
        np.diag([1e-14, 1e-24]),
        np.array([[1.0, 1.0], [1.0, 1.0]]),
    ],
    ids=[
        "nan",
        "inf",
        "nan-off-diagonal",
        "zero-variance",
        "negative-variance",
        "one-dead-target",
        "at-rank-tolerance",
        "below-rank-tolerance",
        "collinear-targets",
    ],
)
def test_statistic_is_nan_when_the_target_covariance_cannot_be_inverted(V_L):
    rows = np.full((4, V_L.shape[0]), 0.3)
    assert math.isnan(d._mean_shift_se(V_L, rows, RANK_TOLERANCE))


def test_statistic_is_finite_just_above_the_rank_tolerance():
    V_L = np.diag([1.0, 2 * RANK_TOLERANCE])
    rows = np.array([[0.5, 0.0], [0.5, 0.0]])
    assert d._mean_shift_se(V_L, rows, RANK_TOLERANCE) == pytest.approx(0.5)


def test_statistic_is_nan_without_rows():
    assert math.isnan(d._mean_shift_se(np.eye(2), np.empty((0, 2)), RANK_TOLERANCE))


# ---------------------------------------------------------------------------
# The gate, through both checks.
# ---------------------------------------------------------------------------


@both_resolve_checks
def test_gate_fires_on_a_real_shift_in_a_target_whose_variance_is_below_the_old_clip(
    run_check,
):
    # A bread of 1e8 puts the SE at ~4e-9 and the variance at ~2e-17, five orders below the
    # 1e-12 the old whitening clipped at: it read this ~0.57 SE displacement as ~0.002 SE and
    # passed it.
    bread = 1e8
    stacks, B, V_hat = _scalar_inputs(bread=bread)
    variance = float(V_hat[0, 0])
    assert variance < 1e-16

    result = run_check(_displacing_map(bread, math.sqrt(variance)), stacks, B, V_hat)

    metrics = result.metrics
    assert metrics["num_converged_trials"] == metrics["num_trials"]
    assert metrics["mean_shift_gate_evaluable"] is True
    assert metrics["mean_shift_se"] > metrics["mean_shift_threshold"]
    assert result.status == CheckStatuses.FAILED

    # The same problem at a bread of 1 is the same problem in other units, so it has the same
    # shift in SEs (to the re-solves' tolerance).
    stacks, B, V_hat = _scalar_inputs()
    reference = run_check(
        _displacing_map(1.0, math.sqrt(float(V_hat[0, 0]))), stacks, B, V_hat
    )
    assert reference.status == CheckStatuses.FAILED
    assert metrics["mean_shift_se"] == pytest.approx(
        reference.metrics["mean_shift_se"], rel=1e-3
    )


@both_resolve_checks
def test_rescaling_a_target_by_1e_minus_4_leaves_the_gate_unchanged(run_check):
    # One estimating problem, its target reported as theta and as 1e-4 * theta. The second has a
    # variance 1e-8 times the first's -- ~2e-15 against ~2e-7, on either side of the old clip --
    # and the same re-solves behind it, so the shift in SEs is the same number.
    bread = 1e3
    stacks, B, V_hat = _scalar_inputs(bread=bread)
    variance = float(V_hat[0, 0])
    assert variance > 1e-12 > 1e-8 * variance
    g_tilde = _displacing_map(bread, math.sqrt(variance))

    original = run_check(g_tilde, stacks, B, V_hat, L=np.array([[1.0]]))
    rescaled = run_check(g_tilde, stacks, B, V_hat, L=np.array([[1e-4]]))

    assert original.metrics["mean_shift_se"] > original.metrics["mean_shift_threshold"]
    assert rescaled.metrics["mean_shift_se"] == pytest.approx(
        original.metrics["mean_shift_se"], rel=1e-9
    )
    assert rescaled.metrics["mean_shift_gate_evaluable"] is True
    assert (
        rescaled.metrics["mean_shift_threshold"]
        == original.metrics["mean_shift_threshold"]
    )
    assert rescaled.status == original.status == CheckStatuses.FAILED


@both_resolve_checks
def test_gate_is_not_evaluable_when_the_target_covariance_is_rank_deficient(run_check):
    # Two identified targets whose variances differ by twelve orders of magnitude: rank-deficient
    # by rank_tolerance, the criterion check_bread_stability already fails such a target set on.
    # V_L cannot be inverted safely, so there is no statistic, the gate is not evaluable, and an
    # affine map that trips nothing else reads INDETERMINATE rather than passed.
    rng = np.random.default_rng(11)
    stacks = rng.standard_normal((50, 2)) * 3.0
    B = np.diag([1.0, 1e6])
    B_inv = np.linalg.inv(B)
    V_hat = B_inv @ (stacks.T @ stacks / 50) @ B_inv.T / 50
    eigvals = np.linalg.eigvalsh(V_hat)
    assert 0 < eigvals[0] < RANK_TOLERANCE * eigvals[-1]

    def g_tilde(eta):
        return jnp.asarray(B) @ eta

    result = run_check(g_tilde, stacks, B, V_hat)

    assert result.metrics["num_converged_trials"] == result.metrics["num_trials"]
    assert math.isnan(result.metrics["mean_shift_se"])
    assert result.metrics["mean_shift_gate_evaluable"] is False
    assert result.status == CheckStatuses.INDETERMINATE
    assert any("could not be evaluated" in w for w in result.warnings)
