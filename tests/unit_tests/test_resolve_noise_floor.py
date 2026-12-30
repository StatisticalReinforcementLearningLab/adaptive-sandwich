"""
Regression tests for the floating-point floor under the re-solve tolerance
(DiagnosticConfig.nonlinear_solver_noise_floor_factor, measure_resolve_noise_floor).

A re-solve evaluates g_tilde at eta_hat + d rounded to g_tilde's input precision, so in float32
its residual cannot fall below B_hat times that rounding, however small the perturbation s_j is.
A tolerance relative to ||s_j|| alone therefore asked a draw with a small ||s_j|| for a residual
float32 cannot deliver, and counted the draw as a root failure. Every map here is affine and
rooted at eta_hat, so the exact root of each re-solve is known and precision is the only thing
that can stop a solve.
"""

import math

import jax.experimental
import jax.numpy as jnp
import numpy as np
import pytest

from lifejacket import diagnostics as d
from lifejacket.constants import CheckStatuses, DiagnosticVerdicts, VerdictBases


def _float32():
    """The package default, forced so these tests mean the same under JAX_ENABLE_X64=1."""
    return jax.experimental.enable_x64(False)


def _float64():
    return jax.experimental.enable_x64(True)


def _affine_map_rooted_at(B, center):
    """g(eta) = B (eta - center): affine, with its root at center."""

    def g_tilde(eta):
        return jnp.asarray(B) @ (eta - jnp.asarray(center))

    return g_tilde


def _assert_same_solve(a, b):
    """Every output of two solve_exact_perturbation calls is identical, bit for bit."""
    assert a.keys() == b.keys()
    for key in a:
        if key == "noise_floor_accepted":
            continue
        if isinstance(a[key], np.ndarray):
            np.testing.assert_array_equal(a[key], b[key])
        elif isinstance(a[key], float) and math.isnan(a[key]):
            assert math.isnan(b[key])
        else:
            assert a[key] == b[key], key


# Shaped like the two-cohort example's (beta, theta) stack: a lower-triangular bread and
# coordinates of order one, where consecutive float32 values of the second coordinate are 1.2e-7
# apart.
B_SMALL = np.array([[-0.03, 0.0], [-0.04, -0.2]])
ETA_SMALL = np.array([0.12, 1.33])
V_SMALL = np.diag([0.03**2, 0.05**2])


def _small_draw_problem():
    """
    A perturbation small enough that the relative tolerance asks for less than float32 can give:
    ||s|| = 2.4e-5, so nonlinear_solver_tolerance * ||s|| = 2.4e-10, against a rounding floor of
    1.2e-8. Call it inside the precision context the test runs in.
    """
    g_tilde = _affine_map_rooted_at(B_SMALL, ETA_SMALL)
    eta_hat = jnp.asarray(ETA_SMALL)
    g0 = np.asarray(g_tilde(eta_hat), dtype=np.float64)
    bread_factored = d.factor_bread(B_SMALL)
    delta_exact = np.array([1e-4, 1e-4])
    s_j = B_SMALL @ delta_exact
    return g_tilde, eta_hat, g0, bread_factored, s_j, delta_exact


def _measure_small(g_tilde, eta_hat, g0, bread_factored, config, V_hat=V_SMALL):
    return d.measure_resolve_noise_floor(
        g_tilde, eta_hat, g0, B_SMALL, bread_factored, np.eye(2), V_hat, config
    )


def test_small_draw_fails_on_the_relative_tolerance_and_converges_on_the_floor():
    config = d.DiagnosticConfig()
    with _float32():
        g_tilde, eta_hat, g0, bread_factored, s_j, delta_exact = _small_draw_problem()
        floor = _measure_small(g_tilde, eta_hat, g0, bread_factored, config)
        relative_only = d.solve_exact_perturbation(
            g_tilde, eta_hat, g0, bread_factored, s_j, delta_exact, config
        )
        with_floor = d.solve_exact_perturbation(
            g_tilde,
            eta_hat,
            g0,
            bread_factored,
            s_j,
            delta_exact,
            config,
            absolute_tolerance=floor.absolute_tolerance,
        )

    # The relative test asks for a residual far below what rounding eta_hat + d leaves ...
    assert (
        config.nonlinear_solver_tolerance * np.linalg.norm(s_j)
        < floor.rounding_bound / 10
    )
    assert not relative_only["converged"]
    # ... although the iterate it gave up on was already as accurate as float32 allows.
    assert relative_only["final_residual_norm"] < floor.absolute_tolerance
    # With the floor, the same solve converges to the exact root.
    assert with_floor["converged"]
    assert with_floor["noise_floor_accepted"]
    np.testing.assert_allclose(with_floor["delta_nl"], delta_exact, rtol=0, atol=2e-7)


def test_measured_floor_is_the_rounding_of_the_evaluation_point():
    config = d.DiagnosticConfig()
    with _float32():
        g_tilde, eta_hat, g0, bread_factored, _, _ = _small_draw_problem()
        floor = _measure_small(g_tilde, eta_hat, g0, bread_factored, config)

    half_ulp = 0.5 * np.spacing(np.abs(ETA_SMALL.astype(np.float32))).astype(np.float64)
    expected_bound = float(np.sum(half_ulp * np.linalg.norm(B_SMALL, axis=0)))
    assert floor.rounding_bound == pytest.approx(expected_bound, rel=1e-12)
    assert floor.num_probes == floor.num_finite_probes == 8
    assert floor.largest_probe_residual > 0
    assert floor.noise_floor == max(floor.rounding_bound, floor.largest_probe_residual)
    # For this map the probes see the same rounding the bound describes, and nothing else.
    assert floor.largest_probe_residual <= 1.01 * floor.rounding_bound
    assert floor.absolute_tolerance == pytest.approx(
        config.nonlinear_solver_noise_floor_factor * floor.noise_floor
    )
    assert not floor.capped
    # noise_floor_se pushes the floor through B^{-1} and measures it in the targets' joint SEs.
    eigenvalues, eigenvectors = np.linalg.eigh(V_SMALL)
    V_inv_sqrt = (eigenvectors / np.sqrt(eigenvalues)) @ eigenvectors.T
    gain = np.linalg.norm(V_inv_sqrt @ np.linalg.inv(B_SMALL), 2)
    assert floor.noise_floor_se == pytest.approx(floor.noise_floor * gain, rel=1e-6)


def test_float64_floor_is_negligible_and_changes_no_solve():
    config = d.DiagnosticConfig()
    with _float64():
        g_tilde, eta_hat, g0, bread_factored, s_j, delta_exact = _small_draw_problem()
        floor = _measure_small(g_tilde, eta_hat, g0, bread_factored, config)
        relative_only = d.solve_exact_perturbation(
            g_tilde, eta_hat, g0, bread_factored, s_j, delta_exact, config
        )
        with_floor = d.solve_exact_perturbation(
            g_tilde,
            eta_hat,
            g0,
            bread_factored,
            s_j,
            delta_exact,
            config,
            absolute_tolerance=floor.absolute_tolerance,
        )

    # Even for this deliberately small draw, float64's floor is far below the relative tolerance.
    relative_floor = config.nonlinear_solver_tolerance * np.linalg.norm(s_j)
    assert floor.absolute_tolerance < 1e-3 * relative_floor
    assert relative_only["converged"]
    assert not with_floor["noise_floor_accepted"]
    _assert_same_solve(relative_only, with_floor)


def test_float32_estimate_under_x64_gets_the_float64_floor():
    """
    With JAX_ENABLE_X64=1 a float32 eta_hat reaches g_tilde as float64 -- both solvers add a
    float64 step to it -- so its floor is float64's, not eta_hat's own float32 spacing. Read from
    the latter, the floor here would bind the cap and warn the run to enable the x64 it has.
    """
    config = d.DiagnosticConfig()
    V_tiny = np.diag([1e-12, 1e-12])  # SEs of 1e-6 on coordinates of order one
    g_tilde = _affine_map_rooted_at(B_SMALL, ETA_SMALL)
    bread_factored = d.factor_bread(B_SMALL)
    with _float64():
        eta32 = jnp.asarray(ETA_SMALL, dtype=jnp.float32)
        assert (eta32 + jnp.asarray(np.zeros(2))).dtype == jnp.float64
        g0 = np.asarray(g_tilde(eta32), dtype=np.float64)
        floor = _measure_small(g_tilde, eta32, g0, bread_factored, config, V_hat=V_tiny)
    with _float32():
        eta32_off = jnp.asarray(ETA_SMALL)
        g0_off = np.asarray(g_tilde(eta32_off), dtype=np.float64)
        floor_off = _measure_small(
            g_tilde, eta32_off, g0_off, bread_factored, config, V_hat=V_tiny
        )

    promoted = ETA_SMALL.astype(np.float32).astype(np.float64)
    expected_bound = float(
        np.sum(0.5 * np.spacing(np.abs(promoted)) * np.linalg.norm(B_SMALL, axis=0))
    )
    assert floor.rounding_bound == pytest.approx(expected_bound, rel=1e-12)
    assert floor.noise_floor < 1e-15
    assert not floor.capped
    # The same estimate without x64 is float32 throughout: there the floor is float32's, and at
    # these standard errors the cap binds.
    assert floor_off.rounding_bound > 1e8 * floor.rounding_bound
    assert floor_off.capped


def test_floor_below_the_relative_tolerance_changes_nothing():
    # A nonlinear map, so the chord iterations and the divergence guard do real work.
    b, c = 2.0, 0.3

    def g_tilde(eta):
        return b * eta + c * eta**2

    config = d.DiagnosticConfig(
        continuation_steps=20, nonlinear_solver_max_iterations=100
    )
    s_j = np.array([0.05])
    below = 0.5 * config.nonlinear_solver_tolerance * float(np.linalg.norm(s_j))
    with _float32():
        eta_hat = jnp.array([0.0])
        g0 = np.array([0.0])
        bread_factored = d.factor_bread(np.array([[b]]))
        args = (g_tilde, eta_hat, g0, bread_factored, s_j, s_j / b, config)
        relative_only = d.solve_exact_perturbation(*args)
        with_floor = d.solve_exact_perturbation(*args, absolute_tolerance=below)

    assert relative_only["converged"]
    assert relative_only["num_iterations"] > 2 * config.continuation_steps
    assert not with_floor["noise_floor_accepted"]
    _assert_same_solve(relative_only, with_floor)


def test_batched_and_serial_resolves_apply_the_floor_alike():
    config = d.DiagnosticConfig()
    # Two draws whose relative tolerance float32 cannot meet, two it easily can, and the
    # negatives of all four (both checks solve both signs).
    deltas = np.array([[1e-4, 1e-4], [-2e-4, 5e-5], [0.02, -0.03], [-0.05, 0.04]])
    delta_rows = np.vstack([deltas, -deltas])
    s_rows = delta_rows @ B_SMALL.T
    width = delta_rows.shape[0]
    with _float32():
        g_tilde, eta_hat, g0, bread_factored, _, _ = _small_draw_problem()
        floor = _measure_small(g_tilde, eta_hat, g0, bread_factored, config)
        batch_eval = d._make_batched_g_tilde_evaluator(g_tilde, eta_hat, width)
        batched = d.solve_exact_perturbations_batched(
            batch_eval,
            g0,
            bread_factored,
            s_rows,
            delta_rows,
            config,
            batch_width=width,
            absolute_tolerance=floor.absolute_tolerance,
        )
        serial = [
            d.solve_exact_perturbation(
                g_tilde,
                eta_hat,
                g0,
                bread_factored,
                s_j,
                delta_j,
                config,
                absolute_tolerance=floor.absolute_tolerance,
            )
            for s_j, delta_j in zip(s_rows, delta_rows, strict=True)
        ]

    assert [row["noise_floor_accepted"] for row in serial] == [
        True,
        True,
        False,
        False,
    ] * 2
    for batched_row, serial_row, delta_j in zip(
        batched, serial, delta_rows, strict=True
    ):
        assert batched_row["converged"] and serial_row["converged"]
        assert batched_row["noise_floor_accepted"] == serial_row["noise_floor_accepted"]
        np.testing.assert_allclose(batched_row["delta_nl"], delta_j, rtol=0, atol=2e-7)
        np.testing.assert_allclose(serial_row["delta_nl"], delta_j, rtol=0, atol=2e-7)


def test_cap_binds_when_the_floor_is_large_in_standard_errors_and_says_so():
    config = d.DiagnosticConfig()
    # Standard errors of 3e-7 and 5e-7: float32's rounding of eta_hat is itself a sizable
    # fraction of one, which is the regime the cap exists for.
    tiny_V = V_SMALL * 1e-10
    with _float32():
        g_tilde, eta_hat, g0, bread_factored, _, _ = _small_draw_problem()
        floor = _measure_small(
            g_tilde, eta_hat, g0, bread_factored, config, V_hat=tiny_V
        )

    assert floor.capped
    assert floor.noise_floor_se > config.nonlinear_solver_noise_floor_max_se
    # Cut back to the residual that moves a target by exactly max_se standard errors.
    assert floor.absolute_tolerance == pytest.approx(
        floor.noise_floor
        * config.nonlinear_solver_noise_floor_max_se
        / floor.noise_floor_se
    )
    assert floor.absolute_tolerance < (
        config.nonlinear_solver_noise_floor_factor * floor.noise_floor
    )
    # The promise itself, checked directly: a residual of that size moves no target by more than
    # max_se of its standard error. These variances (9e-14, 2.5e-13) sit below the 1e-12 at which
    # matrix_inv_sqrt clips eigenvalues, so a gain built on it let the cap through at ~0.03 SE.
    _assert_cap_holds(floor, B_SMALL, np.eye(2), tiny_V, config)

    warnings_list = []
    metrics = d._resolve_accounting_metrics_and_warnings(
        warnings_list,
        trial_noun="bootstrap draws",
        early_stop_reason="",
        num_planned_trials=10,
        num_trials=10,
        num_converged=10,
        num_divergence_aborts=0,
        num_root_failures=0,
        resolve_noise_floor=floor,
        num_noise_floor_accepted=3,
    )
    assert any("JAX_ENABLE_X64=1" in warning for warning in warnings_list)
    assert metrics["resolve_noise_floor"]["capped"] is True
    assert metrics["num_noise_floor_accepted_trials"] == 3


def _assert_cap_holds(floor, B, L, V_hat, config):
    """At the accepted tolerance, the first-order shift r -> L B^{-1} r moves no target by more
    than max_se of its SE, whatever the residual's direction -- and no contrast either."""
    L_B_inv = np.asarray(L) @ np.linalg.inv(np.asarray(B))
    V_L = np.asarray(L) @ np.asarray(V_hat) @ np.asarray(L).T
    max_se = config.nonlinear_solver_noise_floor_max_se
    per_target = floor.absolute_tolerance * np.linalg.norm(L_B_inv, axis=1)
    assert np.all(per_target / np.sqrt(np.diag(V_L)) <= max_se * (1 + 1e-9))
    eigvals, eigvecs = np.linalg.eigh(V_L)
    joint = np.linalg.norm((eigvecs / np.sqrt(eigvals)).T @ L_B_inv, 2)
    assert floor.absolute_tolerance * joint <= max_se * (1 + 1e-9)


def test_cap_holds_for_a_target_variance_far_below_the_eigenvalue_clip():
    # The re-review's example: B = L = 1 and a target variance of 1e-16, so a unit residual moves
    # the target 1e8 standard errors and the cap is 0.01 / 1e8 = 1e-10. With eigenvalues clipped
    # at 1e-12 the gain read 1e6 and the cap 1e-8, at which an accepted residual of 5e-9 was a
    # 0.5 SE shift.
    config = d.DiagnosticConfig()
    B = np.array([[1.0]])
    V_hat = np.array([[1e-16]])
    assert d._joint_se_gain(V_hat, B, config.rank_tolerance) == pytest.approx(1e8)
    with _float32():
        g_tilde = _affine_map_rooted_at(B, np.array([1.0]))
        eta_hat = jnp.asarray([1.0])
        g0 = np.asarray(g_tilde(eta_hat), dtype=np.float64)
        floor = d.measure_resolve_noise_floor(
            g_tilde, eta_hat, g0, B, d.factor_bread(B), np.eye(1), V_hat, config
        )
    assert floor.capped
    assert floor.absolute_tolerance == pytest.approx(
        config.nonlinear_solver_noise_floor_max_se / 1e8
    )
    assert floor.noise_floor_se == pytest.approx(floor.noise_floor * 1e8)
    _assert_cap_holds(floor, B, np.eye(1), V_hat, config)


@pytest.mark.parametrize(
    "V_hat",
    [
        pytest.param(np.full((2, 2), 0.03**2), id="singular"),
        pytest.param(np.diag([0.03**2, 0.0]), id="a zero variance"),
        pytest.param(np.diag([0.03**2, np.nan]), id="non-finite"),
    ],
)
def test_floor_is_disabled_when_the_target_covariance_cannot_be_inverted(V_hat):
    # No safe bound on how far a residual moves the targets, so no absolute tolerance: the
    # relative test alone, as before the floor existed. The floor is still measured and reported.
    config = d.DiagnosticConfig()
    with _float32():
        g_tilde, eta_hat, g0, bread_factored, _, _ = _small_draw_problem()
        floor = _measure_small(
            g_tilde, eta_hat, g0, bread_factored, config, V_hat=V_hat
        )
    assert floor.noise_floor > 0
    assert floor.absolute_tolerance == 0.0
    assert not floor.capped
    assert math.isnan(floor.noise_floor_se)
    assert math.isnan(
        d._joint_se_gain(V_hat, np.linalg.inv(B_SMALL), config.rank_tolerance)
    )


def test_uncapped_floor_adds_no_warning():
    config = d.DiagnosticConfig()
    with _float32():
        g_tilde, eta_hat, g0, bread_factored, _, _ = _small_draw_problem()
        floor = _measure_small(g_tilde, eta_hat, g0, bread_factored, config)
    warnings_list = []
    d._resolve_accounting_metrics_and_warnings(
        warnings_list,
        trial_noun="bootstrap draws",
        early_stop_reason="",
        num_planned_trials=10,
        num_trials=10,
        num_converged=10,
        num_divergence_aborts=0,
        num_root_failures=0,
        resolve_noise_floor=floor,
        num_noise_floor_accepted=3,
    )
    assert warnings_list == []


def test_zero_factor_disables_the_floor():
    config = d.DiagnosticConfig(nonlinear_solver_noise_floor_factor=0.0)
    with _float32():
        g_tilde, eta_hat, g0, bread_factored, _, _ = _small_draw_problem()
        floor = _measure_small(g_tilde, eta_hat, g0, bread_factored, config)
    assert floor.absolute_tolerance == 0.0
    assert floor.noise_floor == 0.0
    assert floor.num_probes == 0


# float32's grid is coarse at |eta_hat| ~ 100: consecutive values are 7.6e-6 apart, so rounding
# eta_hat + d leaves residuals of several 1e-6 against the ~2e-6 that the relative tolerance
# asks of a typical draw at n = 60.
B_WIDE = np.array([[2.0, 0.3], [0.1, 1.5]])
ETA_WIDE = np.array([100.0, 50.0])
LABELS = ["theta_0", "theta_1"]


def _coarse_grid_inputs(seed=3, n=60):
    rng = np.random.default_rng(seed)
    stacks = rng.standard_normal((n, 2))
    stacks -= stacks.mean(axis=0)
    M_hat = stacks.T @ stacks / n
    B_inv = np.linalg.inv(B_WIDE)
    V_hat = B_inv @ M_hat @ B_inv.T / n
    return stacks, M_hat, V_hat


@pytest.mark.parametrize(
    "check", ["multiplier_bootstrap", "exact_nonlinear_perturbations"]
)
def test_resolve_checks_on_a_coarse_float32_grid_need_the_floor(check):
    stacks, _, V_hat = _coarse_grid_inputs()
    n = stacks.shape[0]
    config = d.DiagnosticConfig(num_bootstrap_draws=40, num_directions=20)
    with _float32():
        g_tilde = _affine_map_rooted_at(B_WIDE, ETA_WIDE)
        eta_hat = jnp.asarray(ETA_WIDE)
        g0 = np.asarray(g_tilde(eta_hat), dtype=np.float64)
        bread_factored = d.factor_bread(B_WIDE)
        floor = d.measure_resolve_noise_floor(
            g_tilde, eta_hat, g0, B_WIDE, bread_factored, np.eye(2), V_hat, config
        )
        if check == "multiplier_bootstrap":
            args = (g_tilde, eta_hat, g0, bread_factored, stacks, n)
            run = d.check_multiplier_bootstrap
        else:
            args = (g_tilde, eta_hat, g0, B_WIDE, bread_factored, stacks, n)
            run = d.check_exact_nonlinear_perturbations
        args += (np.eye(2), LABELS, V_hat, config)
        relative_only = run(*args)
        with_floor = run(*args, resolve_noise_floor=floor)

    # Without the floor, draws fail for want of precision and the check cannot pass ...
    assert relative_only.status != CheckStatuses.PASSED
    assert (
        relative_only.metrics["num_converged_trials"]
        < relative_only.metrics["num_trials"]
    )
    assert relative_only.metrics["resolve_noise_floor"]["absolute_tolerance"] == 0.0
    # ... with it every draw converges, and the affine map passes, as it must.
    metrics = with_floor.metrics
    assert with_floor.status == CheckStatuses.PASSED
    assert metrics["num_converged_trials"] == metrics["num_trials"]
    assert metrics["num_noise_floor_accepted_trials"] > 0
    assert (
        metrics["resolve_noise_floor"]["absolute_tolerance"] == floor.absolute_tolerance
    )
    assert not floor.capped


@pytest.mark.parametrize("factor", [2.0, 0.0])
def test_suite_on_a_coarse_float32_grid(factor):
    stacks, M_hat, V_hat = _coarse_grid_inputs()
    n = stacks.shape[0]
    config = d.DiagnosticConfig(
        num_directions=10,
        multiplier_bootstrap="always",
        num_bootstrap_draws=40,
        nonlinear_solver_noise_floor_factor=factor,
    )
    with _float32():
        report = d.run_diagnostic_suite(
            _affine_map_rooted_at(B_WIDE, ETA_WIDE),
            jnp.asarray(ETA_WIDE),
            B_WIDE,
            M_hat,
            V_hat,
            stacks,
            beta_dim=0,
            theta_dim=2,
            num_subjects=n,
            config=config,
        )

    bootstrap_metrics = report.check_results["multiplier_bootstrap"].metrics
    if factor > 0:
        # The suite measures the floor itself and hands it to the bootstrap.
        assert bootstrap_metrics["resolve_noise_floor"]["absolute_tolerance"] > 0
        assert report.verdict == DiagnosticVerdicts.CERTIFIED
        assert report.verdict_basis == VerdictBases.BOOTSTRAP
    else:
        # The relative tolerance alone: an exactly affine map, refused for want of precision.
        assert bootstrap_metrics["resolve_noise_floor"]["absolute_tolerance"] == 0.0
        assert report.verdict != DiagnosticVerdicts.CERTIFIED
