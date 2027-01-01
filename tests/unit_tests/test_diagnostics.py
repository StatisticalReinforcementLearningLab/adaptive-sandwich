import dataclasses
import math
import pickle
import statistics

import jax.numpy as jnp
import numpy as np
import pytest
import scipy.stats

from lifejacket import diagnostics as d
from lifejacket.constants import CheckStatuses, DiagnosticClassifications

# ---------------------------------------------------------------------------
# Shared toy maps. These are deliberately tiny, hand-derived estimating maps -- not the full RL
# pipeline -- so every test below can compare against a closed-form answer.
# ---------------------------------------------------------------------------


def _affine_map(B):
    def g_tilde(eta):
        return jnp.asarray(B) @ eta

    return g_tilde


def _scalar_quadratic_map(b, c):
    """g(eta) = b*eta + c*eta^2, root at eta=0."""

    def g_tilde(eta):
        return b * eta + c * eta**2

    return g_tilde


# ---------------------------------------------------------------------------
# 0. check_root_and_implementation's backward-residual gate: a stale/mismatched bread_factored
#    (the exact bug class this gate exists to catch -- e.g. forgetting to re-factor B_hat after
#    it changes) must not silently produce a valid-looking root correction.
# ---------------------------------------------------------------------------


def test_root_and_implementation_hard_fails_on_broken_backward_residual():
    B_true = np.diag([2.0, 3.0])
    B_wrong = np.diag([2.0, 30.0])  # factored and used to solve, instead of B_true

    def g_tilde(eta):
        return B_true @ eta - jnp.array([0.02, 0.03])

    eta_hat = jnp.zeros(2)
    g0 = np.array([-0.02, -0.03])
    # Inflated so a_root_max stays far below its own tolerance regardless of d_root -- isolates
    # this test to the backward-residual gate specifically, not a root-error coincidence.
    V_hat = np.eye(2) * 1e6
    L = np.eye(2)
    labels = ["theta_0", "theta_1"]

    result = d.check_root_and_implementation(
        g_tilde,
        eta_hat,
        g0,
        B_true,
        np.eye(2),
        d.factor_bread(B_wrong),
        L,
        labels,
        V_hat,
        d.DiagnosticConfig(),
    )

    assert result.status == CheckStatuses.FAILED
    assert "Backward relative residual" in result.message
    assert (
        result.metrics["backward_relative_residual"]
        > d.DiagnosticConfig().backward_residual_tolerance
    )
    assert result.metrics["a_root_max"] < d.DiagnosticConfig().root_error_tolerance_se


# ---------------------------------------------------------------------------
# 0b. run_input_checks: black-and-white input/data-hygiene results, kept separate from the
#     numeric checks in check_results (never folded into root_and_implementation's own status).
# ---------------------------------------------------------------------------


def test_run_input_checks_reports_pass_and_fail_without_raising():
    def passing_check():
        return None

    def failing_check():
        raise ValueError("mismatched action probabilities")

    results = d.run_input_checks(
        [("a_passes", passing_check), ("b_fails", failing_check)]
    )

    assert results["a_passes"].status == CheckStatuses.PASSED
    assert results["b_fails"].status == CheckStatuses.FAILED
    assert "mismatched action probabilities" in results["b_fails"].message


def test_run_diagnostic_suite_hard_fails_on_input_check_failure_but_keeps_it_separate():
    rng = np.random.default_rng(4)
    d_total = 2
    n = 50
    B = np.eye(d_total)

    def g_tilde(eta):
        return jnp.asarray(B) @ eta

    eta_hat = jnp.zeros(d_total)
    stacks = rng.standard_normal((n, d_total))
    stacks -= stacks.mean(axis=0)
    M_hat = (stacks.T @ stacks) / n
    joint_sandwich = M_hat / n  # B is identity here

    def failing_input_check():
        raise ValueError("could not reconstruct action probabilities")

    report = d.run_diagnostic_suite(
        g_tilde,
        eta_hat,
        B,
        M_hat,
        joint_sandwich,
        stacks,
        beta_dim=0,
        theta_dim=d_total,
        num_subjects=n,
        config=d.DiagnosticConfig(num_directions=10),
        legacy_check_callables=[
            ("action_probabilities_reconstructed", failing_input_check)
        ],
    )

    assert report.classification == DiagnosticClassifications.FAILED
    assert (
        report.input_check_results["action_probabilities_reconstructed"].status
        == CheckStatuses.FAILED
    )
    # The failure is a data-hygiene fact, not a statistical one -- root_and_implementation's own
    # status must be unaffected (this well-behaved affine map has nothing wrong with its root).
    assert (
        report.check_results["root_and_implementation"].status == CheckStatuses.PASSED
    )
    # A hard-failing input check still short-circuits the rest of the suite, same as before.
    assert set(report.check_results.keys()) == {"root_and_implementation"}


# ---------------------------------------------------------------------------
# 1. Affine estimating map: R_j = r_j = q_j = a_{j,l} = 0 up to numerical tolerance; exact
#    nonlinear and linear roots agree.
# ---------------------------------------------------------------------------


def test_affine_map_taylor_remainder_and_correction_are_zero():
    rng = np.random.default_rng(0)
    d_total = 4
    B = np.eye(d_total) + 0.05 * rng.standard_normal((d_total, d_total))
    B = B @ B.T + np.eye(d_total)
    g_tilde = _affine_map(B)
    eta_hat = jnp.zeros(d_total)
    g0 = np.zeros(d_total)
    bread_factored = d.factor_bread(B)

    deltas = rng.standard_normal((6, d_total)) * 0.1
    result = d.evaluate_taylor_remainder_and_correction(
        g_tilde, eta_hat, g0, B, bread_factored, deltas
    )

    np.testing.assert_allclose(result["R"], 0.0, atol=1e-4)
    np.testing.assert_allclose(result["r"], 0.0, atol=1e-3)
    np.testing.assert_allclose(result["c"], 0.0, atol=1e-4)
    np.testing.assert_allclose(result["q"], 0.0, atol=1e-3)


def test_affine_map_exact_and_linear_roots_agree():
    rng = np.random.default_rng(1)
    d_total = 3
    B = np.eye(d_total) + 0.05 * rng.standard_normal((d_total, d_total))
    B = B @ B.T + np.eye(d_total)
    g_tilde = _affine_map(B)
    eta_hat = jnp.zeros(d_total)
    g0 = np.zeros(d_total)
    bread_factored = d.factor_bread(B)

    s_j = rng.standard_normal(d_total) * 0.1
    delta_linear = d.solve_with_bread(bread_factored, s_j)
    config = d.DiagnosticConfig()
    solved = d.solve_exact_perturbation(
        g_tilde, eta_hat, g0, bread_factored, s_j, delta_linear, config
    )

    assert solved["converged"]
    np.testing.assert_allclose(solved["delta_nl"], delta_linear, atol=1e-4)


# ---------------------------------------------------------------------------
# 2. Scalar quadratic map: compare R_j, c_j, and the exact nonlinear-root discrepancy with
#    analytic values; verify expected radius scaling.
# ---------------------------------------------------------------------------


def test_scalar_quadratic_map_matches_closed_form_R_and_c():
    b, c = 2.0, 0.3
    g_tilde = _scalar_quadratic_map(b, c)
    eta_hat = jnp.array([0.0])
    g0 = np.array([0.0])
    B = np.array([[b]])
    bread_factored = d.factor_bread(B)

    for delta_val in (0.05, -0.05, 0.2):
        deltas = np.array([[delta_val]])
        result = d.evaluate_taylor_remainder_and_correction(
            g_tilde, eta_hat, g0, B, bread_factored, deltas
        )
        expected_R = c * delta_val**2
        expected_c = -c * delta_val**2 / b
        np.testing.assert_allclose(result["R"][0, 0], expected_R, atol=1e-5)
        np.testing.assert_allclose(result["c"][0, 0], expected_c, atol=1e-5)


def test_scalar_quadratic_map_exact_root_matches_quadratic_formula():
    b, c = 2.0, 0.3
    g_tilde = _scalar_quadratic_map(b, c)
    eta_hat = jnp.array([0.0])
    g0 = np.array([0.0])
    B = np.array([[b]])
    bread_factored = d.factor_bread(B)

    s_target = 0.05
    s_j = np.array([s_target])
    delta_linear = np.array([s_target / b])
    config = d.DiagnosticConfig(
        continuation_steps=20, nonlinear_solver_max_iterations=100
    )
    solved = d.solve_exact_perturbation(
        g_tilde, eta_hat, g0, bread_factored, s_j, delta_linear, config
    )

    # b*delta + c*delta^2 = s_target -> delta = (-b + sqrt(b^2 + 4 c s_target)) / (2c)
    expected_delta = (-b + math.sqrt(b**2 + 4 * c * s_target)) / (2 * c)
    assert solved["converged"]
    np.testing.assert_allclose(solved["delta_nl"][0], expected_delta, atol=1e-4)


def test_scalar_quadratic_map_radius_scaling():
    b, c = 2.0, 0.3
    g_tilde = _scalar_quadratic_map(b, c)
    eta_hat = jnp.array([0.0])
    g0 = np.array([0.0])
    B = np.array([[b]])
    bread_factored = d.factor_bread(B)

    base = 0.1
    r_values = {}
    a_values = {}
    se = 1.0  # arbitrary fixed target SE for this closed-form check
    for s in (0.5, 1.0, 2.0):
        deltas = np.array([[s * base]])
        result = d.evaluate_taylor_remainder_and_correction(
            g_tilde, eta_hat, g0, B, bread_factored, deltas
        )
        r_values[s] = result["r"][0]
        a_values[s] = abs(result["c"][0, 0]) / se

    # r_j ~ s^1, a_{j,l} ~ s^2 in this exactly-quadratic regime.
    ratio_r = r_values[2.0] / r_values[0.5]
    ratio_a = a_values[2.0] / a_values[0.5]
    np.testing.assert_allclose(ratio_r, 4.0, rtol=1e-3)  # (2.0/0.5)^1
    np.testing.assert_allclose(ratio_a, 16.0, rtol=1e-3)  # (2.0/0.5)^2


# ---------------------------------------------------------------------------
# 3. Equation rescaling: raw r_j may change; c_j and target-standardized a_{j,l} are invariant.
# ---------------------------------------------------------------------------


def test_equation_rescaling_changes_r_but_not_c_or_a():
    # A genuinely 2D map is needed here: for a 1D (scalar) equation, ANY rescaling trivially
    # cancels out of the norm ratio r_j = ||R||/||B delta||. Rescaling equation COMPONENTS by
    # different amounts (non-scalar D) is what should change how those components combine under
    # a Euclidean norm, while leaving c_j (which solves the same B c = -R relation either way)
    # exactly invariant.
    B = np.diag([2.0, 3.0])
    c_vals = np.array([0.3, -0.2])

    def g_tilde(eta):
        return B @ eta + c_vals * eta**2

    eta_hat = jnp.zeros(2)
    g0 = np.zeros(2)
    bread_factored = d.factor_bread(B)
    deltas = np.array([[0.1, 0.15]])
    result = d.evaluate_taylor_remainder_and_correction(
        g_tilde, eta_hat, g0, B, bread_factored, deltas
    )

    D = np.diag([7.0, 0.1])  # a NON-scalar rescaling of the estimating equation

    def g_tilde_rescaled(eta):
        return D @ g_tilde(eta)

    B_rescaled = D @ B
    bread_factored_rescaled = d.factor_bread(B_rescaled)
    g0_rescaled = D @ g0
    result_rescaled = d.evaluate_taylor_remainder_and_correction(
        g_tilde_rescaled,
        eta_hat,
        g0_rescaled,
        B_rescaled,
        bread_factored_rescaled,
        deltas,
    )

    # r_j is an equation-space ratio and is allowed (expected) to change under rescaling.
    assert not np.isclose(result["r"][0], result_rescaled["r"][0], rtol=1e-2)
    # c_j solves the same underlying correction regardless of how the equation is scaled.
    np.testing.assert_allclose(result["c"], result_rescaled["c"], atol=1e-6)

    contrast = np.array([1.0, 0.0])
    se = 1.0
    a = abs(result["c"][0] @ contrast) / se
    a_rescaled = abs(result_rescaled["c"][0] @ contrast) / se
    np.testing.assert_allclose(a, a_rescaled, atol=1e-6)


# ---------------------------------------------------------------------------
# 4. Parameter/contrast rescaling: raw q_j may change; target-standardized a_{j,l} is invariant.
# ---------------------------------------------------------------------------


def test_parameter_rescaling_changes_q_but_not_a():
    # 2D diagonal quadratic map g(eta) = B @ eta + c * eta**2 (elementwise), B diagonal.
    b_vals = np.array([2.0, 3.0])
    c_vals = np.array([0.3, -0.2])
    B = np.diag(b_vals)

    def g_tilde(eta):
        return B @ eta + c_vals * eta**2

    eta_hat = jnp.zeros(2)
    g0 = np.zeros(2)
    bread_factored = d.factor_bread(B)
    delta = np.array([[0.1, -0.05]])
    result = d.evaluate_taylor_remainder_and_correction(
        g_tilde, eta_hat, g0, B, bread_factored, delta
    )

    contrast = np.array([1.0, 0.0])
    # V_hat chosen arbitrarily but fixed for this closed-form check.
    V_hat = np.diag([0.04, 0.09])
    se_l = math.sqrt(contrast @ V_hat @ contrast)
    a = abs(result["c"][0] @ contrast) / se_l
    q = np.linalg.norm(result["c"][0]) / np.linalg.norm(delta[0])

    # Reparametrize: eta' = P @ eta with a non-uniform diagonal P (P != orthogonal).
    P = np.diag([5.0, 0.2])
    P_inv = np.linalg.inv(P)

    def g_tilde_reparam(eta_prime):
        return g_tilde(P_inv @ eta_prime)

    B_reparam = B @ P_inv
    bread_factored_reparam = d.factor_bread(B_reparam)
    delta_reparam = (P @ delta[0]).reshape(1, -1)
    result_reparam = d.evaluate_taylor_remainder_and_correction(
        g_tilde_reparam,
        P @ np.zeros(2),
        g0,
        B_reparam,
        bread_factored_reparam,
        delta_reparam,
    )

    q_reparam = np.linalg.norm(result_reparam["c"][0]) / np.linalg.norm(
        delta_reparam[0]
    )
    contrast_reparam = P_inv.T @ contrast
    V_hat_reparam = P @ V_hat @ P.T
    se_l_reparam = math.sqrt(contrast_reparam @ V_hat_reparam @ contrast_reparam)
    a_reparam = abs(result_reparam["c"][0] @ contrast_reparam) / se_l_reparam

    assert not np.isclose(q, q_reparam, rtol=1e-2)
    np.testing.assert_allclose(a, a_reparam, rtol=1e-4)
    np.testing.assert_allclose(se_l, se_l_reparam, rtol=1e-9)


# ---------------------------------------------------------------------------
# 5. Paired directions: even second-order correction, expected +/- behavior.
# ---------------------------------------------------------------------------


def test_paired_directions_quadratic_correction_is_even():
    b, c = 2.0, 0.3
    g_tilde = _scalar_quadratic_map(b, c)
    eta_hat = jnp.array([0.0])
    g0 = np.array([0.0])
    B = np.array([[b]])
    bread_factored = d.factor_bread(B)

    delta_plus = np.array([[0.1]])
    delta_minus = -delta_plus
    result_plus = d.evaluate_taylor_remainder_and_correction(
        g_tilde, eta_hat, g0, B, bread_factored, delta_plus
    )
    result_minus = d.evaluate_taylor_remainder_and_correction(
        g_tilde, eta_hat, g0, B, bread_factored, delta_minus
    )
    # For a purely quadratic (even) nonlinearity, c_j(+delta) == c_j(-delta) exactly.
    np.testing.assert_allclose(result_plus["c"], result_minus["c"], atol=1e-6)


# ---------------------------------------------------------------------------
# 6. Covariance distortion: generalized eigenvalue / SE-ratio calculations on known matrices.
# ---------------------------------------------------------------------------


def test_generalized_eigenvalues_match_hand_computation():
    # V_L (linear) = I, nonlinear_cov = diag(4, 9) -> generalized eigenvalues [4, 9], SE ratios [2, 3].
    linear_cov = np.eye(2)
    nonlinear_cov = np.diag([4.0, 9.0])
    se_ratios = d.se_ratios_from_generalized_eigenvalues(nonlinear_cov, linear_cov)
    np.testing.assert_allclose(sorted(se_ratios), [2.0, 3.0], atol=1e-8)


def test_generalized_eigenvalues_nontrivial_linear_cov():
    linear_cov = np.diag([2.0, 8.0])
    nonlinear_cov = np.diag(
        [2.0, 32.0]
    )  # ratios: 2/2=1 -> se ratio 1; 32/8=4 -> se ratio 2
    se_ratios = d.se_ratios_from_generalized_eigenvalues(nonlinear_cov, linear_cov)
    np.testing.assert_allclose(sorted(se_ratios), [1.0, 2.0], atol=1e-8)


# ---------------------------------------------------------------------------
# 7. Rank-deficient target covariance: correct identified-subspace behavior and indeterminate
#    status when needed.
# ---------------------------------------------------------------------------


def test_joint_mahalanobis_correction_handles_rank_deficient_target_covariance():
    # V_L has a zero eigenvalue direction (rank-deficient).
    V_L = np.array([[1.0, 0.0], [0.0, 0.0]])
    c_matrix = np.array([[3.0, 5.0], [1.0, 0.0]])
    result = d.joint_mahalanobis_correction(
        c_matrix, np.eye(2), V_L, rank_tolerance=1e-8
    )
    assert result["rank_deficient"]
    assert result["effective_rank"] == 1
    # Only the identified (first) coordinate contributes; second row's c has zero first coord.
    np.testing.assert_allclose(result["values"], [3.0, 1.0], atol=1e-8)


def test_run_diagnostic_suite_reports_failed_for_rank_deficient_target():
    rng = np.random.default_rng(2)
    d_total = 2
    n = 100
    B = np.eye(d_total)

    def g_tilde(eta):
        return jnp.asarray(B) @ eta

    eta_hat = jnp.zeros(d_total)
    # Construct per-subject stacks so that the second coordinate has (numerically) zero variance,
    # making the target covariance rank-deficient.
    stacks = rng.standard_normal((n, d_total))
    stacks[:, 1] = 0.0
    stacks -= stacks.mean(axis=0)
    M_hat = (stacks.T @ stacks) / n
    joint_sandwich = M_hat / n  # B is identity here

    report = d.run_diagnostic_suite(
        g_tilde,
        eta_hat,
        B,
        M_hat,
        joint_sandwich,
        stacks,
        beta_dim=0,
        theta_dim=2,
        num_subjects=n,
        config=d.DiagnosticConfig(num_directions=20),
    )
    # Rank deficiency is a measured failure (76/76 of the undercoverage hunt's zero-width
    # collapses), not a could-not-evaluate.
    assert report.classification == DiagnosticClassifications.FAILED
    assert report.check_results["bread_stability"].status == CheckStatuses.FAILED


# ---------------------------------------------------------------------------
# 8. Ill-conditioned bread: stable solves, warnings without explicit inversion, correct
#    numerical classification.
# ---------------------------------------------------------------------------


def test_ill_conditioned_bread_solves_stay_finite_and_are_flagged():
    B = np.diag([1.0, 1e-6])  # condition number ~1e6, but not singular
    M = np.eye(2)
    theta_dim = 2
    beta_dim = 0
    num_subjects = 50
    V_hat = np.linalg.solve(B, M) @ np.linalg.inv(B).T / num_subjects

    result = d.check_bread_stability(
        B, M, beta_dim, theta_dim, num_subjects, V_hat, d.DiagnosticConfig()
    )
    assert np.isfinite(result.metrics["full_bread_condition_number"])
    assert result.metrics["full_bread_condition_number"] > 1e5
    # Both status triggers fire on this fixture: V_hat = diag(1, 1e12)/n is rank 1 at
    # rank_tolerance=1e-8 (FAILED -- the measured predictor of variance collapse), and the
    # 1e-6*||B|| perturbation doubles the small diagonal entry so the second SE moves enormously
    # (INDETERMINATE on its own). Rank deficiency wins: check_bread_stability has no WARNING
    # path at all -- PASSED, INDETERMINATE (fragile SEs) or FAILED (unidentified components).
    assert result.status == CheckStatuses.FAILED
    assert result.metrics["target_covariance_rank_estimate"] < 2
    assert (
        result.metrics["numerical_sensitivity_max_relative_se_change"]
        > d.DiagnosticConfig().se_distortion_tolerance
    )

    # The bread is never explicitly inverted in factor_bread/solve_with_bread (LU-based).
    bread_factored = d.factor_bread(B)
    x = d.solve_with_bread(bread_factored, np.array([1.0, 1.0]))
    assert np.all(np.isfinite(x))


# ---------------------------------------------------------------------------
# 9. Nonlinear root failure / multiple-root behavior: continuation diagnostics and failure
#    classification.
# ---------------------------------------------------------------------------


def test_continuation_reports_nonfinite_domain_excursion():
    # g_tilde has a pole; a large enough perturbation drives the continuation path through it.
    def g_tilde(eta):
        return 1.0 / (1.0 - eta[0]) * jnp.ones(1) - 1.0

    eta_hat = jnp.array([0.0])
    g0 = np.array([0.0])
    B = np.array([[1.0]])
    bread_factored = d.factor_bread(B)

    s_j = np.array([50.0])  # forces the path toward eta -> 1, where g_tilde blows up
    delta_linear = np.array([50.0])
    config = d.DiagnosticConfig(
        continuation_steps=5, nonlinear_solver_max_iterations=10
    )
    solved = d.solve_exact_perturbation(
        g_tilde, eta_hat, g0, bread_factored, s_j, delta_linear, config
    )
    assert not solved["converged"]


def test_continuation_failure_to_converge_within_iteration_budget():
    b, c = 1.0, 5.0  # strongly nonlinear relative to the perturbation size
    g_tilde = _scalar_quadratic_map(b, c)
    eta_hat = jnp.array([0.0])
    g0 = np.array([0.0])
    B = np.array([[b]])
    bread_factored = d.factor_bread(B)

    s_j = np.array([10.0])
    delta_linear = np.array([10.0])
    config = d.DiagnosticConfig(continuation_steps=1, nonlinear_solver_max_iterations=1)
    solved = d.solve_exact_perturbation(
        g_tilde, eta_hat, g0, bread_factored, s_j, delta_linear, config
    )
    # With only a single continuation step and a single Newton iteration allowed, the one chord
    # step lands nowhere near the root of this strongly nonlinear map: at the warm start d = 10
    # the linear part exactly meets the target of 10 and the quadratic part leaves a residual of
    # 5*10^2 = 500, and the iteration budget is exhausted before a second attempt.
    assert not solved["converged"]
    assert solved["final_residual_norm"] > 1.0


# ---------------------------------------------------------------------------
# 10. Influence diagnostics: analytically known variance shares and effective counts.
# ---------------------------------------------------------------------------


def test_influence_concentration_uniform_contributions():
    n = 10
    d_total = 1
    B = np.array([[1.0]])
    bread_factored = d.factor_bread(B)
    stacks = np.ones((n, d_total))  # every subject contributes identically
    L = np.array([[1.0]])
    result = d.check_influence_concentration(
        stacks, bread_factored, L, ["target_0"], list(range(n)), d.DiagnosticConfig()
    )
    by_target = result.metrics["by_target"]["target_0"]
    np.testing.assert_allclose(by_target["p_max"], 1.0 / n, atol=1e-8)
    np.testing.assert_allclose(by_target["n_eff"], n, atol=1e-8)


def test_influence_concentration_single_dominant_subject():
    n = 10
    d_total = 1
    B = np.array([[1.0]])
    bread_factored = d.factor_bread(B)
    stacks = np.zeros((n, d_total))
    stacks[0, 0] = 100.0  # subject 0 dominates the variance entirely
    for i in range(1, n):
        stacks[i, 0] = 1.0
    L = np.array([[1.0]])
    result = d.check_influence_concentration(
        stacks, bread_factored, L, ["target_0"], list(range(n)), d.DiagnosticConfig()
    )
    by_target = result.metrics["by_target"]["target_0"]
    assert by_target["p_max"] > 0.9
    assert by_target["n_eff"] < 2.0
    assert result.status == CheckStatuses.WARNING


def test_influence_concentration_thresholds_are_overridable():
    n = 10
    B = np.array([[1.0]])
    bread_factored = d.factor_bread(B)
    stacks = np.ones((n, 1))
    stacks[0, 0] = 2.5  # a mild, sub-default concentration: p_max ~0.41, n_eff ~4.8
    L = np.array([[1.0]])

    default_result = d.check_influence_concentration(
        stacks, bread_factored, L, ["target_0"], list(range(n)), d.DiagnosticConfig()
    )
    assert default_result.status == CheckStatuses.PASSED

    stricter_p_max = d.check_influence_concentration(
        stacks,
        bread_factored,
        L,
        ["target_0"],
        list(range(n)),
        d.DiagnosticConfig(influence_p_max_tolerance=0.3),
    )
    assert stricter_p_max.status == CheckStatuses.WARNING

    stricter_n_eff = d.check_influence_concentration(
        stacks,
        bread_factored,
        L,
        ["target_0"],
        list(range(n)),
        d.DiagnosticConfig(influence_n_eff_min_floor=5.0),
    )
    assert stricter_n_eff.status == CheckStatuses.WARNING


# ---------------------------------------------------------------------------
# 11. Clopper-Pearson calculations (shared helper, now in helper_functions).
# ---------------------------------------------------------------------------

from lifejacket.helper_functions import clopper_pearson_upper_bound  # noqa: E402


def test_clopper_pearson_helper_reused_by_diagnostics_module():
    assert math.isclose(
        clopper_pearson_upper_bound(0, 59, 0.95), 1 - 0.05 ** (1 / 59), rel_tol=1e-9
    )


# ---------------------------------------------------------------------------
# 12. Reproducibility: identical perturbations and reports for a fixed seed.
# ---------------------------------------------------------------------------


def test_run_diagnostic_suite_is_reproducible_for_a_fixed_seed():
    rng = np.random.default_rng(3)
    d_total = 4
    theta_dim = 2
    beta_dim = 2
    n = 60

    B = np.eye(d_total) + 0.05 * rng.standard_normal((d_total, d_total))
    B = B @ B.T + np.eye(d_total)

    def g_tilde(eta):
        return jnp.asarray(B) @ eta

    eta_hat = jnp.zeros(d_total)
    stacks = rng.standard_normal((n, d_total))
    stacks -= stacks.mean(axis=0)
    M_hat = (stacks.T @ stacks) / n
    joint_sandwich = np.linalg.solve(B, M_hat) @ np.linalg.inv(B).T / n

    config = d.DiagnosticConfig(num_directions=8, random_seed=42)

    report_1 = d.run_diagnostic_suite(
        g_tilde,
        eta_hat,
        B,
        M_hat,
        joint_sandwich,
        stacks,
        beta_dim,
        theta_dim,
        n,
        config,
    )
    report_2 = d.run_diagnostic_suite(
        g_tilde,
        eta_hat,
        B,
        M_hat,
        joint_sandwich,
        stacks,
        beta_dim,
        theta_dim,
        n,
        config,
    )

    assert report_1.classification == report_2.classification
    np.testing.assert_allclose(
        report_1.check_results["local_nonlinearity"].metrics["per_radius"][1.0]["r"][
            "median"
        ],
        report_2.check_results["local_nonlinearity"].metrics["per_radius"][1.0]["r"][
            "median"
        ],
    )
    np.testing.assert_allclose(
        report_1.check_results["influence_concentration"].metrics["by_target"][
            "theta_0"
        ]["p_max"],
        report_2.check_results["influence_concentration"].metrics["by_target"][
            "theta_0"
        ]["p_max"],
    )


# ---------------------------------------------------------------------------
# 8. Frozen-score multiplier bootstrap (check_multiplier_bootstrap) and the SE-ratio gate it
#    shares with check_exact_nonlinear_perturbations. Each test uses a map whose perturbed
#    roots have a closed form, so the expected verdict is derivable, not tuned. The gate's own
#    properties and its rates over many seeds are in test_se_ratio_gate.py.
# ---------------------------------------------------------------------------


def _scalar_bootstrap_inputs(seed=0, n=50, stack_scale=3.0, b=1.0):
    """1-D estimating problem: root at 0, bread [[b]], per-subject stacks ~ N(0, stack_scale^2).
    Returns everything check_multiplier_bootstrap needs, with V_hat = M/(n b^2) exactly."""
    rng = np.random.default_rng(seed)
    stacks = rng.standard_normal((n, 1)) * stack_scale
    M_hat = float((stacks.T @ stacks)[0, 0]) / n
    B = np.array([[b]])
    V_hat = np.array([[M_hat / (n * b * b)]])
    return stacks, B, V_hat


def test_multiplier_bootstrap_passes_on_affine_map():
    stacks, B, V_hat = _scalar_bootstrap_inputs()
    g_tilde = _affine_map(B)
    result = d.check_multiplier_bootstrap(
        g_tilde,
        jnp.zeros(1),
        np.zeros(1),
        d.factor_bread(B),
        stacks,
        stacks.shape[0],
        np.eye(1),
        ["theta_0"],
        V_hat,
        d.DiagnosticConfig(num_bootstrap_draws=100),
    )
    assert result.status == CheckStatuses.PASSED
    ratio = result.metrics["se_ratio_by_target"]["theta_0"]
    # For an affine map the bootstrap re-solve IS the linear solve, so the uncorrected ratio's
    # only deviation from 1.0 is the sampling error of the draws -- which is the factor the
    # gate divides out, leaving exactly 1 with bounds of no width.
    assert 0.8 < ratio < 1.2
    assert result.metrics["num_converged_trials"] == result.metrics["num_trials"]
    assert result.metrics["se_ratio_draw_noise_by_target"]["theta_0"] == pytest.approx(
        ratio, abs=1e-6
    )
    for key in (
        "se_ratio_corrected_by_target",
        "se_ratio_corrected_lower_by_target",
        "se_ratio_corrected_upper_by_target",
    ):
        assert result.metrics[key]["theta_0"] == pytest.approx(1.0, abs=1e-6)
    # The range an exactly linear run's uncorrected ratio falls in is still reported.
    band_lo, band_hi = result.metrics["se_ratio_null_band"]
    assert band_lo < 1.0 < band_hi


def test_multiplier_bootstrap_fails_when_roots_inflate_relative_to_linearization():
    # g(eta) = b*w*asinh(eta/w): B at the root is b, but the perturbed root w*sinh(s/(b*w))
    # grows faster than the linear prediction s/b, so the true resampling distribution is wider
    # than the sandwich's linearization claims -- the anticonservative direction.
    stacks, B, V_hat = _scalar_bootstrap_inputs()
    n = stacks.shape[0]
    sd_s = math.sqrt(float((stacks.T @ stacks)[0, 0]) / n / n)
    w = (
        sd_s / 0.8
    )  # s/(b*w) has sd ~0.8 -> sinh inflates the SD by ~1.4x, far past the fail limit

    def g_tilde(eta):
        return jnp.asarray(B) @ (w * jnp.arcsinh(eta / w))

    result = d.check_multiplier_bootstrap(
        g_tilde,
        jnp.zeros(1),
        np.zeros(1),
        d.factor_bread(B),
        stacks,
        n,
        np.eye(1),
        ["theta_0"],
        V_hat,
        d.DiagnosticConfig(
            num_bootstrap_draws=100,
            nonlinear_solver_max_iterations=200,
        ),
    )
    assert result.status == CheckStatuses.FAILED
    assert result.metrics["se_ratio_by_target"]["theta_0"] > 1.2
    assert "se_ratio_above" in result.metrics["failure_drivers"]
    assert (
        result.metrics["se_ratio_corrected_lower_by_target"]["theta_0"]
        > result.metrics["se_ratio_fail_limit"]
    )


def test_multiplier_bootstrap_warns_when_sandwich_se_is_overstated():
    # Affine map but a V_hat inflated 4x above the truth: bootstrap SEs land at ~half the
    # sandwich SEs -- the conservative/blow-up direction reports WARNING, not FAILED.
    stacks, B, V_hat = _scalar_bootstrap_inputs()
    result = d.check_multiplier_bootstrap(
        _affine_map(B),
        jnp.zeros(1),
        np.zeros(1),
        d.factor_bread(B),
        stacks,
        stacks.shape[0],
        np.eye(1),
        ["theta_0"],
        4.0 * V_hat,
        d.DiagnosticConfig(num_bootstrap_draws=100),
    )
    assert result.status == CheckStatuses.WARNING
    assert result.metrics["se_ratio_by_target"]["theta_0"] < 0.7
    # Exactly the factor V_hat was inflated by, in SE terms: the linearized draws' known
    # standard deviation comes from the stacks and the bread, not from V_hat.
    assert result.metrics["se_ratio_corrected_by_target"]["theta_0"] == pytest.approx(
        0.5, abs=1e-6
    )
    assert result.metrics["warning_drivers"] == ["se_ratio_below"]
    assert result.metrics["failure_drivers"] == []


def test_multiplier_bootstrap_fails_when_resolve_fragility_is_confirmed():
    # g(eta) = b*w*tanh(eta/w) has range (-b*w, b*w); multiplier draws routinely exceed it, so
    # many re-solves cannot converge. With >20% of 100 trials failing, the failure rate's
    # Clopper-Pearson lower bound clears bad_direction_probability_target by an order of
    # magnitude: fragility is statistically CONFIRMED on the full trial set (no
    # optimistic-subset caveat applies to counting failures), so the check FAILS -- it must
    # never read as a confident PASS from the surviving easy draws, and no longer hides a
    # measured collapse behind INDETERMINATE either.
    stacks, B, V_hat = _scalar_bootstrap_inputs()
    n = stacks.shape[0]
    sd_s = math.sqrt(float((stacks.T @ stacks)[0, 0]) / n / n)
    w = 0.5 * sd_s  # most draws lie outside the reachable range

    def g_tilde(eta):
        return jnp.asarray(B) @ (w * jnp.tanh(eta / w))

    result = d.check_multiplier_bootstrap(
        g_tilde,
        jnp.zeros(1),
        np.zeros(1),
        d.factor_bread(B),
        stacks,
        n,
        np.eye(1),
        ["theta_0"],
        V_hat,
        d.DiagnosticConfig(num_bootstrap_draws=50),
    )
    assert result.status == CheckStatuses.FAILED
    assert result.metrics["root_failure_fraction"] > 0.2
    assert any("confirmed fragility" in w for w in result.warnings)
    (rate_criterion,) = [c for c in result.criteria if "failure rate" in c.description]
    assert rate_criterion.ok is False
    assert rate_criterion.severity == "fail"
    assert "lower confidence bound" in rate_criterion.value


def test_exact_check_passes_on_affine_map_with_few_directions():
    # Regression test for the former fixed [0.95, 1.05] se_ratios band, which failed with
    # certainty at practical direction counts (100% of 6,648 ADS-142 replicates, affine cells
    # included) because it ignored the finite-J noise of the ensemble covariance. With that
    # noise divided out of the ratio, a genuinely affine map must PASS even at J=8.
    rng = np.random.default_rng(11)
    d_total, n = 2, 60
    B = np.eye(d_total)
    stacks = rng.standard_normal((n, d_total))
    stacks -= stacks.mean(axis=0)
    M_hat = (stacks.T @ stacks) / n
    report = d.run_diagnostic_suite(
        _affine_map(B),
        jnp.zeros(d_total),
        B,
        M_hat,
        M_hat / n,
        stacks,
        beta_dim=0,
        theta_dim=d_total,
        num_subjects=n,
        config=d.DiagnosticConfig(
            num_directions=10,
            compute_exact_nonlinear_roots=True,
            num_exact_directions=8,
        ),
    )
    exact = report.check_results["exact_nonlinear_perturbation"]
    assert exact.status == CheckStatuses.PASSED
    assert exact.metrics["se_ratios_within_tolerance"] is True
    assert exact.metrics["num_converged_trials"] == exact.metrics["num_trials"]


def test_exact_check_excludes_nonconverged_solves_and_confirms_fragility():
    # g(eta) = b*clip(eta, -cap, cap): EXACTLY linear inside its solvable range, saturated
    # outside it. Directions whose targets are unreachable fail to converge; the converged ones
    # are perfectly linear. The check must exclude the failures from a^NL (no solver debris in
    # the ensemble statistics -- the converged-only a^NL is ~0 here) and report FAILED: with
    # roughly half of 30 trials failing, the failure rate's lower confidence bound clears the
    # 0.01 target, so the equation's fragility at perturbation scale is a confirmed
    # measurement, not a gap in the evidence (a PASS from the optimistically-selected subset
    # would still be unearned).
    stacks, B, V_hat = _scalar_bootstrap_inputs(seed=3)
    n = stacks.shape[0]
    sd_s = math.sqrt(float((stacks.T @ stacks)[0, 0]) / n / n)
    cap = 0.7 * sd_s  # b = 1, so ~half the |s_j| draws exceed the reachable range

    def g_tilde(eta):
        return jnp.asarray(B) @ jnp.clip(eta, -cap, cap)

    result = d.check_exact_nonlinear_perturbations(
        g_tilde,
        jnp.zeros(1),
        np.zeros(1),
        B,
        d.factor_bread(B),
        stacks,
        n,
        np.eye(1),
        ["theta_0"],
        V_hat,
        d.DiagnosticConfig(num_exact_directions=15),
    )
    assert result.status == CheckStatuses.FAILED
    assert any("confirmed fragility" in w for w in result.warnings)
    assert 0 < result.metrics["num_converged_trials"] < result.metrics["num_trials"]
    a_nl_max = result.metrics["a_nl_by_target"]["theta_0"]["max"]
    assert math.isfinite(a_nl_max)
    assert a_nl_max < 1e-3


# ---------------------------------------------------------------------------
# 8b. check_exact_nonlinear_perturbations' FAILURE directions. The branch's headline rewrite
#     (fixed [0.95, 1.05] band -> a gate that allows for finite-draw noise) had coverage only for PASSED
#     and INDETERMINATE, so every gate that can actually fail -- and the precedence rule that
#     keeps a failure standing under an unhealthy solver -- was untested on the very check
#     docs/adr/0002 uses as the answer key for calibrating the others.
#
#     Each test below isolates ONE gate: the other gates are either provably inert on its map
#     (an odd map has no mean shift; an affine map has no quantile shift) or explicitly opened up
#     via the config, so the assertion genuinely dies if the gate under test is disabled rather
#     than being propped up by a sibling gate firing on the same fixture.
# ---------------------------------------------------------------------------


def _run_scalar_exact_check(g_tilde, stacks, B, V_hat, config):
    return d.check_exact_nonlinear_perturbations(
        g_tilde,
        jnp.zeros(1),
        np.zeros(1),
        B,
        d.factor_bread(B),
        stacks,
        stacks.shape[0],
        np.eye(1),
        ["theta_0"],
        V_hat,
        config,
    )


def test_exact_check_fails_when_the_se_ratio_is_above_its_fail_limit():
    # Same inflating map as the bootstrap's anticonservative test: g(eta) = b*w*asinh(eta/w) has
    # bread b at the root but exact roots w*sinh(s/(b*w)) that grow faster than the linearization
    # predicts, so the ensemble covariance is wider than V_L. w is set so s/(b*w) has sd ~1.5,
    # which puts the SE ratio far above the fail limit rather than just past it.
    stacks, B, V_hat = _scalar_bootstrap_inputs()
    n = stacks.shape[0]
    sd_s = math.sqrt(float((stacks.T @ stacks)[0, 0]) / n / n)
    w = sd_s / 1.5

    def g_tilde(eta):
        return jnp.asarray(B) @ (w * jnp.arcsinh(eta / w))

    result = _run_scalar_exact_check(
        g_tilde,
        stacks,
        B,
        V_hat,
        # asinh is ODD, so the paired mean shift is exactly zero and that gate cannot fire here.
        # The quantile gate is opened up so the SE-ratio gate is the only live gate left.
        d.DiagnosticConfig(
            num_exact_directions=15,
            nonlinear_solver_max_iterations=200,
            quantile_shift_tolerance_se=1e6,
        ),
    )
    assert result.status == CheckStatuses.FAILED
    assert result.metrics["se_ratios_within_tolerance"] is False
    assert result.metrics["se_ratio_failed"] is True
    assert "se_ratio_above" in result.metrics["failure_drivers"]
    assert (
        result.metrics["se_ratio_corrected_lower_by_target"]["theta_0"]
        > result.metrics["se_ratio_fail_limit"]
    )
    assert result.metrics["mean_shift_se"] < result.metrics["mean_shift_threshold"]
    # No solver debris: every direction converged, so the verdict is not a censoring artifact.
    assert result.metrics["num_converged_trials"] == result.metrics["num_trials"]


def test_exact_check_fails_when_the_se_ratio_is_below_its_conservative_limit():
    # Affine map with a V_hat inflated 4x above the truth: the exact roots ARE the linear ones,
    # so the ensemble is 2x narrower than the claimed target covariance. Unlike the bootstrap
    # check (which calls the conservative direction a WARNING), the exact check treats a ratio
    # below the conservative limit on a HEALTHY solver as a failure -- there is no censoring to
    # blame it on.
    stacks, B, V_hat = _scalar_bootstrap_inputs()
    result = _run_scalar_exact_check(
        _affine_map(B),
        stacks,
        B,
        4.0 * V_hat,
        d.DiagnosticConfig(num_exact_directions=15),
    )
    assert result.status == CheckStatuses.FAILED
    assert result.metrics["se_ratio_conservative"] is True
    assert result.metrics["failure_drivers"] == ["se_ratio_below"]
    assert result.metrics["se_ratio_corrected_by_target"]["theta_0"] == pytest.approx(
        0.5, abs=1e-6
    )
    assert min(result.metrics["se_ratios"]) < result.metrics["se_ratio_null_band"][0]
    assert result.metrics["root_failure_fraction"] == 0.0


def _bounded_even_bump_map(w, curvature):
    """g(eta) = eta + c*w*(1 - exp(-(eta/w)^2)): monotone (hence globally solvable) for c < 1.16,
    with a BOUNDED even part. Bounding the even part is what makes this the clean mean-shift
    fixture: it displaces every solved root in the same direction (mean shift ~ 0.42*c SE) while
    contributing almost no extra spread (SD inflation ~ sqrt(1 + 0.11*c^2)), so the SE-ratio gate
    stays comfortably inside its null band and cannot stand in for the gate under test. A plain
    quadratic cannot do this: its even part is unbounded, so it inflates the spread and blows up
    the tail quantiles at least as fast as it shifts the mean -- and it has no root at all past
    its branch point, which censors the ensemble asymmetrically."""

    def g_tilde(eta):
        return eta + curvature * w * (1.0 - jnp.exp(-((eta / w) ** 2)))

    return g_tilde


def test_exact_check_fails_on_curvature_induced_mean_shift(monkeypatch):
    stacks, B, V_hat = _scalar_bootstrap_inputs()
    w = math.sqrt(float(V_hat[0, 0]))

    # Curvature 1.10 puts the mean shift at ~0.57 SE, above the FAILING floor (0.5 SE, the
    # displacement at which a Wald interval drops to ~92% coverage). 0.35 -- what this fixture
    # used while a single uncalibrated 0.10 floor governed both tiers -- now lands at ~0.15 SE,
    # which is a passing run by design: see DiagnosticConfig.mean_shift_tolerance_se.
    #
    # The SE-ratio gate is switched off: this bump also spreads the re-solves 1.28 times as far
    # as their linear predictions, a variance failure of its own
    # (test_multiplier_bootstrap_fails_on_curvature_induced_mean_shift).
    _without_the_se_ratio_gate(monkeypatch)
    result = _run_scalar_exact_check(
        _bounded_even_bump_map(w, 1.10),
        stacks,
        B,
        V_hat,
        # The quantile gate is opened up (a bounded even displacement necessarily moves the tail
        # quantiles too) so that the mean-shift gate is the only thing that can produce FAILED.
        d.DiagnosticConfig(
            num_exact_directions=15,
            nonlinear_solver_max_iterations=200,
            quantile_shift_tolerance_se=1e6,
        ),
    )
    assert result.status == CheckStatuses.FAILED
    assert result.metrics["mean_shift_gate_evaluable"] is True
    assert result.metrics["mean_shift_failed"] is True
    assert result.metrics["mean_shift_se"] > result.metrics["mean_shift_threshold"]
    # Under intact antithetic pairing the simulated null band collapses to zero, so the floor
    # config.mean_shift_tolerance_se is the binding threshold in this ordinary case.
    assert result.metrics["mean_shift_threshold"] == pytest.approx(
        d.DiagnosticConfig().mean_shift_tolerance_se
    )
    # Only LOCATION gates drove the failure -- the mean shift and the tail coverage, which on a
    # displacement this close to rigid measure the same thing -- and that is what routes this to
    # NOT_CERTIFIED rather than INVALID: the reported variance was not impeached.
    assert "mean_shift" in result.metrics["failure_drivers"]
    assert set(result.metrics["failure_drivers"]) <= d._LOCATION_DRIVERS
    assert d._is_location_only(result)
    assert result.metrics["num_converged_trials"] == result.metrics["num_trials"]


def test_exact_check_failed_verdict_stands_when_the_solver_is_unhealthy():
    # Status-precedence rule: FAILED from the converged subset outranks the INDETERMINATE that a
    # high non-convergence rate would otherwise produce, because excluding the non-converged
    # directions selects the EASY ones and therefore biases the distortion measurement DOWN.
    # Coordinate 0 inflates (asinh); coordinate 1 has bounded range (tanh) so a few draws are
    # unreachable and the solve fails. The two stack columns are independent, so which draws are
    # censored is unrelated to how much coordinate 0 inflates.
    rng = np.random.default_rng(7)
    n = 60
    stacks = rng.standard_normal((n, 2)) * 3.0
    stacks -= stacks.mean(axis=0)
    M_hat = (stacks.T @ stacks) / n
    B = np.eye(2)
    V_hat = M_hat / n
    sd_s = np.sqrt(np.diag(V_hat))
    w_inflating, w_bounded = sd_s[0] / 2.0, 1.3 * sd_s[1]

    def g_tilde(eta):
        return jnp.stack(
            [
                w_inflating * jnp.arcsinh(eta[0] / w_inflating),
                w_bounded * jnp.tanh(eta[1] / w_bounded),
            ]
        )

    result = d.check_exact_nonlinear_perturbations(
        g_tilde,
        jnp.zeros(2),
        np.zeros(2),
        B,
        d.factor_bread(B),
        stacks,
        n,
        np.eye(2),
        ["theta_0", "theta_1"],
        V_hat,
        d.DiagnosticConfig(
            num_exact_directions=15,
            nonlinear_solver_max_iterations=200,
            quantile_shift_tolerance_se=1e6,
            # Between this fixture's confirmed lower bound (2 failures of 30 -> 0.012) and its
            # observed fraction (0.0667): the solver reads UNHEALTHY but NOT confirmed-fragile,
            # which is the precedence this test exists to pin -- a distortion FAILED from the
            # optimistically-selected converged subset outranking the unhealthy INDETERMINATE.
            # At the default 0.01 target the confirmed-fragility rung would fire first and the
            # gates would never be consulted.
            bad_direction_probability_target=0.03,
        ),
    )
    assert result.status == CheckStatuses.FAILED
    assert result.metrics["root_failure_fraction"] > 0.03
    assert 0 < result.metrics["num_converged_trials"] < result.metrics["num_trials"]
    assert "se_ratio_above" in result.metrics["failure_drivers"]
    assert result.metrics["se_ratio_highest_target"] == "theta_0"
    assert any("optimistically selected" in w for w in result.warnings)
    # Merely unhealthy: the rate criterion stays [indeterminate]-severity, not [fail].
    (rate_criterion,) = [c for c in result.criteria if "failure rate" in c.description]
    assert rate_criterion.ok is False
    assert rate_criterion.severity == "indeterminate"


def test_multiplier_bootstrap_auto_mode_screens_on_local_nonlinearity():
    rng = np.random.default_rng(21)
    d_total, n = 2, 60
    B = np.eye(d_total)
    stacks = rng.standard_normal((n, d_total))
    stacks -= stacks.mean(axis=0)
    M_hat = (stacks.T @ stacks) / n

    def run(mode):
        return d.run_diagnostic_suite(
            _affine_map(B),
            jnp.zeros(d_total),
            B,
            M_hat,
            M_hat / n,
            stacks,
            beta_dim=0,
            theta_dim=d_total,
            num_subjects=n,
            config=d.DiagnosticConfig(
                num_directions=10,
                multiplier_bootstrap=mode,
                num_bootstrap_draws=20,
            ),
        )

    # Affine map: a_{j,l} ~ 0, local check PASSED -> the auto screen skips the bootstrap.
    assert "multiplier_bootstrap" not in run("auto").check_results
    always = run("always")
    assert "multiplier_bootstrap" in always.check_results
    assert always.check_results["multiplier_bootstrap"].status == CheckStatuses.PASSED
    assert "multiplier_bootstrap" not in run("off").check_results


def test_multiplier_bootstrap_auto_mode_runs_on_a_headline_screen_exceedance():
    # The screen's POSITIVE branch, isolated to the a_{j,l} trigger: c = 0.15 puts the headline
    # a_{j,l} at ~0.074 -- above bootstrap_screen_a_jl_threshold (0.05) but below
    # nonlinear_correction_tolerance_se (0.10), so check_local_nonlinearity itself still PASSES
    # and the headline comparison is the only thing that can start the bootstrap.
    rng = np.random.default_rng(21)
    d_total, n = 2, 60
    B = np.eye(d_total)
    stacks = rng.standard_normal((n, d_total))
    stacks -= stacks.mean(axis=0)
    M_hat = (stacks.T @ stacks) / n

    report = d.run_diagnostic_suite(
        lambda eta: eta + 0.15 * eta**2,
        jnp.zeros(d_total),
        B,
        M_hat,
        M_hat / n,
        stacks,
        beta_dim=0,
        theta_dim=d_total,
        num_subjects=n,
        config=d.DiagnosticConfig(
            num_directions=10, multiplier_bootstrap="auto", num_bootstrap_draws=20
        ),
    )
    local = report.check_results["local_nonlinearity"]
    headline = d._local_nonlinearity_headline_max(local.metrics)
    assert local.status == CheckStatuses.PASSED
    assert (
        d.DiagnosticConfig().bootstrap_screen_a_jl_threshold
        < headline
        < d.DiagnosticConfig().nonlinear_correction_tolerance_se
    )
    assert "multiplier_bootstrap" in report.check_results


def test_multiplier_bootstrap_auto_mode_runs_when_the_local_check_does_not_pass():
    # The screen's OTHER trigger: a perfectly affine map (headline a_{j,l} ~ 0, far below the
    # screen threshold) whose target covariance is rank-deficient, so check_local_nonlinearity
    # comes back INDETERMINATE. A non-PASSED local check is exactly when the linearization-free
    # second opinion is worth its cost, so the bootstrap must run despite the ~0 headline.
    rng = np.random.default_rng(23)
    d_total, n = 2, 60
    B = np.eye(d_total)
    stacks = rng.standard_normal((n, d_total))
    stacks[:, 1] = 0.0  # the second target has no identified variance
    stacks -= stacks.mean(axis=0)
    M_hat = (stacks.T @ stacks) / n

    report = d.run_diagnostic_suite(
        _affine_map(B),
        jnp.zeros(d_total),
        B,
        M_hat,
        M_hat / n,
        stacks,
        beta_dim=0,
        theta_dim=d_total,
        num_subjects=n,
        config=d.DiagnosticConfig(
            num_directions=10, multiplier_bootstrap="auto", num_bootstrap_draws=20
        ),
    )
    local = report.check_results["local_nonlinearity"]
    assert local.status != CheckStatuses.PASSED
    assert (
        d._local_nonlinearity_headline_max(local.metrics)
        < d.DiagnosticConfig().bootstrap_screen_a_jl_threshold
    )
    assert "multiplier_bootstrap" in report.check_results


# ---------------------------------------------------------------------------
# 10. check_exploration_and_weights -- the suite's only always-on hard gate besides
#     root_and_implementation, previously with no direct coverage. Positivity/overlap
#     enforcement lives HERE (the legacy input check was deliberately toothless and has been
#     removed), so both directions of every gate get a case.
# ---------------------------------------------------------------------------


def _exploration_df(probs, active=None):
    import pandas as pd

    n = len(probs)
    return pd.DataFrame(
        {
            "in_study": active if active is not None else [1] * n,
            "calendar_t": [t % 2 for t in range(n)],
            "action1prob": probs,
        }
    )


def _run_exploration_check(df, config=None, **kwargs):
    return d.check_exploration_and_weights(
        df,
        "in_study",
        "calendar_t",
        "action1prob",
        config or d.DiagnosticConfig(),
        **kwargs,
    )


def test_exploration_check_passes_on_interior_probabilities():
    result = _run_exploration_check(_exploration_df([0.3, 0.7, 0.5, 0.4]))
    assert result.status == CheckStatuses.PASSED
    assert result.metrics["action_prob_global_min"] == 0.3
    assert result.metrics["action_prob_global_max"] == 0.7


def test_exploration_check_hard_fails_on_boundary_probability():
    # Exactly 1.0 violates the OPEN interval requirement -- this is where positivity/overlap
    # is actually enforced.
    result = _run_exploration_check(_exploration_df([0.3, 1.0, 0.5, 0.4]))
    assert result.status == CheckStatuses.FAILED
    assert any("outside the open interval" in w for w in result.warnings)


def test_exploration_check_hard_fails_on_nonfinite_probability():
    result = _run_exploration_check(_exploration_df([0.3, float("nan"), 0.5, 0.4]))
    assert result.status == CheckStatuses.FAILED
    assert any("Nonfinite" in w for w in result.warnings)
    # The finiteness criterion is NOT redundant with the interval criterion: a NaN passes
    # `<= 0` / `>= 1` vacuously (NaN comparisons are always false), so the interval criterion
    # reads [ok] here and ONLY the finiteness criterion catches the NaN -- with a count, since
    # the displayed [min, max] range (pandas skipna) also cannot reveal one.
    (finite_criterion,) = [c for c in result.criteria if "finite (" in c.description]
    assert finite_criterion.ok is False
    assert finite_criterion.value == "1 of 4 nonfinite"
    (interval_criterion,) = [
        c for c in result.criteria if "strictly inside" in c.description
    ]
    assert interval_criterion.ok is True


def test_exploration_check_ignores_inactive_rows():
    # An out-of-range value on an INACTIVE row is not a violation: the policy never acted there.
    result = _run_exploration_check(
        _exploration_df([0.3, 5.0, 0.5, 0.4], active=[1, 0, 1, 1])
    )
    assert result.status == CheckStatuses.PASSED
    assert result.metrics["action_prob_global_max"] == 0.5


def test_exploration_check_enforces_supplied_design_bounds_in_both_directions():
    config = d.DiagnosticConfig(exploration_floor=0.1, exploration_ceiling=0.9)
    ok = _run_exploration_check(_exploration_df([0.1, 0.5, 0.9, 0.4]), config)
    assert ok.status == CheckStatuses.PASSED
    assert ok.metrics["fraction_at_or_near_floor"] == 0.25
    assert ok.metrics["fraction_at_or_near_ceiling"] == 0.25

    below = _run_exploration_check(_exploration_df([0.05, 0.5, 0.5, 0.4]), config)
    assert below.status == CheckStatuses.FAILED
    assert any("exploration_floor" in w for w in below.warnings)

    above = _run_exploration_check(_exploration_df([0.5, 0.95, 0.5, 0.4]), config)
    assert above.status == CheckStatuses.FAILED
    assert any("exploration_ceiling" in w for w in above.warnings)


def test_exploration_check_importance_weight_trajectories():
    # Equal final weights across subjects -> normalized ESS is exactly 1; a nonfinite weight
    # under perturbation is a hard fail.
    df = _exploration_df([0.3, 0.7, 0.5, 0.4])
    healthy = _run_exploration_check(
        df, perturbed_weight_trajectories=[{0: {1: 2.0}, 1: {1: 2.0}}]
    )
    assert healthy.status == CheckStatuses.PASSED
    assert healthy.metrics["ess_over_n_by_direction"]["median"] == 1.0

    broken = _run_exploration_check(
        df, perturbed_weight_trajectories=[{0: {1: float("inf")}, 1: {1: 2.0}}]
    )
    assert broken.status == CheckStatuses.FAILED
    assert any("Nonfinite importance weight" in w for w in broken.warnings)


# ---------------------------------------------------------------------------
# 11. check_root_and_implementation -- the two documented failure modes that had doc snippets
#     but no tests (docs/diagnostics_tutorial.md section 5, cases B and C).
# ---------------------------------------------------------------------------


def test_root_correction_beyond_tolerance_hard_fails():
    # eta_hat = 0 is NOT a root of g(eta) = eta - [1, 0]; with se = 0.1 per contrast the
    # implied correction is 10 SE -- far past root_error_tolerance_se = 0.01.
    B = np.eye(2)
    result = d.check_root_and_implementation(
        lambda eta: B @ eta - jnp.array([1.0, 0.0]),
        jnp.zeros(2),
        np.array([-1.0, 0.0]),
        B,
        np.eye(2),
        d.factor_bread(B),
        np.eye(2),
        ["theta_0", "theta_1"],
        np.eye(2) * 0.01,  # se = 0.1 per contrast
        d.DiagnosticConfig(),
    )
    assert result.status == CheckStatuses.FAILED
    np.testing.assert_allclose(result.metrics["a_root_max"], 10.0, rtol=1e-3)


def test_mismatched_supplied_derivative_warns_but_does_not_fail():
    # g_tilde really is I @ eta, but the supplied "analytic" Jacobian says diag([1, 2]) -- the
    # finite-difference spot check must flag it as a warning (g0 is exactly 0, isolating this
    # from the root-error gate).
    B_true = np.eye(2)
    B_wrong = np.diag([1.0, 2.0])
    result = d.check_root_and_implementation(
        lambda eta: B_true @ eta,
        jnp.zeros(2),
        np.zeros(2),
        B_wrong,
        np.eye(2),
        d.factor_bread(B_wrong),
        np.eye(2),
        ["theta_0", "theta_1"],
        np.eye(2),
        d.DiagnosticConfig(),
    )
    assert result.status == CheckStatuses.WARNING
    assert result.metrics["finite_difference_max_relative_error"] > 0.01


# ---------------------------------------------------------------------------
# 12. check_bread_stability -- healthy pass and the rank/fragility indeterminate paths.
# ---------------------------------------------------------------------------


def test_bread_stability_passes_on_well_conditioned_system():
    n = 50
    result = d.check_bread_stability(
        np.eye(2), np.eye(2), 0, 2, n, np.eye(2) / n, d.DiagnosticConfig()
    )
    assert result.status == CheckStatuses.PASSED
    assert result.metrics["target_covariance_rank_estimate"] == 2
    assert (
        result.metrics["numerical_sensitivity_max_relative_se_change"]
        < d.DiagnosticConfig().se_distortion_tolerance
    )


def test_bread_stability_fails_on_rank_deficient_target_covariance():
    n = 50
    result = d.check_bread_stability(
        np.eye(2), np.eye(2), 0, 2, n, np.diag([1.0, 0.0]) / n, d.DiagnosticConfig()
    )
    assert result.status == CheckStatuses.FAILED
    assert result.metrics["target_covariance_rank_estimate"] < 2
    (rank_criterion,) = [
        c for c in result.criteria if "components identified" in c.description
    ]
    assert rank_criterion.ok is False
    assert rank_criterion.severity == "fail"


def test_bread_stability_flags_numerically_fragile_standard_errors():
    # B = diag(1, 1e-5): the check's 1e-6 * ||B||-scale perturbation is ~10% of the small
    # diagonal, so that component's SE moves past se_distortion_tolerance (~9%). M is scaled
    # so V = diag(1, 1)/n stays FULL rank: with rank deficiency now a FAILED trigger, the old
    # M = I fixture (V = diag(1, 1e10)/n, rank 1) would fail on rank and this test would stop
    # exercising the sensitivity trigger at all. Fragile SEs alone are INDETERMINATE -- the
    # ADS-142 grid measured the sensitivity gate as non-predictive of real variance failure
    # (and conservative when it fires), so it never earns FAILED on its own.
    n = 50
    B = np.diag([1.0, 1e-5])
    M = np.diag([1.0, 1e-10])
    V = np.linalg.solve(B, M) @ np.linalg.inv(B).T / n
    result = d.check_bread_stability(B, M, 0, 2, n, V, d.DiagnosticConfig())
    assert result.status == CheckStatuses.INDETERMINATE
    assert result.metrics["target_covariance_rank_estimate"] == 2
    assert (
        result.metrics["numerical_sensitivity_max_relative_se_change"]
        > d.DiagnosticConfig().se_distortion_tolerance
    )


# ---------------------------------------------------------------------------
# 13. check_jacobian_drift -- pass on an affine map, warn when the Jacobian moves by more than
#     the contraction threshold (rho >= 1) within the sampled perturbation range.
# ---------------------------------------------------------------------------


def _drift_inputs(seed=5, n=25, stack_scale=5.0):
    rng = np.random.default_rng(seed)
    stacks = rng.standard_normal((n, 1)) * stack_scale
    return stacks, np.array([[1.0]])


def test_jacobian_drift_passes_on_affine_map():
    stacks, B = _drift_inputs()
    result = d.check_jacobian_drift(
        _affine_map(B),
        jnp.zeros(1),
        B,
        d.factor_bread(B),
        stacks,
        stacks.shape[0],
        d.DiagnosticConfig(),
    )
    assert result.status == CheckStatuses.PASSED
    assert result.metrics["rho_max"] < 0.1


def test_jacobian_drift_warns_when_contraction_threshold_crossed():
    # g(eta) = eta + 10*eta^2 has Dg = 1 + 20*eta: at sandwich-scale path points (~0.2 here)
    # rho = |Dg - 1| = |20*eta| crosses 1 well inside the sampled range.
    stacks, B = _drift_inputs()

    def g_tilde(eta):
        return eta + 10.0 * eta**2

    result = d.check_jacobian_drift(
        g_tilde,
        jnp.zeros(1),
        B,
        d.factor_bread(B),
        stacks,
        stacks.shape[0],
        d.DiagnosticConfig(),
    )
    assert result.status == CheckStatuses.WARNING
    assert result.metrics["rho_max"] >= 1.0


# ---------------------------------------------------------------------------
# 14. check_multiplier_bootstrap's mean-shift gate -- even curvature displaces the resampled
#     roots systematically, which no SE ratio can see.
# ---------------------------------------------------------------------------


def _run_scalar_bootstrap(g_tilde, stacks, B, V_hat, config):
    return d.check_multiplier_bootstrap(
        g_tilde,
        jnp.zeros(1),
        np.zeros(1),
        d.factor_bread(B),
        stacks,
        stacks.shape[0],
        np.eye(1),
        ["theta_0"],
        V_hat,
        config,
    )


def test_multiplier_bootstrap_fails_on_curvature_induced_mean_shift():
    stacks, B, V_hat = _scalar_bootstrap_inputs()
    w = math.sqrt(float(V_hat[0, 0]))

    result = _run_scalar_bootstrap(
        _bounded_even_bump_map(w, 1.10),
        stacks,
        B,
        V_hat,
        d.DiagnosticConfig(
            num_bootstrap_draws=100, nonlinear_solver_max_iterations=200
        ),
    )
    assert result.status == CheckStatuses.FAILED
    assert result.metrics["mean_shift_gate_evaluable"] is True
    assert result.metrics["mean_shift_failed"] is True
    assert "mean_shift" in result.metrics["failure_drivers"]
    assert result.metrics["mean_shift_se"] > result.metrics["mean_shift_threshold"]
    # The solver is healthy (every draw is globally solvable), so fragility is not what
    # produced this verdict.
    assert result.metrics["num_converged_trials"] == result.metrics["num_trials"]
    assert "solver_fragility" not in result.metrics["failure_drivers"]
    # The SE ratio fails here as well, and no curvature of this fixture family avoids it: a
    # bounded even bump big enough to displace the mean by the failing 0.5 SE inflates the SD by
    # ~30% on the way (1.28 times at this curvature, by quadrature; measured across widths
    # 0.3-1.1 SE). That is a property of smooth monotone maps, not a gap in the gate -- a
    # location-ONLY bootstrap FAILURE is tested against _derive_verdict directly instead, in the
    # verdict-routing tests.
    assert "se_ratio_above" in result.metrics["failure_drivers"]
    assert result.metrics["se_ratio_corrected_by_target"]["theta_0"] == pytest.approx(
        1.28, abs=0.05
    )
    assert (
        result.metrics["se_ratio_corrected_lower_by_target"]["theta_0"]
        > result.metrics["se_ratio_fail_limit"]
    )


def test_multiplier_bootstrap_fails_on_confirmed_fragility_of_a_censored_ensemble():
    # TWO deliberate behavior changes, in sequence. First (older): this fixture
    # (g(eta) = eta + 0.8*eta^2) used to assert FAILED on a mean shift of 0.214 SE -- an
    # artifact: the map has NO root once a draw passes its branch point, so ~27% of the
    # re-solves fail and roughly a third of the converged rows lose their antithetic partner;
    # measured on complete +/- pairs only, the genuine displacement is ~0.088 SE, below the
    # practical-significance floor -- so the assertion moved to INDETERMINATE and the real
    # curvature-induced FAILED lives in the test above, on a globally solvable map. Second
    # (current): the 27% failure fraction is itself the finding -- its lower confidence bound
    # clears bad_direction_probability_target, so "no root past the branch point" is a
    # CONFIRMED fragility of the estimating equation and the check FAILS on that, not on the
    # censoring-artifact mean shift (whose pair-only statistic must still stay under its
    # threshold, pinned below).
    stacks, B, V_hat = _scalar_bootstrap_inputs()

    result = _run_scalar_bootstrap(
        lambda eta: eta + 0.8 * eta**2,
        stacks,
        B,
        V_hat,
        d.DiagnosticConfig(num_bootstrap_draws=100),
    )
    assert result.status == CheckStatuses.FAILED
    assert any("confirmed fragility" in w for w in result.warnings)
    assert (
        result.metrics["root_failure_fraction"]
        > d.DiagnosticConfig().bad_direction_probability_target
    )
    # Rows whose antithetic partner did not converge are dropped from the location statistic.
    assert (
        result.metrics["mean_shift_num_rows"] < result.metrics["num_converged_trials"]
    )
    assert result.metrics["mean_shift_se"] <= result.metrics["mean_shift_threshold"]
    assert any("complete +/- pairs only" in w for w in result.warnings)


# ---------------------------------------------------------------------------
# 15. sample_multiplier_perturbations' multiplier distributions. The whole frozen-score bootstrap
#     rests on nu being mean-0/variance-1: a typo in Mammen's two-point constants leaves the
#     draws looking perfectly reasonable while every re-solve carries a systematic score offset,
#     which no downstream assertion about SE ratios would notice.
# ---------------------------------------------------------------------------


def _recover_multipliers(distribution, num_subjects=200, num_draws=200, seed=0):
    """Recovers the raw nu draws. With per-subject stacks == I_n and bread == I_n, the sampler's
    s_b = (nu @ stacks)/n is exactly nu/n, so the multipliers are readable off its output."""
    stacks = np.eye(num_subjects)
    _, S = d.sample_multiplier_perturbations(
        stacks,
        d.factor_bread(np.eye(num_subjects)),
        num_subjects,
        num_draws,
        seed,
        distribution,
    )
    return S * num_subjects


def test_multiplier_distributions_are_mean_zero_unit_variance():
    for distribution in ("rademacher", "mammen", "gaussian"):
        nu = _recover_multipliers(distribution)
        # 40,000 draws: the sample mean's own sd is 0.005 and the sample variance's is ~0.007,
        # so these margins are ~10 sd wide and cannot be tripped by Monte Carlo noise alone.
        assert abs(float(nu.mean())) < 0.05, distribution
        assert abs(float(nu.var(ddof=1)) - 1.0) < 0.05, distribution


def test_mammen_multipliers_match_the_two_point_distribution():
    nu = _recover_multipliers("mammen")
    sqrt5 = math.sqrt(5.0)
    support = np.unique(nu)
    np.testing.assert_allclose(
        sorted(support), [(1.0 - sqrt5) / 2.0, (1.0 + sqrt5) / 2.0], atol=1e-12
    )
    # Mammen's defining third property, and the one that pins the point masses: with mean 0 and
    # variance 1 already fixed, E[nu^3] = 1 leaves exactly one two-point distribution, so this
    # catches a swapped or mistyped prob_low that the first two moments alone would tolerate.
    assert abs(float((nu**3).mean()) - 1.0) < 0.1


def test_rademacher_multipliers_are_plus_or_minus_one():
    np.testing.assert_allclose(
        sorted(np.unique(_recover_multipliers("rademacher"))), [-1.0, 1.0]
    )


def test_unknown_multiplier_distribution_raises():
    with pytest.raises(ValueError, match="Unknown bootstrap_multiplier_distribution"):
        d.sample_multiplier_perturbations(
            np.eye(4), d.factor_bread(np.eye(4)), 4, 2, 0, "student_t"
        )


# ---------------------------------------------------------------------------
# 16. leave_one_out_theta_sensitivity, driven through its only production caller.
# ---------------------------------------------------------------------------


def test_leave_one_out_shift_matches_the_closed_form_for_a_mean_estimator():
    # Scalar mean estimator: g_i(theta) = theta - y_i, so B = [[1]] and stacks_i = theta_hat - y_i
    # (which sum to zero at the root). Excluding subject i leaves an average of
    # -(theta_hat - y_i)/(n-1), and one Newton step from theta_hat moves theta by
    # +(theta_hat - y_i)/(n-1) -- i.e. away from the excluded subject's observation.
    rng = np.random.default_rng(5)
    n = 12
    y = rng.standard_normal(n) * 2.0
    theta_hat = float(y.mean())
    stacks = (theta_hat - y).reshape(n, 1)
    B = np.array([[1.0]])

    result = d.check_influence_concentration(
        stacks,
        d.factor_bread(B),
        np.array([[1.0]]),
        ["theta_0"],
        list(range(n)),
        d.DiagnosticConfig(
            compute_leave_one_out_sensitivity=True, leave_one_out_top_k=3
        ),
        B_hat=B,
        theta_dim=1,
    )

    loo = result.metrics["leave_one_out_sensitivity"]
    assert len(loo) == 3
    # The subjects checked are the most influential ones: the largest |y_i - theta_hat|.
    expected_subjects = set(np.argsort(-np.abs(y - theta_hat))[:3].tolist())
    assert {entry["subject_id"] for entry in loo} == expected_subjects
    for entry in loo:
        i = entry["subject_id"]
        np.testing.assert_allclose(
            entry["one_step_theta_shift"][0],
            (theta_hat - y[i]) / (n - 1),
            rtol=1e-10,
        )


def test_leave_one_out_sensitivity_is_off_by_default():
    stacks = np.arange(6.0).reshape(6, 1)
    B = np.array([[1.0]])
    result = d.check_influence_concentration(
        stacks,
        d.factor_bread(B),
        np.array([[1.0]]),
        ["theta_0"],
        list(range(6)),
        d.DiagnosticConfig(),
        B_hat=B,
        theta_dim=1,
    )
    assert "leave_one_out_sensitivity" not in result.metrics


# ---------------------------------------------------------------------------
# 17. REGRESSION: a g_tilde that is undefined off the observed point. Probing out to 1.5x the
#     sandwich scale routinely leaves the domain of a log/logit/sqrt-shaped estimating function.
#     The nonfinite rows used to reach solve_with_bread's check_finite=True LU solve, which
#     raised out of the always-on local-nonlinearity check and destroyed the ENTIRE report --
#     no diagnostic_report.pkl at all, from a condition the suite is supposed to measure.
# ---------------------------------------------------------------------------


def _censoring_inputs(seed=13, n=40, d_total=2):
    rng = np.random.default_rng(seed)
    stacks = rng.standard_normal((n, d_total))
    stacks -= stacks.mean(axis=0)
    M_hat = (stacks.T @ stacks) / n
    return stacks, np.eye(d_total), M_hat, M_hat / n


def _run_local_nonlinearity(g_tilde, stacks, B, V_hat, num_directions):
    d_total = B.shape[0]
    return d.check_local_nonlinearity(
        g_tilde,
        jnp.zeros(d_total),
        np.zeros(d_total),
        B,
        d.factor_bread(B),
        stacks,
        stacks.shape[0],
        np.eye(d_total),
        [f"theta_{i}" for i in range(d_total)],
        V_hat,
        d.DiagnosticConfig(num_directions=num_directions),
    )


def _nan_off_the_root_map(d_total):
    def g_tilde(eta):
        at_root = jnp.all(eta == 0.0)
        return jnp.where(at_root, jnp.zeros(d_total), jnp.full(d_total, jnp.nan))

    return g_tilde


def test_local_nonlinearity_fails_on_a_fully_undefined_neighborhood_without_raising():
    # TOTAL censoring is a measured failure, not an unevaluable probe set: every probe point
    # at sampling scale returned a nonfinite g_tilde, so the linearization the adjusted
    # sandwich relies on has no domain there. (Partial censoring keeps its WARNING /
    # INDETERMINATE ladder -- see the test below.)
    stacks, B, _, V_hat = _censoring_inputs()
    result = _run_local_nonlinearity(
        _nan_off_the_root_map(B.shape[0]), stacks, B, V_hat, num_directions=6
    )
    assert result.status == CheckStatuses.FAILED
    assert result.metrics["domain_censored_fraction"] == 1.0
    assert result.metrics["num_domain_censored_probes"] == result.metrics["num_probes"]
    assert any("undefined (nonfinite)" in w for w in result.warnings)
    assert any("nonfinite at ALL" in w for w in result.warnings)
    (survival_criterion,) = [
        c for c in result.criteria if "stayed well-defined" in c.description
    ]
    assert survival_criterion.ok is False
    assert survival_criterion.severity == "fail"


def test_local_nonlinearity_downgrades_to_warning_under_partial_censoring():
    # Undefined only in one half-space, so roughly a third of the headline-radius probes are lost
    # while the rest stay perfectly affine: every surviving statistic is finite and clean, but a
    # clean pass on an optimistically-selected subset is not a pass.
    stacks, B, _, V_hat = _censoring_inputs()
    cap = 0.5 * float(np.sqrt(V_hat[0, 0]))

    def g_tilde(eta):
        undefined = eta[0] > cap
        return jnp.where(undefined, jnp.full(B.shape[0], jnp.nan), jnp.asarray(B) @ eta)

    result = _run_local_nonlinearity(g_tilde, stacks, B, V_hat, num_directions=8)
    assert result.status == CheckStatuses.WARNING
    assert 0.0 < result.metrics["domain_censored_fraction"] < 1.0
    assert any("undefined (nonfinite)" in w for w in result.warnings)
    headline = result.metrics["per_radius"][result.metrics["headline_radius"]]
    assert 0.0 < headline["domain_censored_fraction"] <= 0.5
    # The surviving probes still support finite statistics -- censoring is reported, not fatal.
    for summary in headline["a_by_target"].values():
        assert math.isfinite(summary["max"])
        assert math.isfinite(summary["exceedance_fraction"])


def test_run_diagnostic_suite_survives_an_undefined_neighborhood():
    # The report-destroying case end to end: previously this raised out of run_diagnostic_suite.
    stacks, B, M_hat, V_hat = _censoring_inputs()
    report = d.run_diagnostic_suite(
        _nan_off_the_root_map(B.shape[0]),
        jnp.zeros(B.shape[0]),
        B,
        M_hat,
        V_hat,
        stacks,
        beta_dim=0,
        theta_dim=B.shape[0],
        num_subjects=stacks.shape[0],
        config=d.DiagnosticConfig(num_directions=6),
    )
    assert isinstance(report, d.DiagnosticReport)
    assert report.classification == DiagnosticClassifications.FAILED
    assert report.check_results["local_nonlinearity"].status == CheckStatuses.FAILED
    assert (
        report.check_results["local_nonlinearity"].metrics["domain_censored_fraction"]
        == 1.0
    )


# ---------------------------------------------------------------------------
# 18. REGRESSION: the mean-shift gate's simulated null band. With unpaired draws b_L is raw
#     sampling noise of size sqrt(chi2_dim / J) -- ~0.26 SE in one dimension at J = 15 -- which
#     the former fixed 0.10 comparison read as curvature on provably affine maps (16 of 20 seeds).
# ---------------------------------------------------------------------------

# The single uncalibrated floor both mean-shift tiers used to share. Kept as a literal so the
# band regression below still measures itself against the comparison it was written to kill,
# rather than drifting with whatever the calibrated floors are set to today.
_SUPERSEDED_FIXED_MEAN_SHIFT_FLOOR = 0.10


def test_mean_shift_gate_does_not_fire_on_an_affine_map_with_unpaired_directions():
    seeds = range(8)
    observed = []
    for seed in seeds:
        stacks, B, V_hat = _scalar_bootstrap_inputs(seed=seed)
        result = _run_scalar_exact_check(
            _affine_map(B),
            stacks,
            B,
            V_hat,
            d.DiagnosticConfig(random_seed=seed, paired_directions=False),
        )
        metrics = result.metrics
        assert metrics["mean_shift_gate_evaluable"] is True
        # Without antithetic cancellation the band -- not the fixed floor -- is what binds at
        # the WARN tier, which is the tier the old fixed 0.10 comparison corresponded to.
        assert (
            metrics["mean_shift_warn_threshold"]
            > 2 * _SUPERSEDED_FIXED_MEAN_SHIFT_FLOOR
        )
        assert metrics["mean_shift_warn_threshold"] == pytest.approx(
            metrics["mean_shift_null_upper"]
        )
        observed.append(
            (
                metrics["mean_shift_se"] > metrics["mean_shift_warn_threshold"],
                metrics["mean_shift_se"] > _SUPERSEDED_FIXED_MEAN_SHIFT_FLOOR,
            )
        )

    # The band's nominal false-positive rate is 5%, so a lone exceedance across eight seeds is
    # expected behavior rather than a defect; the old fixed comparison fired on most of them.
    assert sum(exceeds_band for exceeds_band, _ in observed) <= 1
    assert sum(exceeds_old_fixed for _, exceeds_old_fixed in observed) >= 4


def test_mean_shift_floor_binds_under_intact_antithetic_pairing():
    # The other half of the contract: with complete +/- pairs the linear parts cancel identically,
    # so the simulated null band collapses to zero and config.mean_shift_tolerance_se -- the
    # practical-significance floor -- is the threshold that actually governs the ordinary case.
    stacks, B, V_hat = _scalar_bootstrap_inputs()
    result = _run_scalar_exact_check(
        _affine_map(B), stacks, B, V_hat, d.DiagnosticConfig()
    )
    assert result.status == CheckStatuses.PASSED
    assert result.metrics["mean_shift_null_upper"] < 1e-9
    assert result.metrics["mean_shift_threshold"] == pytest.approx(
        d.DiagnosticConfig().mean_shift_tolerance_se
    )
    assert result.metrics["mean_shift_warn_threshold"] == pytest.approx(
        d.DiagnosticConfig().mean_shift_warn_tolerance_se
    )
    assert result.metrics["mean_shift_num_rows"] == result.metrics["num_trials"]


# ---------------------------------------------------------------------------
# 19. REGRESSION: check_bread_stability's rank gate is judged on the TARGET covariance
#     (L V_hat L^T), not on the full joint sandwich. Judging it on the joint sandwich made the
#     gate unfireable at any real study scale: the healthy beta blocks alone keep the joint rank
#     well above theta_dim no matter how singular the theta block is.
# ---------------------------------------------------------------------------


def _joint_with_singular_theta_block(beta_dim=3, num_updates=2, theta_dim=2, n=50):
    d_total = beta_dim * num_updates + theta_dim
    V = np.eye(d_total) / n
    V[-1, -1] = 0.0  # the last theta contrast is not identified
    return np.eye(d_total), np.eye(d_total), V, beta_dim, theta_dim, n


def test_bread_stability_rank_gate_fires_on_a_singular_theta_block_with_healthy_betas():
    B, M, V, beta_dim, theta_dim, n = _joint_with_singular_theta_block()
    config = d.DiagnosticConfig()
    L, _ = d.default_contrast_matrix(B.shape[0] - theta_dim, theta_dim, config)

    result = d.check_bread_stability(B, M, beta_dim, theta_dim, n, V, config, L=L)

    assert result.status == CheckStatuses.FAILED
    assert result.metrics["target_covariance_dim"] == theta_dim
    assert result.metrics["target_covariance_rank_estimate"] < theta_dim
    assert len(result.metrics["target_covariance_eigenvalues"]) == theta_dim
    assert any("rank estimate" in w for w in result.warnings)
    # Why the old full-joint computation could never see this: the beta blocks are healthy and
    # full-rank, so the joint spectrum has 7 of 8 nonzero eigenvalues -- comfortably above
    # theta_dim = 2 -- and the gate stayed silent while a target contrast was unidentified.
    joint_eigvals = np.linalg.eigvalsh(V)
    joint_rank = int(
        np.sum(joint_eigvals > config.rank_tolerance * joint_eigvals.max())
    )
    assert joint_rank > theta_dim


def test_bread_stability_rank_gate_is_judged_on_the_supplied_contrast():
    B, M, V, beta_dim, theta_dim, n = _joint_with_singular_theta_block()
    config = d.DiagnosticConfig()

    def single_contrast(index):
        L = np.zeros((1, B.shape[0]))
        L[0, index] = 1.0
        return d.check_bread_stability(B, M, beta_dim, theta_dim, n, V, config, L=L)

    identified = single_contrast(-2)
    assert identified.metrics["target_covariance_dim"] == 1
    assert identified.metrics["target_covariance_rank_estimate"] == 1
    assert identified.status == CheckStatuses.PASSED

    unidentified = single_contrast(-1)
    assert unidentified.metrics["target_covariance_dim"] == 1
    assert unidentified.metrics["target_covariance_rank_estimate"] == 0
    assert unidentified.status == CheckStatuses.FAILED


# ---------------------------------------------------------------------------
# 20. REGRESSION: an unevaluable distortion gate is never a pass. One non-identified target used
#     to disable the SE comparison for EVERY target (an all-or-nothing np.all(isfinite(ratios))), so a
#     healthy target's SE went uncompared and the check still reported PASSED.
# ---------------------------------------------------------------------------


def _one_dead_target_inputs(seed=17, n=50):
    """Two targets, the second with identically zero per-subject contributions -- hence zero
    sandwich SE, an unevaluable ratio, and a singular target covariance."""
    rng = np.random.default_rng(seed)
    stacks = np.zeros((n, 2))
    stacks[:, 0] = rng.standard_normal(n) * 3.0
    stacks[:, 0] -= stacks[:, 0].mean()
    M_hat = (stacks.T @ stacks) / n
    return stacks, np.eye(2), M_hat / n


def _run_two_target_bootstrap(g_tilde, stacks, B, V_hat, config):
    return d.check_multiplier_bootstrap(
        g_tilde,
        jnp.zeros(2),
        np.zeros(2),
        d.factor_bread(B),
        stacks,
        stacks.shape[0],
        np.eye(2),
        ["live", "dead"],
        V_hat,
        config,
    )


def test_multiplier_bootstrap_is_indeterminate_when_a_target_cannot_be_compared():
    stacks, B, V_hat = _one_dead_target_inputs()
    result = _run_two_target_bootstrap(
        _affine_map(B), stacks, B, V_hat, d.DiagnosticConfig(num_bootstrap_draws=60)
    )
    assert result.status == CheckStatuses.INDETERMINATE
    assert result.metrics["se_ratio_band_unevaluable_targets"] == ["dead"]
    assert any("no identified target variance" in w for w in result.warnings)
    assert result.metrics["se_ratio_unjudged_targets"] == ["dead"]
    assert result.metrics["se_ratio_gate_evaluable"] is False
    # The healthy target WAS compared and reads exactly 1; the verdict is INDETERMINATE
    # because of the target that could not be compared at all, not because of this one.
    assert result.metrics["se_ratio_corrected_by_target"]["live"] == pytest.approx(
        1.0, abs=1e-6
    )
    assert math.isnan(result.metrics["se_ratio_corrected_by_target"]["dead"])


def test_multiplier_bootstrap_still_fails_on_a_healthy_target_beside_a_dead_one():
    # The hole the all-or-nothing gate left open: a failing ratio on the identified target
    # must produce FAILED even though a sibling target has no SE to compare against.
    stacks, B, V_hat = _one_dead_target_inputs()
    w = math.sqrt(float(V_hat[0, 0])) / 1.5

    def g_tilde(eta):
        return jnp.stack([w * jnp.arcsinh(eta[0] / w), eta[1]])

    result = _run_two_target_bootstrap(
        g_tilde,
        stacks,
        B,
        V_hat,
        d.DiagnosticConfig(num_bootstrap_draws=60, nonlinear_solver_max_iterations=200),
    )
    assert result.status == CheckStatuses.FAILED
    assert result.metrics["se_ratio_band_unevaluable_targets"] == ["dead"]
    assert result.metrics["se_ratio_highest_target"] == "live"
    assert (
        result.metrics["se_ratio_corrected_lower_by_target"]["live"]
        > result.metrics["se_ratio_fail_limit"]
    )
    assert any("anticonservative" in w for w in result.warnings)


def test_exact_check_is_indeterminate_when_the_se_ratio_gate_cannot_be_evaluated():
    # A singular target covariance makes the generalized eigenproblem unsolvable (scipy's eigh
    # needs a positive-definite B), so no joint se_ratios exist, and the dead target has no SE
    # for the per-target comparison either. Not everything was measured, so nothing passed.
    stacks, B, V_hat = _one_dead_target_inputs()
    result = d.check_exact_nonlinear_perturbations(
        _affine_map(B),
        jnp.zeros(2),
        np.zeros(2),
        B,
        d.factor_bread(B),
        stacks,
        stacks.shape[0],
        np.eye(2),
        ["live", "dead"],
        V_hat,
        d.DiagnosticConfig(num_exact_directions=10),
    )
    assert result.status == CheckStatuses.INDETERMINATE
    assert result.metrics["se_ratios_within_tolerance"] is None
    assert result.metrics["se_ratio_unjudged_targets"] == ["dead"]
    assert all(math.isnan(ratio) for ratio in result.metrics["se_ratios"])
    assert result.metrics["root_failure_fraction"] == 0.0
    assert any("could not be evaluated" in w for w in result.warnings)


def test_exact_check_reports_a_finding_on_a_live_target_beside_a_dead_one():
    # A target with no SE cannot be judged, which blocks a pass. It must not turn a measured
    # finding on its sibling into "unknown": the check fails, and se_ratios_within_tolerance
    # says False, not None.
    stacks, B, V_hat = _one_dead_target_inputs()
    w = math.sqrt(float(V_hat[0, 0])) / 1.5

    def g_tilde(eta):
        return jnp.stack([w * jnp.arcsinh(eta[0] / w), eta[1]])

    result = d.check_exact_nonlinear_perturbations(
        g_tilde,
        jnp.zeros(2),
        np.zeros(2),
        B,
        d.factor_bread(B),
        stacks,
        stacks.shape[0],
        np.eye(2),
        ["live", "dead"],
        V_hat,
        d.DiagnosticConfig(
            num_exact_directions=60, nonlinear_solver_max_iterations=200
        ),
    )
    assert result.status == CheckStatuses.FAILED
    assert result.metrics["se_ratio_unjudged_targets"] == ["dead"]
    assert result.metrics["se_ratio_gate_evaluable"] is False
    assert result.metrics["se_ratio_failed"] is True
    assert result.metrics["se_ratio_highest_target"] == "live"
    assert result.metrics["se_ratios_within_tolerance"] is False


# ---------------------------------------------------------------------------
# 21. check_jacobian_drift's memory bound. Its num_directions * len(drift_path_samples) reverse-
#     mode Jacobians of the whole stacked system are the most backward-pass-expensive thing in
#     the suite; chunking them must not change a single reported number.
# ---------------------------------------------------------------------------


def test_jacobian_drift_is_invariant_to_the_row_chunk_size():
    rng = np.random.default_rng(5)
    n, dim = 25, 3
    stacks = rng.standard_normal((n, dim)) * 5.0
    B = np.eye(dim)

    def g_tilde(eta):
        return jnp.asarray(B) @ eta + 0.5 * eta**2

    def rho_at(chunk_size):
        return d.check_jacobian_drift(
            g_tilde,
            jnp.zeros(dim),
            B,
            d.factor_bread(B),
            stacks,
            n,
            d.DiagnosticConfig(jacobian_row_chunk_size=chunk_size),
        ).metrics["rho_by_direction"]

    unchunked = rho_at(None)  # auto: below the auto policy's threshold, so unchunked
    # 0 forces unchunked, 1/2 do not divide out_dim = 3, 3 is exactly out_dim, 8 exceeds it.
    for chunk_size in (0, 1, 2, 3, 8):
        np.testing.assert_allclose(rho_at(chunk_size), unchunked, rtol=1e-7, atol=1e-9)


def test_jacobian_drift_rejects_a_negative_row_chunk_size():
    stacks, B = _drift_inputs()
    with pytest.raises(ValueError, match="non-negative"):
        d.check_jacobian_drift(
            _affine_map(B),
            jnp.zeros(1),
            B,
            d.factor_bread(B),
            stacks,
            stacks.shape[0],
            d.DiagnosticConfig(jacobian_row_chunk_size=-1),
        )


def test_diagnostic_config_resolves_a_missing_chunk_size_from_an_older_pickle():
    # DiagnosticConfig instances are pickled alongside cluster runs (analyze_dataset's
    # --diagnostic_config_pickle path), so a config written before this field existed must still
    # answer for it -- and still round-trip through dataclasses.asdict into tolerances_used.
    stale = pickle.loads(pickle.dumps(d.DiagnosticConfig()))
    stale.__dict__.pop("jacobian_row_chunk_size")
    assert stale.jacobian_row_chunk_size is None
    assert "jacobian_row_chunk_size" in dataclasses.asdict(stale)


# ---------------------------------------------------------------------------
# 9. DiagnosticReport.verdict -- the decision-level summary (certified / conservative /
#    uncertifiable / invalid). Unit tests pin the precedence ladder of _derive_verdict with
#    synthetic CheckResults; suite-level tests confirm the wiring end-to-end on an affine map.
# ---------------------------------------------------------------------------

from lifejacket.constants import DiagnosticVerdicts, VerdictBases  # noqa: E402


def _cr(name, status, metrics=None):
    return d.CheckResult(name=name, status=status, metrics=metrics or {})


def test_derive_verdict_precedence_ladder():
    config = d.DiagnosticConfig()
    passed_local = _cr("local_nonlinearity", CheckStatuses.PASSED)

    # Any FAILED check -> invalid.
    verdict, _ = d._derive_verdict(
        {
            "exploration_and_weights": _cr(
                "exploration_and_weights", CheckStatuses.FAILED
            )
        },
        {},
        False,
        2,
        config,
    )
    assert verdict == DiagnosticVerdicts.INVALID

    # Rank-deficient target covariance -> invalid even with every status clean (the
    # zero-width-CI collapse mode: bread_stability reads indeterminate at worst, but the rank
    # metric is the condition that identified 76/76 collapses in the undercoverage hunt).
    verdict, _ = d._derive_verdict(
        {
            "local_nonlinearity": passed_local,
            "bread_stability": _cr(
                "bread_stability",
                CheckStatuses.INDETERMINATE,
                {"target_covariance_rank_estimate": 1},
            ),
        },
        {},
        False,
        2,
        config,
    )
    assert verdict == DiagnosticVerdicts.INVALID

    # Indeterminate (fragility/censoring) without rank deficiency -> uncertifiable.
    verdict, _ = d._derive_verdict(
        {
            "local_nonlinearity": passed_local,
            "multiplier_bootstrap": _cr(
                "multiplier_bootstrap", CheckStatuses.INDETERMINATE
            ),
        },
        {},
        False,
        2,
        config,
    )
    assert verdict == DiagnosticVerdicts.UNCERTIFIABLE

    # An INDETERMINATE INPUT row (an input prerequisite that never ran, e.g. under
    # suppress_all_data_checks) -> uncertifiable even when every statistical check passed:
    # unvalidated inputs cannot certify. Before the rows were passed into the suite this
    # combination read CERTIFIED, exit 0.
    verdict, _ = d._derive_verdict(
        {"local_nonlinearity": passed_local},
        {
            "first_wave_input_checks": _cr(
                "first_wave_input_checks", CheckStatuses.INDETERMINATE
            )
        },
        False,
        2,
        config,
    )
    assert verdict == DiagnosticVerdicts.UNCERTIFIABLE

    # A PASSED input row changes nothing.
    verdict, _ = d._derive_verdict(
        {"local_nonlinearity": passed_local},
        {
            "first_wave_input_checks": _cr(
                "first_wave_input_checks", CheckStatuses.PASSED
            )
        },
        False,
        2,
        config,
    )
    assert verdict == DiagnosticVerdicts.CERTIFIED

    # The screen called for the bootstrap (local not PASSED) and it never ran -> uncertifiable:
    # no verdict layer means no verdict, not a pass.
    verdict, _ = d._derive_verdict(
        {"local_nonlinearity": _cr("local_nonlinearity", CheckStatuses.WARNING)},
        {},
        False,
        2,
        config,
    )
    assert verdict == DiagnosticVerdicts.UNCERTIFIABLE

    # Calibrated conservatism signals -> conservative (bootstrap low-side SE-ratio WARNING here;
    # influence WARNING is the other path).
    verdict, _ = d._derive_verdict(
        {
            "local_nonlinearity": passed_local,
            "multiplier_bootstrap": _cr("multiplier_bootstrap", CheckStatuses.WARNING),
        },
        {},
        False,
        2,
        config,
    )
    assert verdict == DiagnosticVerdicts.CONSERVATIVE

    verdict, _ = d._derive_verdict(
        {
            "local_nonlinearity": passed_local,
            "influence_concentration": _cr(
                "influence_concentration", CheckStatuses.WARNING
            ),
        },
        {},
        False,
        2,
        config,
    )
    assert verdict == DiagnosticVerdicts.CONSERVATIVE

    # Quiet run, no bootstrap needed -> certified via the screen.
    verdict, basis = d._derive_verdict(
        {"local_nonlinearity": passed_local}, {}, False, 2, config
    )
    assert (verdict, basis) == (DiagnosticVerdicts.CERTIFIED, VerdictBases.SCREEN)


def test_suite_verdict_certified_by_bootstrap_on_affine_map():
    rng = np.random.default_rng(31)
    d_total, n = 2, 60
    B = np.eye(d_total)
    stacks = rng.standard_normal((n, d_total))
    stacks -= stacks.mean(axis=0)
    M_hat = (stacks.T @ stacks) / n

    report = d.run_diagnostic_suite(
        _affine_map(B),
        jnp.zeros(d_total),
        B,
        M_hat,
        M_hat / n,
        stacks,
        beta_dim=0,
        theta_dim=d_total,
        num_subjects=n,
        config=d.DiagnosticConfig(
            num_directions=10,
            multiplier_bootstrap="always",
            num_bootstrap_draws=40,
        ),
    )
    assert report.verdict == DiagnosticVerdicts.CERTIFIED
    assert report.verdict_basis == VerdictBases.BOOTSTRAP
    # classification is untouched by the verdict layer.
    assert report.classification == DiagnosticClassifications.LOCALLY_SUPPORTED


def test_suite_verdict_certified_by_screen_when_bootstrap_not_called_for():
    rng = np.random.default_rng(32)
    d_total, n = 2, 60
    B = np.eye(d_total)
    stacks = rng.standard_normal((n, d_total))
    stacks -= stacks.mean(axis=0)
    M_hat = (stacks.T @ stacks) / n

    report = d.run_diagnostic_suite(
        _affine_map(B),
        jnp.zeros(d_total),
        B,
        M_hat,
        M_hat / n,
        stacks,
        beta_dim=0,
        theta_dim=d_total,
        num_subjects=n,
        config=d.DiagnosticConfig(num_directions=10, multiplier_bootstrap="auto"),
    )
    assert "multiplier_bootstrap" not in report.check_results
    assert report.verdict == DiagnosticVerdicts.CERTIFIED
    assert report.verdict_basis == VerdictBases.SCREEN


# ---------------------------------------------------------------------------
# The two re-solve optimizations that ship ON by default (divergence abort,
# starvation early stop). Both are verdict-preservation claims, and the whole
# point of each is that it changes cost and NOTHING else -- so every test here
# asserts equality against the same run with the optimization disabled, rather
# than asserting any particular status. Adversarial review found these shipped
# with zero coverage; a regression in either is invisible without these.
# ---------------------------------------------------------------------------


def _abort_flag_configs(**overrides):
    """The same config with the abort on and off, so a test can diff the two runs."""
    on = d.DiagnosticConfig(nonlinear_solver_divergence_abort=True, **overrides)
    off = d.DiagnosticConfig(nonlinear_solver_divergence_abort=False, **overrides)
    return on, off


def test_divergence_abort_does_not_reclassify_converging_solves():
    # The abort's ONLY licence is that it fires on solves that were going to fail anyway. If it
    # ever turns a converged trial into a failed one it moves the failure fraction, which moves
    # the status -- so the converged COUNT is the thing to pin, on a map curved enough that a
    # good fraction of solves genuinely struggle.
    stacks, B, V_hat = _scalar_bootstrap_inputs()
    n = stacks.shape[0]

    def g_tilde(eta):
        return jnp.asarray(B) @ (eta + 0.6 * eta**2)

    def run(config):
        return d.check_multiplier_bootstrap(
            g_tilde,
            jnp.zeros(1),
            np.zeros(1),
            d.factor_bread(B),
            stacks,
            n,
            np.eye(1),
            ["theta_0"],
            V_hat,
            config,
        )

    on_config, off_config = _abort_flag_configs(
        num_bootstrap_draws=40, nonlinear_solver_max_iterations=60
    )
    with_abort, without_abort = run(on_config), run(off_config)

    # An abort can only ever turn converged into failed, so an unchanged count is proof of zero
    # false aborts rather than mere evidence of them.
    assert (
        with_abort.metrics["num_converged_trials"]
        == without_abort.metrics["num_converged_trials"]
    )
    assert with_abort.status == without_abort.status
    # And the ensemble statistics the verdict is actually read off are untouched. Keyed by
    # target label, so compare per label rather than as an array.
    with_ratios = with_abort.metrics["se_ratio_by_target"]
    without_ratios = without_abort.metrics["se_ratio_by_target"]
    assert set(with_ratios) == set(without_ratios)
    for label, ratio in with_ratios.items():
        np.testing.assert_allclose(ratio, without_ratios[label])


def test_divergence_abort_is_reported_and_can_be_switched_off():
    stacks, B, V_hat = _scalar_bootstrap_inputs()
    n = stacks.shape[0]

    def g_tilde(eta):
        return jnp.asarray(B) @ jnp.tanh(eta * 8.0)

    def run(config):
        return d.check_multiplier_bootstrap(
            g_tilde,
            jnp.zeros(1),
            np.zeros(1),
            d.factor_bread(B),
            stacks,
            n,
            np.eye(1),
            ["theta_0"],
            V_hat,
            config,
        )

    on_config, off_config = _abort_flag_configs(
        num_bootstrap_draws=30, nonlinear_solver_max_iterations=50
    )
    with_abort, without_abort = run(on_config), run(off_config)

    # The count is reported either way, and the escape hatch really does disable the mechanism.
    assert "num_divergence_aborted_trials" in with_abort.metrics
    assert without_abort.metrics["num_divergence_aborted_trials"] == 0
    assert with_abort.metrics["num_divergence_aborted_trials"] >= 0


def test_starvation_early_stop_preserves_status_and_reports_truncation():
    # The stop may only fire once the maximum still-attainable converged count has fallen below
    # the three trials any ensemble statistic needs. On a map where nothing converges it should
    # fire, report the truncation honestly, and reach the same status as the untruncated run.
    stacks, B, V_hat = _scalar_bootstrap_inputs()
    n = stacks.shape[0]

    def g_tilde(eta):
        # Wildly oscillatory: the chord solve cannot land anywhere.
        return jnp.asarray(B) @ jnp.sin(eta * 400.0)

    def run(mode):
        return d.check_multiplier_bootstrap(
            g_tilde,
            jnp.zeros(1),
            np.zeros(1),
            d.factor_bread(B),
            stacks,
            n,
            np.eye(1),
            ["theta_0"],
            V_hat,
            d.DiagnosticConfig(
                num_bootstrap_draws=20,
                nonlinear_solver_max_iterations=8,
                perturbation_early_stop=mode,
            ),
        )

    stopped, full = run("starvation"), run("off")

    assert stopped.status == full.status
    assert stopped.metrics["num_planned_trials"] == full.metrics["num_planned_trials"]
    if stopped.metrics["early_stopped"]:
        # A truncated ensemble must never masquerade as a complete one.
        assert stopped.metrics["num_trials"] < stopped.metrics["num_planned_trials"]
        assert stopped.metrics["early_stop_reason"] == d.EARLY_STOP_REASON_STARVATION
        assert stopped.metrics["num_draws_executed"] <= 20
        # It can only ever skip the last MIN_CONVERGED_TRIALS_FOR_ENSEMBLE - 1 trials.
        skipped = stopped.metrics["num_planned_trials"] - stopped.metrics["num_trials"]
        assert skipped <= d.MIN_CONVERGED_TRIALS_FOR_ENSEMBLE - 1


def test_batched_bootstrap_resolves_auto_is_refused():
    # Batching is known to change verdicts on reachable fixtures, so "auto" must never select
    # it -- only an explicit "always" may reach the driver.
    config = d.DiagnosticConfig(batched_bootstrap_resolves="auto")
    assert d._resolve_bootstrap_batch_width(config, num_planned_trials=1000) == 0
    always = d.DiagnosticConfig(batched_bootstrap_resolves="always")
    assert d._resolve_bootstrap_batch_width(always, num_planned_trials=1000) > 0
    off = d.DiagnosticConfig(batched_bootstrap_resolves="off")
    assert d._resolve_bootstrap_batch_width(off, num_planned_trials=1000) == 0


# ---------------------------------------------------------------------------
# 10. format_diagnostic_summary / diagnostics_flagged -- the end-of-run surface: the one block
#     a reader who scrolled straight to the bottom must be able to act on, and the single
#     definition of "flagged" the CLI's exit status and the consent gate both consume.
# ---------------------------------------------------------------------------


def _summary_report(**overrides):
    fields = dict(
        classification=DiagnosticClassifications.FAILED,
        check_results={
            "bread_stability": d.CheckResult(
                name="bread_stability",
                status=CheckStatuses.FAILED,
                warnings=[
                    "Target SEs changed by 99.99% under a numerically negligible "
                    "(1.0e-06 relative) perturbation of B_hat -- this indicates numerical "
                    "fragility distinct from statistical identification.",
                    "Second flag.",
                    "Third flag.",
                ],
            ),
            "influence_concentration": d.CheckResult(
                name="influence_concentration",
                status=CheckStatuses.PASSED,
                criteria=[
                    d.CriterionResult(
                        description="effective sample at least 2.0 subjects",
                        value="worst 5.0 of 20",
                        ok=True,
                        severity="warn",
                    ),
                    d.CriterionResult(
                        description=(
                            "a deliberately very long criterion description that cannot "
                            "possibly fit on a single detail line together with its value, "
                            "so its marker must be re-aligned after wrapping"
                        ),
                        value="largest 39.8%",
                        ok=False,
                        severity="warn",
                    ),
                    d.CriterionResult(
                        description="a criterion its data could not evaluate",
                        value="not evaluable",
                        ok=None,
                    ),
                    d.CriterionResult(
                        description="a measured quantity with no calibrated threshold",
                        value="85% in the worst direction",
                        ok=None,
                        severity="info",
                    ),
                    d.CriterionResult(
                        description="a criterion whose measured value is itself long",
                        value=(
                            "a measured value long enough that wrapping must split it "
                            "across two detail lines"
                        ),
                        ok=True,
                    ),
                    d.CriterionResult(
                        description="a hard criterion",
                        value="0.5",
                        ok=False,
                    ),
                    d.CriterionResult(
                        description="a soft identifiability criterion",
                        value="3 of 4",
                        ok=False,
                        severity="indeterminate",
                    ),
                ],
            ),
        },
        input_check_results={
            "action_probabilities_reconstructed": d.CheckResult(
                name="action_probabilities_reconstructed",
                status=CheckStatuses.PASSED,
            ),
        },
        metrics={},
        tolerances_used={},
        warnings=[],
        monte_carlo_counts={},
        target_labels=[],
        rank_diagnostics={},
        verdict=DiagnosticVerdicts.INVALID,
        verdict_basis="",
    )
    fields.update(overrides)
    return d.DiagnosticReport(**fields)


def test_format_diagnostic_summary_lists_every_check_and_the_verdict():
    summary = d.format_diagnostic_summary(
        _summary_report(),
        pipeline_rows=[
            (
                "joint_bread_condition_number",
                CheckStatuses.FAILED,
                "cond = 1.473e+13 > 1e+12",
            )
        ],
    )
    for expected in (
        "action_probabilities_reconstructed",
        "bread_stability",
        "influence_concentration",
        "joint_bread_condition_number",
        "FAILED",
        "PASSED",
        "messages from the check:",
        # RETARGETED 2026-09-02: previously pinned "(+2 more flags)". Every message is now
        # listed in full -- on a failing run the elided ones were exactly the explanation for a
        # status the gate line could not account for.
        "- Second flag.",
        "- Third flag.",
        "VERDICT: INVALID -- DO NOT REPORT the adjusted sandwich variance",
    ):
        assert expected in summary
    # INVERTED on 2026-09-02: long detail texts are now WRAPPED into the detail column rather
    # than truncated there. These messages end in the specific numbers and target names that
    # say what actually went wrong, so cutting at a fixed width reliably discarded the
    # actionable half and left the boilerplate. Every line still stays terminal-width readable.
    assert all(len(line) <= 130 for line in summary.splitlines())
    # The tail of the fixture's long warning -- the first thing truncation used to eat.
    # Checked against whitespace-normalized text, since wrapping may put a line break anywhere
    # inside the phrase.
    flattened_summary = " ".join(summary.split())
    assert "distinct from statistical identification." in flattened_summary
    # Wrapped remainder is indented to the detail column, so the name/status columns stay
    # scannable instead of continuation text starting at column 0.
    continuation_lines = [
        line
        for line in summary.splitlines()
        if line.strip() and line.startswith(" " * d._SUMMARY_DETAIL_INDENT)
    ]
    assert continuation_lines
    # The rules span the full row rather than a narrower fixed width, so no row hangs past the
    # end of its own box.
    rule_lengths = {
        len(line) for line in summary.splitlines() if set(line) in ({"="}, {"-"})
    }
    assert rule_lengths == {d._SUMMARY_TOTAL_WIDTH}
    assert max(len(line) for line in summary.splitlines()) <= d._SUMMARY_TOTAL_WIDTH
    # The verdict is the last substantive line, so it cannot scroll away above a wall of rows.
    assert "VERDICT:" in summary.splitlines()[-2]


def test_format_diagnostic_summary_includes_a_status_and_verdict_key():
    # The summary is read by people who did not run the suite and will not go looking for
    # CheckStatuses or DiagnosticVerdicts, so every status and verdict it can print is spelled
    # out in the block itself.
    summary = d.format_diagnostic_summary(_summary_report())

    assert "CHECK STATUS KEY" in summary
    assert "VERDICT KEY" in summary
    for status, meaning in d._STATUS_LEGEND.items():
        assert status.upper() in summary
        assert meaning in summary
    # Sourced from _VERDICT_ACTION_PHRASES rather than restated, so the key cannot drift from
    # the action phrase the verdict line itself prints.
    for verdict, action in d._VERDICT_ACTION_PHRASES.items():
        # The DISPLAYED label, not the stored value: NOT_CERTIFIED renders as "NOT CERTIFIED"
        # while the wire value keeps its underscore for pickled reports and downstream
        # comparisons.
        assert d._verdict_label(verdict) in summary
        assert action in summary

    # ORDER, retargeted 2026-09-02: the CHECKS KEY now leads the legend (what the rows are must
    # come before what their columns mean), so the first bread_stability occurrence is its
    # checks-key description, ABOVE the status key. The whole legend still sits above the rows,
    # and the verdict stays the last substantive line.
    assert summary.index("CHECKS KEY") < summary.index("CHECK STATUS KEY")
    assert summary.index("CHECK STATUS KEY") < summary.index("VERDICT KEY")
    # The units note and the docs pointer travel with the checks key.
    assert "fractions of the reported standard error" in summary
    assert "docs/diagnostics.md" in summary
    assert "VERDICT:" in summary.splitlines()[-2]


def test_format_diagnostic_summary_colors_are_opt_in_and_atomic():
    """
    color=True wraps each status/verdict token in its mapped ANSI color; color=False (and the
    non-tty auto default under pytest) emits none. "NOT CERTIFIED" is pinned as ONE orange
    token: a shorter-token-first bug would render an uncolored NOT beside a green CERTIFIED,
    inverting the meaning at a glance.
    """
    report = _summary_report(verdict=DiagnosticVerdicts.NOT_CERTIFIED)
    plain = d.format_diagnostic_summary(report, color=False)
    assert "\x1b[" not in plain
    # The auto default under pytest (captured stdout, not a tty) is also plain.
    assert "\x1b[" not in d.format_diagnostic_summary(report)

    colored = d.format_diagnostic_summary(report, color=True)
    assert "\x1b[32mPASSED\x1b[0m" in colored  # status green
    assert "\x1b[31mFAILED\x1b[0m" in colored  # status red
    assert "\x1b[38;5;141mINDETERMINATE\x1b[0m" in colored  # status purple
    assert "\x1b[38;5;208mNOT CERTIFIED\x1b[0m" in colored  # verdict orange, one unit
    assert "\x1b[31mDO NOT REPORT\x1b[0m" in colored  # the instruction itself, red
    assert "NOT \x1b" not in colored  # never a bare NOT beside a colored CERTIFIED
    # Per-criterion outcome markers are individually colored, keyed to their own ok/severity
    # (the fixture's influence row carries one of each), not to the row's overall status.
    assert "\x1b[32m[ok]\x1b[0m" in colored
    assert "\x1b[31m[fail]\x1b[0m" in colored
    assert "\x1b[38;5;208m[warn]\x1b[0m" in colored
    assert "\x1b[38;5;141m[indeterminate]\x1b[0m" in colored
    assert "\x1b[38;5;141m[not evaluated]\x1b[0m" in colored
    assert "\x1b[90m[no gate]\x1b[0m" in colored
    # Each criterion's measured VALUE is cyan -- on every line it touches when it wraps, so a
    # value split across two lines carries its own start/reset on each (an unterminated color
    # would bleed into the padding and the next line's text).
    assert "\x1b[36mworst 5.0 of 20\x1b[0m" in colored
    colored_lines = colored.splitlines()
    first_half_index = next(
        index
        for index, line in enumerate(colored_lines)
        if "whose measured value is itself long" in line
    )
    assert colored_lines[first_half_index].count("\x1b[36m") == 1
    assert colored_lines[first_half_index].rstrip().endswith("\x1b[0m")
    second_half = colored_lines[first_half_index + 1]
    assert second_half.lstrip().startswith("\x1b[36m")
    assert "detail lines\x1b[0m" in second_half
    # Stripping the codes recovers the plain block exactly -- color is presentation only.
    import re as _re

    assert _re.sub("\x1b\\[[0-9;]*m", "", colored) == plain


def test_format_diagnostic_summary_right_aligns_criterion_markers():
    """
    Each criterion renders as "- description: value" with its outcome marker flush against the
    summary's right edge -- ON THE CRITERION'S LAST LINE even when the text wraps, so the
    markers form one scannable column. Severity maps ok=False to [fail]/[warn]/[indeterminate]
    and ok=None to [not evaluated], independent of the row's overall status.
    """
    summary = d.format_diagnostic_summary(_summary_report())
    lines = summary.splitlines()
    assert "criteria:" in summary

    def line_with(marker, fragment=""):
        (line,) = [line for line in lines if line.endswith(marker) and fragment in line]
        return line

    # Marker-terminated lines all end at the same right edge, with a dot leader running from
    # the value to the marker so the eye can track across the gap.
    import re as _re

    for marker, fragment in [
        ("[ok]", "worst 5.0 of 20"),
        ("[warn]", ""),
        ("[not evaluated]", "not evaluable"),
        ("[fail]", "0.5"),
        ("[indeterminate]", "3 of 4"),
        ("[no gate]", ""),
    ]:
        line = line_with(marker, fragment)
        assert len(line) == d._SUMMARY_TOTAL_WIDTH
        assert _re.search(r" \.{2,} \[", line), line
    # The deliberately over-long criterion wrapped: its description starts on one line and its
    # marker lands on a LATER line (the value's), still flush right.
    start_index = next(
        index
        for index, line in enumerate(lines)
        if "deliberately very long criterion" in line
    )
    assert not lines[start_index].endswith("[warn]")
    marker_index = next(
        index
        for index, line in enumerate(lines[start_index:], start=start_index)
        if line.endswith("[warn]")
    )
    assert marker_index > start_index
    assert "largest 39.8%" in lines[marker_index]

    # The other wrapping fallback: when the value fills its line, the marker cannot fit after
    # it and takes a leader line of its own -- still flush right at the same column.
    own_line = line_with("[no gate]")
    assert own_line.strip().startswith(".")
    assert len(own_line) == d._SUMMARY_TOTAL_WIDTH
    value_line_index = next(
        index
        for index, line in enumerate(lines)
        if "a measured quantity with no calibrated threshold" in line
    )
    assert "85% in the worst direction" in lines[value_line_index]
    assert lines[value_line_index + 1] == own_line


def test_format_diagnostic_summary_with_no_report_renders_did_not_run():
    summary = d.format_diagnostic_summary(None, suite_error="ValueError: boom")
    assert "DID NOT RUN" in summary
    assert "ValueError: boom" in summary
    assert "VERDICT: UNAVAILABLE" in summary


def test_diagnostics_flagged_definition():
    # Verdict-first: only the two do-not-report verdicts flag.
    assert d.diagnostics_flagged(_summary_report(verdict=DiagnosticVerdicts.INVALID))
    assert d.diagnostics_flagged(
        _summary_report(verdict=DiagnosticVerdicts.UNCERTIFIABLE)
    )
    assert not d.diagnostics_flagged(
        _summary_report(verdict=DiagnosticVerdicts.CERTIFIED)
    )
    assert not d.diagnostics_flagged(
        _summary_report(verdict=DiagnosticVerdicts.CONSERVATIVE)
    )
    # Pre-verdict reports (empty string) fall back to classification.
    assert d.diagnostics_flagged(
        _summary_report(verdict="", classification=DiagnosticClassifications.FAILED)
    )
    assert not d.diagnostics_flagged(
        _summary_report(
            verdict="", classification=DiagnosticClassifications.LOCALLY_SUPPORTED
        )
    )
    # No report at all (the suite crashed): an unevaluated run must read as flagged.
    assert d.diagnostics_flagged(None)


# ---------------------------------------------------------------------------
# 21. The mean-shift gate's TWO tiers, and the verdict routing that keeps a LOCATION finding
#     from being reported as a VARIANCE finding. The single 0.10 floor these replace was never
#     calibrated against coverage: it entered docs/adr/0002 as the a-priori answer-key
#     definition of "material distortion" and survived as the floor. On a 4,994-replicate
#     mixed-effects run whose sandwich SE matched the empirical SD to three digits it FAILED
#     39% of replicates -- all mean-shift-only -- and printed "DO NOT REPORT the adjusted
#     sandwich variance" over a variance its own SE band had just confirmed.
# ---------------------------------------------------------------------------


def _narrow_bump_map(w, curvature, width):
    """
    A bump of width `width * SE` rather than the 1-SE bump of _bounded_even_bump_map.

    Narrowing it is what isolates LOCATION from SPREAD, which is the whole point of having a
    warn tier to test: past a couple of bump widths the map is g(eta) ~ eta + curvature*w, an
    affine map with an intercept, so it displaces every solved root by nearly the same amount
    while leaving the spread almost untouched. Monotone (hence globally solvable) while
    0.858 * curvature / width < 1.
    """

    def g_tilde(eta):
        return eta + curvature * w * (1.0 - jnp.exp(-((eta / (width * w)) ** 2)))

    return g_tilde


def _without_the_tail_coverage_gate(monkeypatch):
    """
    Switch off the tail-coverage gate, for tests of the MEAN-SHIFT gate alone. A displacement
    that moves the average re-solve 0.3-0.5 SE cannot be built so that it leaves the tails in
    place: the estimating function must vanish at the estimate, so the root of the unperturbed
    problem stays put, and the chord solver needs the map's slope within (0, 2), so the
    displacement can only rise away from that root gradually -- which leaves the tails displaced
    MORE than the average. The narrow bump, for one, moves its tails ~0.55 SE to the average's
    ~0.38 and fails the tail-coverage gate outright
    (test_a_tail_displacement_is_a_location_finding_in_both_resolve_checks).
    """
    monkeypatch.setattr(d, "_wald_coverage_levels", lambda config: (0.0, 0.0))


def _without_the_se_ratio_gate(monkeypatch):
    """
    Switch off the SE-ratio gate, for tests of the LOCATION gates alone. A map that displaces
    the re-solved roots also changes their spread, for the reason given in
    _without_the_tail_coverage_gate: the displacement builds up over a stretch of the map, and
    the roots are pulled apart across it. By quadrature, the narrow bump's re-solves have 1.07
    times the standard deviation of their linear predictions and the 1-SE bump's (curvature
    1.10) 1.28 times -- past the gate's warning limit (1.044) and its failing one (1.116). The
    simulated range the ratio used to be judged against was too wide to see the first and saw
    the second on some draws only; test_se_ratio_gate.py's
    test_the_se_ratio_gate_reads_the_spread_of_a_displacing_map covers what is read now.
    """
    monkeypatch.setattr(d, "_se_ratio_limits", lambda config: (0.0, math.inf, math.inf))


def _tail_bends_map(w, depth):
    """
    g(eta) = eta - depth*w*[exp(-(eta/w - 2)^2/0.72) + exp(-(eta/w + 2)^2/0.72)]: two bends about
    0.6 SE wide, confined to +/-2 SE -- the shape PR #79's re-review of 992e9ad used to show what
    both location gates missed. Near s = +/-2 SE the roots are pushed the same way by ~depth SE,
    so both tail quantiles move together (outward at the top, inward at the bottom) while the
    average moves only ~0.24*depth SE and the spread barely changes. At depth 0.5 a 95% Wald
    interval covers ~92.3%, yet the mean shift (~0.12 SE) sits far under its 0.30 warn floor.
    Monotone while depth < 0.99; the constant makes it vanish at the estimate.
    """
    offset = 2.0 * math.exp(-4.0 / 0.72)

    def g_tilde(eta):
        x = eta / w
        return eta - depth * w * (
            jnp.exp(-((x - 2.0) ** 2) / 0.72)
            + jnp.exp(-((x + 2.0) ** 2) / 0.72)
            - offset
        )

    return g_tilde


def test_exact_check_warns_rather_than_fails_on_a_moderate_mean_shift(monkeypatch):
    # ~0.39 SE: past the warn floor (0.30, ~1 coverage point) and under the failing one
    # (0.50, ~3 points). The old single floor made this identical to a 5-SE displacement.
    #
    # Run at the DEFAULT quantile tolerance, on the narrow bump (which displaces the roots
    # without widening them). This test used to switch the quantile gate off with 1e6, which
    # hid that the gate failed every such run as a variance finding: both tails move ~0.55 SE
    # together, far past the 0.10 tolerance, while their width barely changes. That same tail
    # displacement fails the tail-coverage gate, which is switched off here so the mean-shift
    # tiers are what is tested. So is the SE-ratio gate, which reads the narrow bump's 7% of
    # extra spread as a warn-tier width finding wherever it has the draws to bound it.
    _without_the_tail_coverage_gate(monkeypatch)
    _without_the_se_ratio_gate(monkeypatch)
    stacks, B, V_hat = _scalar_bootstrap_inputs()
    w = math.sqrt(float(V_hat[0, 0]))
    result = _run_scalar_exact_check(
        _narrow_bump_map(w, 0.55, 0.5),
        stacks,
        B,
        V_hat,
        d.DiagnosticConfig(
            num_exact_directions=15,
            nonlinear_solver_max_iterations=200,
        ),
    )
    (shifts,) = result.metrics["quantile_shifts_se"].values()
    tolerance = d.DiagnosticConfig().quantile_shift_tolerance_se
    assert abs(shifts["location_shift_se"]) > tolerance
    assert abs(shifts["width_shift_se"]) < tolerance
    assert result.status == CheckStatuses.WARNING
    assert result.metrics["mean_shift_warned"] is True
    assert result.metrics["mean_shift_failed"] is False
    assert result.metrics["warning_drivers"] == ["mean_shift"]
    assert result.metrics["failure_drivers"] == []
    warn = result.metrics["mean_shift_warn_threshold"]
    assert (
        warn < result.metrics["mean_shift_se"] < result.metrics["mean_shift_threshold"]
    )
    # The coverage consequence is reported alongside the raw SE count, because the SE count is
    # not something a reader can act on and the coverage is.
    assert 0.93 < result.metrics["mean_shift_worst_contrast_wald_coverage"] < 0.95


def test_multiplier_bootstrap_warns_on_a_location_only_mean_shift(monkeypatch):
    # With the tail-coverage and SE-ratio gates off, the narrow bump's mean shift is the only
    # thing the bootstrap has to say -- a WARNING, and one that must NOT read as the calibrated
    # "variance inflated" CONSERVATIVE signal.
    _without_the_tail_coverage_gate(monkeypatch)
    _without_the_se_ratio_gate(monkeypatch)
    stacks, B, V_hat = _scalar_bootstrap_inputs()
    w = math.sqrt(float(V_hat[0, 0]))
    result = _run_scalar_bootstrap(
        _narrow_bump_map(w, 0.55, 0.5),
        stacks,
        B,
        V_hat,
        d.DiagnosticConfig(
            num_bootstrap_draws=100, nonlinear_solver_max_iterations=200
        ),
    )
    assert result.status == CheckStatuses.WARNING
    assert result.metrics["warning_drivers"] == ["mean_shift"]
    assert result.metrics["num_converged_trials"] == result.metrics["num_trials"]


def _bootstrap_result(status, failure_drivers=None, warning_drivers=None, **extra):
    metrics = {"mean_shift_se": 0.6, "mean_shift_threshold": 0.5, **extra}
    if failure_drivers is not None:
        metrics["failure_drivers"] = failure_drivers
    if warning_drivers is not None:
        metrics["warning_drivers"] = warning_drivers
    return _cr("multiplier_bootstrap", status, metrics)


def test_location_only_failure_is_not_certified_rather_than_invalid():
    # The headline routing change. A mean-shift-only FAILURE means the Wald interval is not
    # supported (so: not a pass) while the SE comparison passed (so: the variance is not
    # impeached, and INVALID's "DO NOT REPORT the adjusted sandwich variance" would be false).
    config = d.DiagnosticConfig()
    verdict, _ = d._derive_verdict(
        {
            "local_nonlinearity": _cr("local_nonlinearity", CheckStatuses.PASSED),
            "multiplier_bootstrap": _bootstrap_result(
                CheckStatuses.FAILED, failure_drivers=["mean_shift"]
            ),
        },
        {},
        False,
        1,
        config,
    )
    assert verdict == DiagnosticVerdicts.NOT_CERTIFIED

    # A failure with ANY variance driver alongside it stays INVALID.
    verdict, _ = d._derive_verdict(
        {
            "local_nonlinearity": _cr("local_nonlinearity", CheckStatuses.PASSED),
            "multiplier_bootstrap": _bootstrap_result(
                CheckStatuses.FAILED, failure_drivers=["se_ratio_above", "mean_shift"]
            ),
        },
        {},
        False,
        1,
        config,
    )
    assert verdict == DiagnosticVerdicts.INVALID


def test_mean_shift_warning_certifies_while_a_conservative_se_ratio_stays_conservative():
    config = d.DiagnosticConfig()
    passed_local = _cr("local_nonlinearity", CheckStatuses.PASSED)

    # Mean-shift-only WARNING: the variance was verified, so the verdict is CERTIFIED on the
    # bootstrap's own basis. The off-center finding reaches the reader through the check row
    # and the caveat line, not by borrowing a verdict that says "width likely inflated".
    verdict, basis = d._derive_verdict(
        {
            "local_nonlinearity": passed_local,
            "multiplier_bootstrap": _bootstrap_result(
                CheckStatuses.WARNING,
                failure_drivers=[],
                warning_drivers=["mean_shift"],
            ),
        },
        {},
        False,
        1,
        config,
    )
    assert verdict == DiagnosticVerdicts.CERTIFIED
    # basis is "bootstrap", not "screen": the bootstrap RAN and its SE comparison passed, which
    # is exactly what that basis asserts. "screen" would claim it was never needed.
    assert basis == VerdictBases.BOOTSTRAP

    # Low-side SE-ratio WARNING: unchanged, still the calibrated CONSERVATIVE signal.
    verdict, _ = d._derive_verdict(
        {
            "local_nonlinearity": passed_local,
            "multiplier_bootstrap": _bootstrap_result(
                CheckStatuses.WARNING,
                failure_drivers=[],
                warning_drivers=["se_ratio_below"],
            ),
        },
        {},
        False,
        1,
        config,
    )
    assert verdict == DiagnosticVerdicts.CONSERVATIVE

    # BOTH: the conservative signal is present, so it wins -- the mean-shift warning must not
    # mask a real statement about the variance's width.
    verdict, _ = d._derive_verdict(
        {
            "local_nonlinearity": passed_local,
            "multiplier_bootstrap": _bootstrap_result(
                CheckStatuses.WARNING,
                failure_drivers=[],
                warning_drivers=["se_ratio_below", "mean_shift"],
            ),
        },
        {},
        False,
        1,
        config,
    )
    assert verdict == DiagnosticVerdicts.CONSERVATIVE


def test_reports_without_drivers_keep_their_pre_split_verdicts():
    # Reports pickled before the two-tier gate carry no *_drivers keys. They must read exactly
    # as they did: every FAILED a variance failure (INVALID), every bootstrap WARNING the
    # conservative signal -- never silently downgraded by the new routing.
    config = d.DiagnosticConfig()
    passed_local = _cr("local_nonlinearity", CheckStatuses.PASSED)

    verdict, _ = d._derive_verdict(
        {
            "local_nonlinearity": passed_local,
            "multiplier_bootstrap": _bootstrap_result(CheckStatuses.FAILED),
        },
        {},
        False,
        1,
        config,
    )
    assert verdict == DiagnosticVerdicts.INVALID

    verdict, _ = d._derive_verdict(
        {
            "local_nonlinearity": passed_local,
            "multiplier_bootstrap": _bootstrap_result(CheckStatuses.WARNING),
        },
        {},
        False,
        1,
        config,
    )
    assert verdict == DiagnosticVerdicts.CONSERVATIVE


def test_wald_coverage_at_bias_matches_the_calibration_table():
    # The numbers the two floors are set from (DiagnosticConfig.mean_shift_tolerance_se).
    assert d.wald_coverage_at_bias(0.0) == pytest.approx(0.95, abs=5e-4)
    assert d.wald_coverage_at_bias(0.10) == pytest.approx(0.9489, abs=5e-4)
    assert d.wald_coverage_at_bias(0.30) == pytest.approx(0.9396, abs=5e-4)
    assert d.wald_coverage_at_bias(0.50) == pytest.approx(0.9209, abs=5e-4)
    # Symmetric in the sign of the displacement: b_L is a norm, but the helper is also used on
    # signed quantities in the summary text.
    assert d.wald_coverage_at_bias(-0.5) == pytest.approx(d.wald_coverage_at_bias(0.5))
    assert math.isnan(d.wald_coverage_at_bias(math.nan))


def test_mean_shift_caveat_is_suppressed_when_a_variance_gate_also_fired():
    # The caveat block asserts "the reported VARIANCE was confirmed ... but the center is off".
    # When a spread gate fired too that sentence is false and the verdict is already INVALID on
    # the variance, so the block must not appear at all.
    def _report(drivers):
        result = _cr(
            "multiplier_bootstrap",
            CheckStatuses.FAILED,
            {
                "mean_shift_se": 0.62,
                "mean_shift_threshold": 0.5,
                "mean_shift_warn_threshold": 0.3,
                "mean_shift_failed": True,
                "mean_shift_warned": True,
                "mean_shift_worst_contrast_wald_coverage": d.wald_coverage_at_bias(
                    0.62
                ),
                "failure_drivers": drivers,
                "warning_drivers": [],
                # What the check records alongside: its SE comparison concluded and passed
                # exactly when no spread gate fired (the solver is healthy here).
                "variance_confirmed": drivers == ["mean_shift"],
            },
        )
        return d.DiagnosticReport(
            classification="",
            check_results={
                "multiplier_bootstrap": result,
                "local_nonlinearity": _cr("local_nonlinearity", CheckStatuses.PASSED),
            },
            input_check_results={},
            metrics={},
            tolerances_used={},
            warnings=[],
            monte_carlo_counts={},
            target_labels=["theta_0"],
            rank_diagnostics={},
        )

    location_only = _report(["mean_shift"])
    location_only.verdict, _ = d._derive_verdict(
        location_only.check_results, {}, False, 1, d.DiagnosticConfig()
    )
    lines = d._verdict_next_step_lines(location_only)
    assert lines and "VARIANCE was confirmed" in " ".join(lines)
    assert location_only.verdict == DiagnosticVerdicts.NOT_CERTIFIED

    also_variance = _report(["se_ratio_above", "mean_shift"])
    also_variance.verdict, _ = d._derive_verdict(
        also_variance.check_results, {}, False, 1, d.DiagnosticConfig()
    )
    assert d._verdict_next_step_lines(also_variance) == []
    assert also_variance.verdict == DiagnosticVerdicts.INVALID


# ---------------------------------------------------------------------------
# 22. REGRESSION (PR #79 review): the driver lists must record EVERY gate that fired, not just
#     the one that set the status. Under-recording them silently re-routes verdicts, because
#     _is_location_only reads "no variance driver" as "the variance was never impeached".
# ---------------------------------------------------------------------------


def _resolve_check(
    name, status, drivers, warning_drivers=(), variance_confirmed=None, shift=0.62
):
    # variance_confirmed defaults to what a healthy-solver check records: True exactly when no
    # spread gate fired. Pass False to model an unhealthy solver or an unevaluable gate, which
    # record no driver at all.
    if variance_confirmed is None:
        variance_confirmed = (
            not (set(drivers) | set(warning_drivers)) - d._LOCATION_DRIVERS
        )
    return _cr(
        name,
        status,
        {
            "mean_shift_se": shift,
            "mean_shift_threshold": 0.5,
            "mean_shift_warn_threshold": 0.3,
            "mean_shift_failed": shift > 0.5,
            "mean_shift_warned": shift > 0.3,
            "mean_shift_worst_contrast_wald_coverage": d.wald_coverage_at_bias(shift),
            "failure_drivers": list(drivers),
            "warning_drivers": list(warning_drivers),
            "variance_confirmed": variance_confirmed,
        },
    )


def _verdict_for(check):
    results = {
        check.name: check,
        "local_nonlinearity": _cr("local_nonlinearity", CheckStatuses.PASSED),
    }
    verdict, _ = d._derive_verdict(results, {}, False, 1, d.DiagnosticConfig())
    return verdict, results


def test_confirmed_fragility_beside_a_mean_shift_failure_stays_invalid():
    # The exact check's driver list used to omit solver_confirmed_unhealthy, so a run that
    # BOTH confirmed re-solve fragility and failed its mean-shift gate recorded only
    # ["mean_shift"] -- downgrading a confirmed fragility from INVALID to NOT_CERTIFIED and
    # bypassing the rung the ADR says it must take.
    verdict, _ = _verdict_for(
        _resolve_check(
            "exact_nonlinear_perturbation",
            CheckStatuses.FAILED,
            ["solver_fragility", "mean_shift"],
        )
    )
    assert verdict == DiagnosticVerdicts.INVALID
    # ... while the genuinely location-only case still routes to NOT_CERTIFIED.
    verdict, _ = _verdict_for(
        _resolve_check(
            "exact_nonlinear_perturbation", CheckStatuses.FAILED, ["mean_shift"]
        )
    )
    assert verdict == DiagnosticVerdicts.NOT_CERTIFIED


def test_a_conservative_se_ratio_beside_a_mean_shift_failure_suppresses_the_caveat():
    # warning_drivers used to be gated on `status == WARNING`, so a low-side SE ratio went
    # unrecorded whenever the mean-shift gate FAILED on the same run. The caveat block then
    # announced that the variance had been confirmed -- on a run whose bootstrap SEs had just
    # come in under their own null band.
    check = _resolve_check(
        "multiplier_bootstrap",
        CheckStatuses.FAILED,
        ["mean_shift"],
        warning_drivers=["se_ratio_below"],
    )
    verdict, results = _verdict_for(check)
    report = d.DiagnosticReport(
        classification="",
        check_results=results,
        input_check_results={},
        metrics={},
        tolerances_used={},
        warnings=[],
        monte_carlo_counts={},
        target_labels=["theta_0"],
        rank_diagnostics={},
    )
    report.verdict = verdict
    assert d._verdict_next_step_lines(report) == []


def test_mean_shift_caveat_names_the_right_comparison_per_check():
    # The caveat called every source a "bootstrap-vs-sandwich" comparison, which is wrong
    # exactly when the exact continuation check is the one that measured the displacement.
    for name, expected, unexpected in (
        ("multiplier_bootstrap", "bootstrap-vs-sandwich", "nonlinear-vs-linear"),
        (
            "exact_nonlinear_perturbation",
            "nonlinear-vs-linear",
            "bootstrap-vs-sandwich",
        ),
    ):
        check = _resolve_check(name, CheckStatuses.FAILED, ["mean_shift"])
        verdict, results = _verdict_for(check)
        report = d.DiagnosticReport(
            classification="",
            check_results=results,
            input_check_results={},
            metrics={},
            tolerances_used={},
            warnings=[],
            monte_carlo_counts={},
            target_labels=["theta_0"],
            rank_diagnostics={},
        )
        report.verdict = verdict
        text = " ".join(d._verdict_next_step_lines(report))
        assert expected in text
        assert unexpected not in text


# ---------------------------------------------------------------------------
# 23. REGRESSION (PR #79, balanced review): four defects the first review round did not reach --
#     suppression scoped to one check when two can disagree, a Mahalanobis norm presented as a
#     scalar coverage, a mislabeled verdict basis, and an unreachable message branch.
# ---------------------------------------------------------------------------


def _report_with(check_results):
    return d.DiagnosticReport(
        classification="",
        check_results={
            **check_results,
            "local_nonlinearity": _cr("local_nonlinearity", CheckStatuses.PASSED),
        },
        input_check_results={},
        metrics={},
        tolerances_used={},
        warnings=[],
        monte_carlo_counts={},
        target_labels=["theta_0"],
        rank_diagnostics={},
    )


def test_caveat_suppressed_when_the_OTHER_resolve_check_found_a_spread_problem():
    # With both expensive checks enabled they can disagree. Scoping the suppression test to the
    # candidate alone let a mean-shift-only exact check be quoted as "the VARIANCE was
    # confirmed" while the bootstrap was simultaneously reporting an above-band
    # SE ratio -- i.e. under an INVALID verdict saying the opposite.
    report = _report_with(
        {
            "exact_nonlinear_perturbation": _resolve_check(
                "exact_nonlinear_perturbation", CheckStatuses.FAILED, ["mean_shift"]
            ),
            "multiplier_bootstrap": _resolve_check(
                "multiplier_bootstrap", CheckStatuses.FAILED, ["se_ratio_above"]
            ),
        }
    )
    report.verdict, _ = d._derive_verdict(
        report.check_results, {}, False, 1, d.DiagnosticConfig()
    )
    assert report.verdict == DiagnosticVerdicts.INVALID
    assert d._verdict_next_step_lines(report) == []

    # Both mean-shift-only: the block is still emitted, quoting the larger displacement.
    report = _report_with(
        {
            "exact_nonlinear_perturbation": _resolve_check(
                "exact_nonlinear_perturbation", CheckStatuses.FAILED, ["mean_shift"]
            ),
            "multiplier_bootstrap": _resolve_check(
                "multiplier_bootstrap", CheckStatuses.FAILED, ["mean_shift"]
            ),
        }
    )
    report.verdict, _ = d._derive_verdict(
        report.check_results, {}, False, 1, d.DiagnosticConfig()
    )
    assert d._verdict_next_step_lines(report)


def test_mean_shift_coverage_is_presented_as_a_worst_contrast_bound():
    # b_L is ||V_L^{-1/2} mean||, a Mahalanobis norm over the reported targets, so the coverage
    # it implies belongs to the worst linear contrast -- each coordinate's own interval covers
    # at least as well. Presenting it as "expected Wald coverage" overstated coordinate-wise
    # undercoverage whenever more than one target is reported.
    report = _report_with(
        {
            "multiplier_bootstrap": _resolve_check(
                "multiplier_bootstrap", CheckStatuses.FAILED, ["mean_shift"]
            )
        }
    )
    report.verdict, _ = d._derive_verdict(
        report.check_results, {}, False, 1, d.DiagnosticConfig()
    )
    text = _next_step_text(report)
    assert "worst-affected linear contrast" in text
    assert "at least that" in text
    # ... and only for a rigid shift of a normal distribution, which no gate measured: a quiet
    # tail gate (judged at its upper confidence bound) does not establish it.
    assert "if they moved as a whole -- a rigid shift of a normal distribution" in text

    stacks, B, V_hat = _scalar_bootstrap_inputs()
    w = math.sqrt(float(V_hat[0, 0]))
    result = _run_scalar_bootstrap(
        _narrow_bump_map(w, 0.55, 0.5),
        stacks,
        B,
        V_hat,
        d.DiagnosticConfig(
            num_bootstrap_draws=100, nonlinear_solver_max_iterations=200
        ),
    )
    # The metric name itself has to carry the caveat: a downstream consumer reading
    # "wald_coverage" off a report would otherwise take it for a per-coordinate number.
    assert "mean_shift_worst_contrast_wald_coverage" in result.metrics
    assert "mean_shift_wald_coverage" not in result.metrics
    (row,) = [
        c for c in result.criteria if "average shift" in c.description and c.ok is False
    ]
    assert "worst-contrast Wald coverage >=" in row.value


def test_a_bootstrap_that_ran_and_passed_its_se_comparison_certifies_on_bootstrap_basis():
    # The basis was keyed on `status == PASSED`, so the one case the two-tier gate newly allows
    # through -- a mean-shift-only WARNING -- was labeled certified by "screen", claiming the
    # bootstrap was never needed about a run where it ran and settled the variance.
    verdict, results = _verdict_for(
        _cr(
            "multiplier_bootstrap",
            CheckStatuses.WARNING,
            {
                "mean_shift_se": 0.4,
                "mean_shift_warn_threshold": 0.3,
                "mean_shift_threshold": 0.5,
                "mean_shift_warned": True,
                "mean_shift_failed": False,
                "failure_drivers": [],
                "warning_drivers": ["mean_shift"],
            },
        )
    )
    assert verdict == DiagnosticVerdicts.CERTIFIED
    _, basis = d._derive_verdict(results, {}, False, 1, d.DiagnosticConfig())
    assert basis == VerdictBases.BOOTSTRAP

    # A quiet run that never called for the bootstrap still certifies on "screen".
    _, basis = d._derive_verdict(
        {"local_nonlinearity": _cr("local_nonlinearity", CheckStatuses.PASSED)},
        {},
        False,
        1,
        d.DiagnosticConfig(),
    )
    assert basis == VerdictBases.SCREEN


def test_failure_tier_message_uses_the_failure_wording():
    # The tier branch compared against "fail" while both callers pass "failure", so every
    # failure message silently used the warning's weaker "displaced" phrasing.
    failure = d._mean_shift_message(0.62, 0.5, "failure", 0.5)
    warning = d._mean_shift_message(0.40, 0.3, "warning", 0.3)
    assert "systematically displaced" in failure
    assert "systematically displaced" not in warning
    assert "displaced (curvature-induced bias)" in warning


# ---------------------------------------------------------------------------
# 24. REGRESSION (PR #79, closer-look review): the mean-shift block must agree with the verdict
#     printed above it. It was emitted from the re-solve checks' metrics alone, so a run whose
#     verdict said DO NOT REPORT could still be told that its variance "was confirmed" and its
#     interval "is usable" -- most directly when the quoted check's own solver was unhealthy.
# ---------------------------------------------------------------------------


def _report_with_verdict(check_results, input_check_results=None, tolerances_used=None):
    report = d.DiagnosticReport(
        classification="",
        check_results={
            "local_nonlinearity": _cr("local_nonlinearity", CheckStatuses.PASSED),
            **check_results,
        },
        input_check_results=input_check_results or {},
        metrics={},
        tolerances_used=tolerances_used or {},
        warnings=[],
        monte_carlo_counts={},
        target_labels=["theta_0"],
        rank_diagnostics={},
    )
    config = d.DiagnosticConfig(**tolerances_used) if tolerances_used else None
    report.verdict, report.verdict_basis = d._derive_verdict(
        report.check_results,
        report.input_check_results,
        False,
        1,
        config or d.DiagnosticConfig(),
    )
    return report


def _next_step_text(report):
    # The block is wrapped with a hanging indent; read it back as single-spaced prose so a
    # phrase is found wherever the wrap fell.
    return " ".join(" ".join(d._verdict_next_step_lines(report)).split())


def _warn_tier(
    name="multiplier_bootstrap", status=CheckStatuses.WARNING, shift=0.4, **kwargs
):
    # A warn-tier shift reads WARNING only on a check that confirmed the variance; one whose
    # solver was unhealthy or SE-ratio gate unevaluable reads INDETERMINATE with the same drivers.
    return _resolve_check(name, status, [], ["mean_shift"], shift=shift, **kwargs)


def _fail_tier(name="multiplier_bootstrap", **kwargs):
    return _resolve_check(name, CheckStatuses.FAILED, ["mean_shift"], **kwargs)


def _fail_the_first_resolves(monkeypatch, count):
    """Report the first `count` re-solves (batched or serial) as non-converged, leaving their
    values and every later re-solve untouched."""
    real_batched = d.solve_exact_perturbations_batched
    real_serial = d.solve_exact_perturbation
    still_to_fail = [count]

    def _fail_the_first_few(row):
        if still_to_fail[0] > 0:
            still_to_fail[0] -= 1
            return dict(row, converged=False)
        return row

    monkeypatch.setattr(
        d,
        "solve_exact_perturbations_batched",
        lambda *args, **kwargs: [
            _fail_the_first_few(row) for row in real_batched(*args, **kwargs)
        ],
    )
    monkeypatch.setattr(
        d,
        "solve_exact_perturbation",
        lambda *args, **kwargs: _fail_the_first_few(real_serial(*args, **kwargs)),
    )


def test_an_unhealthy_bootstrap_is_not_quoted_as_having_confirmed_the_variance(
    monkeypatch,
):
    # The warn-tier fixture of test_multiplier_bootstrap_warns_on_a_location_only_mean_shift,
    # with 3 of its 200 re-solves reported non-converged -- the float32 failure rate behind the
    # two-cohort walkthrough's NOT CERTIFIED. 1.5% against the 1% target makes the bootstrap
    # INDETERMINATE, and the summary used to print "the reported VARIANCE was confirmed ... a
    # 95% Wald interval centered on this estimate is usable" directly under "NOT CERTIFIED --
    # DO NOT REPORT the adjusted sandwich variance as validated". (The tail-coverage gate is off
    # because it fails this fixture outright; that case is
    # test_a_location_failure_on_an_unhealthy_bootstrap_gets_no_next_step. The SE-ratio gate is
    # off so that the drivers are the mean shift's alone.)
    _without_the_tail_coverage_gate(monkeypatch)
    _without_the_se_ratio_gate(monkeypatch)
    _fail_the_first_resolves(monkeypatch, 3)
    stacks, B, V_hat = _scalar_bootstrap_inputs()
    w = math.sqrt(float(V_hat[0, 0]))
    result = _run_scalar_bootstrap(
        _narrow_bump_map(w, 0.55, 0.5),
        stacks,
        B,
        V_hat,
        d.DiagnosticConfig(
            num_bootstrap_draws=100, nonlinear_solver_max_iterations=200
        ),
    )
    assert result.status == CheckStatuses.INDETERMINATE
    assert result.metrics["num_converged_trials"] == result.metrics["num_trials"] - 3
    # The drivers alone cannot tell this run from a healthy warn-tier one ...
    assert result.metrics["warning_drivers"] == ["mean_shift"]
    assert result.metrics["failure_drivers"] == []
    # ... which is why the check now records whether its SE comparison concluded.
    assert result.metrics["variance_confirmed"] is False

    report = _report_with_verdict({"multiplier_bootstrap": result})
    assert report.verdict == DiagnosticVerdicts.NOT_CERTIFIED
    assert d._verdict_next_step_lines(report) == []
    summary = d.format_diagnostic_summary(report, color=False)
    assert "VARIANCE was confirmed" not in summary
    assert "is usable" not in summary


def test_both_resolve_checks_record_whether_they_confirmed_the_variance(monkeypatch):
    # The warn-tier mean shift with the tail-coverage and SE-ratio gates off, as in
    # test_multiplier_bootstrap_warns_on_a_location_only_mean_shift.
    stacks, B, V_hat = _scalar_bootstrap_inputs()
    w = math.sqrt(float(V_hat[0, 0]))
    with monkeypatch.context() as location_gates_only:
        _without_the_tail_coverage_gate(location_gates_only)
        _without_the_se_ratio_gate(location_gates_only)
        bootstrap = _run_scalar_bootstrap(
            _narrow_bump_map(w, 0.55, 0.5),
            stacks,
            B,
            V_hat,
            d.DiagnosticConfig(
                num_bootstrap_draws=100, nonlinear_solver_max_iterations=200
            ),
        )
        # The same estimating function for both checks, at the default quantile tolerance.
        exact = _run_scalar_exact_check(
            _narrow_bump_map(w, 0.55, 0.5),
            stacks,
            B,
            V_hat,
            d.DiagnosticConfig(
                num_exact_directions=15,
                nonlinear_solver_max_iterations=200,
            ),
        )
    for result in (bootstrap, exact):
        assert result.status == CheckStatuses.WARNING
        assert result.metrics["variance_confirmed"] is True

    # A check whose spread gate fired confirmed nothing, whatever else it found.
    inflated = _run_scalar_bootstrap(
        _bounded_even_bump_map(w, 1.10),
        stacks,
        B,
        V_hat,
        d.DiagnosticConfig(
            num_bootstrap_draws=100, nonlinear_solver_max_iterations=200
        ),
    )
    assert "se_ratio_above" in inflated.metrics["failure_drivers"]
    assert inflated.metrics["variance_confirmed"] is False

    # And the healthy warn-tier run still gets its caveat, under the CERTIFIED it earned.
    report = _report_with_verdict({"multiplier_bootstrap": bootstrap})
    assert report.verdict == DiagnosticVerdicts.CERTIFIED
    text = " ".join(d._verdict_next_step_lines(report))
    assert text.startswith("CAVEAT") and "is usable" in text


_INDETERMINATE_EXACT = _cr("exact_nonlinear_perturbation", CheckStatuses.INDETERMINATE)
_FAILED_ELSEWHERE = _cr("exploration_and_weights", CheckStatuses.FAILED)
_SKIPPED_INPUT = {"input_check": _cr("input_check", CheckStatuses.INDETERMINATE)}


@pytest.mark.parametrize(
    ("check_results", "input_check_results", "expected_verdict"),
    [
        pytest.param(
            {
                "multiplier_bootstrap": _warn_tier(
                    status=CheckStatuses.INDETERMINATE, variance_confirmed=False
                )
            },
            {},
            DiagnosticVerdicts.NOT_CERTIFIED,
            id="warn tier on a check that confirmed nothing",
        ),
        pytest.param(
            {
                "multiplier_bootstrap": _warn_tier(),
                "exact_nonlinear_perturbation": _INDETERMINATE_EXACT,
            },
            {},
            DiagnosticVerdicts.NOT_CERTIFIED,
            id="warn tier, other re-solve check indeterminate",
        ),
        pytest.param(
            {"multiplier_bootstrap": _warn_tier()},
            _SKIPPED_INPUT,
            DiagnosticVerdicts.NOT_CERTIFIED,
            id="warn tier, input check skipped",
        ),
        pytest.param(
            {"multiplier_bootstrap": _warn_tier(), "exploration": _FAILED_ELSEWHERE},
            {},
            DiagnosticVerdicts.INVALID,
            id="warn tier, another check failed",
        ),
        pytest.param(
            {"multiplier_bootstrap": _fail_tier(variance_confirmed=False)},
            {},
            DiagnosticVerdicts.NOT_CERTIFIED,
            id="fail tier on a check that confirmed nothing",
        ),
        pytest.param(
            {
                "multiplier_bootstrap": _fail_tier(),
                "exact_nonlinear_perturbation": _INDETERMINATE_EXACT,
            },
            {},
            DiagnosticVerdicts.NOT_CERTIFIED,
            id="fail tier, other re-solve check indeterminate",
        ),
        pytest.param(
            {"multiplier_bootstrap": _fail_tier()},
            _SKIPPED_INPUT,
            DiagnosticVerdicts.NOT_CERTIFIED,
            id="fail tier, input check skipped",
        ),
        pytest.param(
            {"multiplier_bootstrap": _fail_tier(), "exploration": _FAILED_ELSEWHERE},
            {},
            DiagnosticVerdicts.INVALID,
            id="fail tier, another check failed",
        ),
    ],
)
def test_mean_shift_block_is_withheld_when_it_would_contradict_the_verdict(
    check_results, input_check_results, expected_verdict
):
    report = _report_with_verdict(check_results, input_check_results)
    assert report.verdict == expected_verdict
    assert d._verdict_next_step_lines(report) == []


@pytest.mark.parametrize(
    ("check_results", "expected_verdict", "lead", "phrase"),
    [
        pytest.param(
            {"multiplier_bootstrap": _warn_tier()},
            DiagnosticVerdicts.CERTIFIED,
            "CAVEAT",
            "is usable",
            id="warn tier alone",
        ),
        pytest.param(
            {
                "multiplier_bootstrap": _warn_tier(),
                "influence_concentration": _cr(
                    "influence_concentration", CheckStatuses.WARNING
                ),
            },
            DiagnosticVerdicts.CONSERVATIVE,
            "CAVEAT",
            "is usable",
            id="warn tier under a conservative verdict",
        ),
        pytest.param(
            {"multiplier_bootstrap": _fail_tier()},
            DiagnosticVerdicts.NOT_CERTIFIED,
            "NEXT STEP",
            "is not supported as-is",
            id="fail tier alone",
        ),
        pytest.param(
            {
                "multiplier_bootstrap": _fail_tier(),
                "influence_concentration": _cr(
                    "influence_concentration", CheckStatuses.WARNING
                ),
            },
            DiagnosticVerdicts.NOT_CERTIFIED,
            "NEXT STEP",
            "is not supported as-is",
            id="fail tier, conservative once the shift is set aside",
        ),
    ],
)
def test_mean_shift_block_is_kept_where_it_agrees_with_the_verdict(
    check_results, expected_verdict, lead, phrase
):
    report = _report_with_verdict(check_results)
    assert report.verdict == expected_verdict
    text = " ".join(d._verdict_next_step_lines(report))
    assert text.startswith(lead)
    assert phrase in text


def test_a_location_only_exact_check_leaves_the_missing_bootstrap_next_step_in_place():
    # The exact check failed only its mean shift, but the a_{j,l} screen also called for the
    # bootstrap and it never ran. The shift is not this run's only obstacle, so the location
    # block stands aside for the NEXT STEP that names the real one: turning the bootstrap on.
    local = _cr(
        "local_nonlinearity",
        CheckStatuses.PASSED,
        {
            "headline_radius": 1.0,
            "per_radius": {1.0: {"a_by_target": {"theta_0": {"max": 0.2}}}},
        },
    )
    report = _report_with_verdict(
        {
            "local_nonlinearity": local,
            "exact_nonlinear_perturbation": _fail_tier("exact_nonlinear_perturbation"),
        },
        tolerances_used=dataclasses.asdict(
            d.DiagnosticConfig(multiplier_bootstrap="off")
        ),
    )
    assert report.verdict == DiagnosticVerdicts.NOT_CERTIFIED
    text = " ".join(d._verdict_next_step_lines(report))
    assert 'multiplier_bootstrap="auto"' in text
    assert "the reported VARIANCE was confirmed" not in text


def test_a_failing_tier_finding_is_quoted_ahead_of_a_larger_warn_tier_one():
    # The checks' thresholds differ with their null bands, so a larger shift can sit in one
    # check's warn tier while a smaller one fails the other. The failure set the verdict, so it
    # is the one to quote; ranking on size alone picked the warn-tier shift, whose "usable" the
    # verdict check would then withhold, leaving the run with no block at all.
    exact = _warn_tier("exact_nonlinear_perturbation", shift=0.7)
    exact.metrics.update(mean_shift_failed=False, mean_shift_threshold=0.8)
    report = _report_with_verdict(
        {
            "exact_nonlinear_perturbation": exact,
            "multiplier_bootstrap": _fail_tier(shift=0.55),
        }
    )
    assert report.verdict == DiagnosticVerdicts.NOT_CERTIFIED
    text = " ".join(d._verdict_next_step_lines(report))
    assert text.startswith("NEXT STEP")
    assert "by multiplier_bootstrap" in text and "0.55 SE" in text


def test_reports_without_the_variance_confirmed_flag_fall_back_to_the_status():
    # Reports written by earlier revisions of this PR carry the drivers but not the flag. A
    # mean-shift-only WARNING still vouches for the variance -- both checks reach it only with a
    # healthy solver and every gate evaluable -- so its caveat survives. A FAILED status vouches
    # for nothing, so the failing-tier NEXT STEP is withheld rather than claim a confirmation
    # that was never recorded.
    warn = _warn_tier()
    del warn.metrics["variance_confirmed"]
    report = _report_with_verdict({"multiplier_bootstrap": warn})
    assert report.verdict == DiagnosticVerdicts.CERTIFIED
    assert d._verdict_next_step_lines(report)

    fail = _fail_tier()
    del fail.metrics["variance_confirmed"]
    report = _report_with_verdict({"multiplier_bootstrap": fail})
    assert report.verdict == DiagnosticVerdicts.NOT_CERTIFIED
    assert d._verdict_next_step_lines(report) == []


def test_the_verdict_key_places_a_location_only_failure_under_not_certified():
    # A location-only failure shows a [fail] mean-shift or tail-coverage row under a NOT
    # CERTIFIED verdict. The key said NOT CERTIFIED meant "nothing measured a problem" and
    # INVALID meant "one of the [fail] criteria above", so it contradicted the rows it was
    # explaining.
    not_certified = d._VERDICT_KEY_CAUSES[DiagnosticVerdicts.NOT_CERTIFIED]
    invalid = d._VERDICT_KEY_CAUSES[DiagnosticVerdicts.INVALID]
    assert "nothing measured a problem," not in not_certified
    assert (
        "only failures were location findings -- its mean shift, its tail-location reading, or "
        "its tail-total reading where the tail shape does not account for it"
        in " ".join(not_certified.split())
    )
    assert "location findings on their own" in invalid


# ---------------------------------------------------------------------------
# 25. REGRESSION (PR #79, Copilot re-review of cfbddd3): the exact check's quantile gate judged
#     the raw 2.5%/97.5% endpoint shifts, which a plain displacement moves by the same amount, so
#     it failed a location-only run as a VARIANCE finding (INVALID) at the uncalibrated 0.10 SE
#     the mean-shift floors replaced. Only the tails' WIDTH change now feeds it.
# ---------------------------------------------------------------------------


def test_tail_quantile_shifts_split_a_displacement_from_a_width_change():
    rng = np.random.default_rng(0)
    half = rng.standard_normal(500)
    linear = np.concatenate(
        [half, -half]
    )  # symmetric, like the paired +/- linear ensemble
    se = 2.0

    displaced = d._tail_quantile_shifts(linear, linear + 0.8, se)
    assert displaced["lower_shift_se"] == pytest.approx(0.4)
    assert displaced["upper_shift_se"] == pytest.approx(0.4)
    assert displaced["location_shift_se"] == pytest.approx(0.4)
    assert displaced["width_shift_se"] == pytest.approx(0.0, abs=1e-12)

    widened = d._tail_quantile_shifts(linear, 1.1 * linear, se)
    q_hi = float(np.quantile(linear, 0.975))
    assert widened["location_shift_se"] == pytest.approx(0.0, abs=1e-12)
    assert widened["width_shift_se"] == pytest.approx(0.1 * q_hi / se)
    # For a symmetric spread change the width part IS each endpoint's shift, so the gate's
    # threshold is unchanged for the case it exists to catch.
    assert widened["width_shift_se"] == pytest.approx(widened["upper_shift_se"])
    assert widened["width_shift_se"] == pytest.approx(-widened["lower_shift_se"])


def test_a_tail_displacement_is_a_location_finding_in_both_resolve_checks(monkeypatch):
    # The narrow bump moves the tails ~0.55 SE together. The exact check, at its default
    # quantile tolerance, used to fail that as a VARIANCE finding -- so turning on
    # compute_exact_nonlinear_roots turned the bootstrap's CERTIFIED into INVALID. Both checks
    # must read it as a LOCATION finding, and with the tail-coverage gate they now agree on its
    # size: a 95% Wald interval covers ~91.5% here, under the 92.1% failing level, although the
    # average re-solve moved only ~0.38 SE (warn tier). Before that gate, both certified it with
    # a caveat promising ~93%.
    #
    # The SE-ratio gate is off so that the displacement is all there is to read; with it on,
    # the bump's 7% of extra spread is a width warning beside the location failure
    # (test_the_se_ratio_gate_reads_the_spread_of_a_displacing_map).
    _without_the_se_ratio_gate(monkeypatch)
    stacks, B, V_hat = _scalar_bootstrap_inputs()
    w = math.sqrt(float(V_hat[0, 0]))
    gmap = _narrow_bump_map(w, 0.55, 0.5)
    bootstrap = _run_scalar_bootstrap(
        gmap,
        stacks,
        B,
        V_hat,
        d.DiagnosticConfig(
            num_bootstrap_draws=100, nonlinear_solver_max_iterations=200
        ),
    )
    exact = _run_scalar_exact_check(
        gmap,
        stacks,
        B,
        V_hat,
        d.DiagnosticConfig(
            num_exact_directions=15, nonlinear_solver_max_iterations=200
        ),
    )
    for result in (bootstrap, exact):
        assert result.status == CheckStatuses.FAILED
        assert result.metrics["failure_drivers"] == ["wald_coverage"]
        assert result.metrics["warning_drivers"] == ["mean_shift"]
        assert d._is_location_only(result)
        assert result.metrics["variance_confirmed"] is True
        assert result.metrics["wald_coverage_worst"] == pytest.approx(0.915, abs=0.005)

    report = _report_with_verdict(
        {"multiplier_bootstrap": bootstrap, "exact_nonlinear_perturbation": exact}
    )
    assert report.verdict == DiagnosticVerdicts.NOT_CERTIFIED
    text = _next_step_text(report)
    assert text.startswith("NEXT STEP")
    assert "is not supported as-is" in text and "tails sitting off center" in text
    # Both checks failed at the same tier, so the one leaving the interval less coverage is
    # quoted.
    worst = min(r.metrics["wald_coverage_worst"] for r in (bootstrap, exact))
    assert f"cover about {worst:.1%}" in text
    # The mean shift's "an individual target's interval at least that" is the promise a
    # tail-coverage finding contradicts, so it is not made here.
    assert "at least that" not in text

    # The summary row says where the displacement went instead of silently dropping it.
    (row,) = [
        c for c in exact.criteria if "quantile_shift_tolerance_se" in c.description
    ]
    assert row.ok is True
    assert "judged by the mean-shift and tail-coverage rows" in row.value


def test_the_quantile_gate_still_fails_a_tail_width_change():
    # The bounded even bump at this curvature widens the tails as well as displacing them (the
    # bootstrap on it fails se_ratio_above). The width part alone is past the tolerance, so the
    # gate still reports a variance finding and the run is INVALID, as before.
    stacks, B, V_hat = _scalar_bootstrap_inputs()
    w = math.sqrt(float(V_hat[0, 0]))
    exact = _run_scalar_exact_check(
        _bounded_even_bump_map(w, 0.80),
        stacks,
        B,
        V_hat,
        d.DiagnosticConfig(
            num_exact_directions=15, nonlinear_solver_max_iterations=200
        ),
    )
    (shifts,) = exact.metrics["quantile_shifts_se"].values()
    assert (
        abs(shifts["width_shift_se"]) > d.DiagnosticConfig().quantile_shift_tolerance_se
    )
    assert exact.status == CheckStatuses.FAILED
    assert "quantile_shift" in exact.metrics["failure_drivers"]
    assert exact.metrics["variance_confirmed"] is False
    assert not d._is_location_only(exact)
    report = _report_with_verdict({"exact_nonlinear_perturbation": exact})
    assert report.verdict == DiagnosticVerdicts.INVALID


# ---------------------------------------------------------------------------
# 26. REGRESSION (PR #79, Copilot re-review of 992e9ad): both location gates missed a
#     displacement confined to the TAILS. The mean-shift gate converts the AVERAGE re-solve into
#     coverage as if the whole distribution had moved rigidly, and the quantile gate now judges
#     only the tails' width, so two bends near +/-2 SE that cost a 95% Wald interval ~2.7 points
#     of coverage moved the average 0.12 SE, left the width alone, and passed every gate. The
#     tail-coverage gate reads the coverage itself, matching the re-solved draws to the
#     linearized ones quantile by quantile.
# ---------------------------------------------------------------------------


def _paired_normal_quantiles(num_pairs):
    # A deterministic stand-in for a large paired +/- linear ensemble: the standard normal
    # quantiles at the midpoints of num_pairs equal-probability bins on each side. Readings on
    # it can be compared with closed-form coverages without Monte Carlo noise.
    normal = statistics.NormalDist()
    half = np.array(
        [normal.inv_cdf(0.5 + (i + 0.5) / (2 * num_pairs)) for i in range(num_pairs)]
    )
    return np.concatenate([half, -half])


def _reviewers_tail_bends(x):
    # The re-review's example, as a map from linearized to re-solved draws in SE units: both
    # 2.5%/97.5% points move ~0.59 SE the same way, the average moves 0.14 SE, the spread ~2%.
    return x + 0.6 * (
        np.exp(-((x - 2.0) ** 2) / 0.72)
        + np.exp(-((x + 2.0) ** 2) / 0.72)
        - 2.0 * np.exp(-4.0 / 0.72)
    )


@pytest.mark.parametrize("num_pairs", [15, 100])
@pytest.mark.parametrize(
    "distortion",
    [
        pytest.param(lambda x: x, id="undistorted"),
        pytest.param(lambda x: 1.3 * x, id="wider"),
        pytest.param(lambda x: 0.8 * x, id="narrower"),
        pytest.param(lambda x: x + 0.05 * x**3, id="odd cubic"),
        pytest.param(np.arcsinh, id="asinh"),
    ],
)
def test_implied_wald_coverage_is_exactly_nominal_under_a_symmetric_distortion(
    distortion, num_pairs
):
    # A change of spread is the SE-ratio band's business and a symmetric bend the quantile
    # gate's, so neither may move this reading -- at any ensemble size, which is why the gate
    # needs no null band: its Monte Carlo noise scales with the distortion it measures.
    rng = np.random.default_rng(num_pairs)
    half = rng.standard_normal(num_pairs)
    linear = 2.0 * np.concatenate([half, -half])
    resolved = 2.0 * distortion(linear / 2.0)
    assert d._implied_wald_coverage(linear, resolved, 2.0) == pytest.approx(
        0.95, abs=1e-12
    )


@pytest.mark.parametrize("num_pairs", [15, 100])
@pytest.mark.parametrize(
    "distortion",
    [
        pytest.param(lambda x: x, id="undistorted"),
        pytest.param(lambda x: x + 0.4, id="rigid shift"),
        pytest.param(lambda x: 1.3 * x, id="wider"),
        pytest.param(lambda x: 0.8 * x, id="narrower"),
        pytest.param(lambda x: 1.2 * x - 0.3, id="shifted and wider"),
    ],
)
def test_the_tail_shape_reading_is_exactly_nominal_under_any_affine_map(
    distortion, num_pairs
):
    # A shift is the location readings' business and a change of spread the SE-ratio band's,
    # so neither may move the shape reading -- at any ensemble size, and on any sample.
    rng = np.random.default_rng(num_pairs)
    half = rng.standard_normal(num_pairs)
    linear = 2.0 * np.concatenate([half, -half])
    resolved = 2.0 * distortion(linear / 2.0)
    assert d._implied_wald_shape_coverage(linear, resolved, 2.0) == pytest.approx(
        0.95, abs=1e-12
    )


def test_the_re_reviews_symmetric_step_reads_its_true_coverage():
    # The re-review of 5e9f6dc's example, on paired normal quantiles: rescaled to a standard
    # deviation of 1, so the SE ratio sees nothing, and odd, so neither the mean shift nor the
    # tail-location reading sees anything either. The reported interval covers P(|Z| < 1.62),
    # and the shape reading says so.
    linear = _paired_normal_quantiles(2000)
    resolved = np.where(
        np.abs(linear) < 1.62, linear / 3, linear / 3 + 2.6 * np.sign(linear)
    )
    resolved = resolved / np.std(resolved)
    assert d._implied_wald_coverage(linear, resolved, 1.0) == pytest.approx(
        0.95, abs=1e-12
    )
    coverage = d._implied_wald_shape_coverage(linear, resolved, 1.0)
    assert coverage == pytest.approx(
        2.0 * statistics.NormalDist().cdf(1.62) - 1.0, abs=0.002
    )
    _, fail_level = d._wald_coverage_levels(d.DiagnosticConfig())
    assert coverage < fail_level


def test_the_tail_shape_reading_sees_heavy_tails_and_not_curvature():
    linear = _paired_normal_quantiles(2000)
    normal = statistics.NormalDist()
    # A Laplace distribution at the same standard deviation: P(|X| <= 1.96) = 1 - exp(-1.96
    # sqrt(2)), about 93.7%.
    laplace = np.array(
        [
            math.copysign(
                -math.log(2.0 * (1.0 - normal.cdf(abs(x)))) / math.sqrt(2.0), x
            )
            for x in linear
        ]
    )
    assert d._implied_wald_shape_coverage(linear, laplace, 1.0) == pytest.approx(
        1.0 - math.exp(-d._WALD_Z * math.sqrt(2.0)), abs=0.002
    )
    # Plain quadratic curvature is a location matter: its 2.5%-97.5% range fits the interval
    # while its standard deviation grows, so the shape reading has nothing to say.
    assert d._implied_wald_shape_coverage(linear, linear + 0.3 * linear**2, 1.0) > 0.95


def test_the_tail_shape_reading_is_nan_when_there_is_nothing_to_match():
    linear = np.array([-1.0, 1.0, -0.5, 0.5])
    assert math.isnan(d._implied_wald_shape_coverage(linear, linear, 0.0))
    assert math.isnan(d._implied_wald_shape_coverage(linear[:2], linear[:2], 1.0))
    assert math.isnan(
        d._implied_wald_shape_coverage(linear, np.array([np.nan, 1.0, -0.5, 0.5]), 1.0)
    )
    assert math.isnan(d._implied_wald_shape_coverage(linear, np.zeros(4), 1.0))


@pytest.mark.parametrize("shift", [0.1, 0.3, 0.5, -0.4])
def test_implied_wald_coverage_of_a_rigid_shift_is_the_mean_shift_formula(shift):
    # On the one shape the mean-shift formula assumes, the two gates agree exactly -- which is
    # what lets this gate's levels be read off the mean-shift floors. Any sample will do: no
    # symmetry is needed for a rigid shift.
    rng = np.random.default_rng(1)
    linear = 2.0 * rng.standard_normal(30)
    coverage = d._implied_wald_coverage(linear, linear + 2.0 * shift, 2.0)
    assert coverage == pytest.approx(d.wald_coverage_at_bias(shift), abs=1e-12)


@pytest.mark.parametrize(
    ("distortion", "true_coverage", "tier"),
    [
        # True coverages by numerical integration (P(|f(Z)| <= h), h the re-solves' own
        # 95% half-width).
        pytest.param(
            _reviewers_tail_bends, 0.9288, "warn", id="re-review's tail bends"
        ),
        pytest.param(lambda x: x + 0.137 * x**2, 0.9459, None, id="mild quadratic"),
        pytest.param(
            lambda x: x + 0.20 * x**2, 0.9338, "warn", id="moderate quadratic"
        ),
        pytest.param(lambda x: x + 0.30 * x**2, 0.9178, "fail", id="strong quadratic"),
    ],
)
def test_implied_wald_coverage_reads_what_the_rigid_shift_formula_misreads(
    distortion, true_coverage, tier
):
    linear = _paired_normal_quantiles(2000)
    resolved = distortion(linear)
    coverage = d._implied_wald_coverage(linear, resolved, 1.0)
    assert coverage == pytest.approx(true_coverage, abs=0.002)

    warn_level, fail_level = d._wald_coverage_levels(d.DiagnosticConfig())
    reading_tier = (
        "fail" if coverage < fail_level else "warn" if coverage < warn_level else None
    )
    assert reading_tier == tier
    # The mean-shift gate, reading the same draws, sees at most a warning -- and on the
    # re-review's example and the moderate quadratic, nothing at all.
    mean_shift = abs(float(np.mean(resolved - linear)))
    assert d.wald_coverage_at_bias(mean_shift) > fail_level
    assert d.wald_coverage_at_bias(mean_shift) > coverage


def test_implied_wald_coverage_is_nan_when_there_is_nothing_to_match():
    linear = np.array([-1.0, 1.0, -0.5, 0.5])
    assert math.isnan(d._implied_wald_coverage(linear, linear, 0.0))
    assert math.isnan(d._implied_wald_coverage(linear[:2], linear[:2], 1.0))
    assert math.isnan(
        d._implied_wald_coverage(linear, np.array([np.nan, 1.0, -0.5, 0.5]), 1.0)
    )
    assert math.isnan(d._implied_wald_coverage(np.zeros(4), np.zeros(4), 1.0))


def test_the_tail_coverage_levels_move_with_the_mean_shift_floors():
    warn_level, fail_level = d._wald_coverage_levels(d.DiagnosticConfig())
    assert warn_level == pytest.approx(0.9396, abs=1e-4)
    assert fail_level == pytest.approx(0.9209, abs=1e-4)
    config = d.DiagnosticConfig(
        mean_shift_warn_tolerance_se=0.2, mean_shift_tolerance_se=0.4
    )
    assert d._wald_coverage_levels(config) == (
        d.wald_coverage_at_bias(0.2),
        d.wald_coverage_at_bias(0.4),
    )


def test_an_affine_map_reads_exactly_nominal_tail_coverage_in_the_real_bootstrap():
    stacks, B, V_hat = _scalar_bootstrap_inputs()
    result = _run_scalar_bootstrap(
        _affine_map(B), stacks, B, V_hat, d.DiagnosticConfig(num_bootstrap_draws=100)
    )
    assert result.status == CheckStatuses.PASSED
    # Float32 re-solves reproduce the linear ones to rounding, and the reading inherits
    # nothing more than that rounding.
    assert result.metrics["wald_coverage_by_target"]["theta_0"] == pytest.approx(
        0.95, abs=1e-5
    )
    assert result.metrics["wald_coverage_warned"] is False


def test_the_bootstrap_flags_a_tail_displacement_its_other_gates_cannot_see():
    stacks, B, V_hat = _scalar_bootstrap_inputs()
    w = math.sqrt(float(V_hat[0, 0]))
    result = _run_scalar_bootstrap(
        _tail_bends_map(w, 0.5),
        stacks,
        B,
        V_hat,
        d.DiagnosticConfig(
            num_bootstrap_draws=100, nonlinear_solver_max_iterations=200
        ),
    )
    # Every gate the bootstrap had before is quiet ...
    assert result.metrics["mean_shift_se"] < result.metrics["mean_shift_warn_threshold"]
    assert result.metrics["se_ratio_warned"] is False
    assert result.metrics["se_ratio_conservative"] is False
    assert result.metrics["num_converged_trials"] == result.metrics["num_trials"]
    # ... and the tail reading is not.
    assert result.status == CheckStatuses.WARNING
    assert result.metrics["warning_drivers"] == ["wald_coverage"]
    assert result.metrics["failure_drivers"] == []
    assert result.metrics["variance_confirmed"] is True
    coverage = result.metrics["wald_coverage_worst"]
    assert (
        result.metrics["wald_coverage_fail_level"]
        < coverage
        < result.metrics["wald_coverage_warn_level"]
    )

    # A warn-tier location finding: the verdict stands, and the caveat quotes the measured
    # coverage, not the mean shift's rigid-shift figure (which did not fire).
    report = _report_with_verdict({"multiplier_bootstrap": result})
    assert report.verdict == DiagnosticVerdicts.CERTIFIED
    text = _next_step_text(report)
    assert text.startswith("CAVEAT") and "is usable" in text
    assert f"cover about {coverage:.1%}" in text
    assert "average shift" not in text
    summary = d.format_diagnostic_summary(report, color=False)
    assert "matched against the linearized draws" in summary


@pytest.mark.parametrize(
    "name", ["multiplier_bootstrap", "exact_nonlinear_perturbation"]
)
@pytest.mark.parametrize(
    ("drivers", "expected"),
    [
        (["wald_coverage"], DiagnosticVerdicts.NOT_CERTIFIED),
        (["mean_shift", "wald_coverage"], DiagnosticVerdicts.NOT_CERTIFIED),
        (["se_ratio_above", "wald_coverage"], DiagnosticVerdicts.INVALID),
        (["solver_fragility", "wald_coverage"], DiagnosticVerdicts.INVALID),
    ],
)
def test_a_tail_coverage_failure_routes_like_a_mean_shift_failure(
    name, drivers, expected
):
    check = _resolve_check(name, CheckStatuses.FAILED, drivers)
    assert d._is_location_only(check) is (expected == DiagnosticVerdicts.NOT_CERTIFIED)
    verdict, _ = _verdict_for(check)
    assert verdict == expected


def test_a_tail_coverage_warning_is_not_the_conservative_signal():
    # Like a mean-shift warning, it is about where the interval sits; only a below-band SE
    # ratio says the variance is overstated.
    verdict, _ = _verdict_for(
        _resolve_check(
            "multiplier_bootstrap",
            CheckStatuses.WARNING,
            [],
            ["wald_coverage"],
            shift=0.1,
        )
    )
    assert verdict == DiagnosticVerdicts.CERTIFIED


def test_a_location_failure_on_an_unhealthy_bootstrap_gets_no_next_step(monkeypatch):
    # The narrow bump fails the tail-coverage gate. With 3 of its 200 re-solves failing, the
    # FAILED from the converged subset stands (excluding the hard draws can only hide
    # distortion), but the solver is too unhealthy to have confirmed the variance -- so the run
    # is NOT CERTIFIED with no location NEXT STEP, which would claim it had.
    _fail_the_first_resolves(monkeypatch, 3)
    stacks, B, V_hat = _scalar_bootstrap_inputs()
    w = math.sqrt(float(V_hat[0, 0]))
    result = _run_scalar_bootstrap(
        _narrow_bump_map(w, 0.55, 0.5),
        stacks,
        B,
        V_hat,
        d.DiagnosticConfig(
            num_bootstrap_draws=100, nonlinear_solver_max_iterations=200
        ),
    )
    assert result.status == CheckStatuses.FAILED
    assert result.metrics["failure_drivers"] == ["wald_coverage"]
    assert result.metrics["variance_confirmed"] is False
    report = _report_with_verdict({"multiplier_bootstrap": result})
    assert report.verdict == DiagnosticVerdicts.NOT_CERTIFIED
    assert d._verdict_next_step_lines(report) == []


# ---------------------------------------------------------------------------
# 27. REGRESSION (PR #79, Copilot re-review of 5e9f6dc): the tail-coverage reading sizes its
#     interval to the re-solves' own 95% range, so it sees only where the interval sits. A
#     symmetric distortion that keeps the standard deviation at 1 SE but pushes the tails out
#     past 1.96 SE read exactly 95% while the reported interval covered ~90%, and the bootstrap,
#     which has no quantile-width gate, passed it. A second reading now judges the re-solves'
#     tail SHAPE at the linearized draws' spread (a width finding, wald_width), and both tail
#     gates judge an upper confidence bound on their reading, from resampling the ensemble's
#     perturbations: each reading rests on the few draws past the 2.5%/97.5% points, and on
#     their own they fell below the warn level on 12-19% of the two-cohort example's runs with no
#     effect on those runs' coverage.
# ---------------------------------------------------------------------------


def _symmetric_step_map(w, k, k_low, start, span, softness=0.05):
    """
    g(eta) = w*G(eta/w), with G odd and G' = k except G' ~ k_low over start < |x| < start + span.
    The roots, G^{-1}, jump outward by ~span SE across a sliver of perturbations near +/-G(start),
    moving mass from the shoulders out past 1.96 SE, while k slightly above 1 compresses the
    middle so the standard deviation barely moves. Monotone, with slope in (0, 2) as the chord
    solver needs. On the bootstrap's 200 draws, (1.066, 0.1, 1.5, 0.6) reads a tail-shape
    coverage of ~90.6% (bound ~91.1%) at an SE ratio of 1.08, and (1.058, 0.1, 1.6, 0.5) ~92.8%
    (bound ~93.5%) at 1.04.
    """

    def softplus(u):
        return jnp.logaddexp(0.0, u)

    def g_tilde(eta):
        x = eta / w
        a = jnp.abs(x)
        ramp = softness * (
            softplus((a - start) / softness)
            - softplus(-start / softness)
            - softplus((a - start - span) / softness)
            + softplus(-(start + span) / softness)
        )
        return w * (k * x - (k - k_low) * jnp.sign(x) * ramp)

    return g_tilde


def _antithetic_pattern(num_pairs):
    return [(1.0, j) for j in range(num_pairs)] + [(-1.0, j) for j in range(num_pairs)]


def _readings_for(linear, resolved, se=1.0, seed=0):
    return d._tail_coverage_readings(
        np.asarray(linear)[:, None],
        np.asarray(resolved)[:, None],
        _antithetic_pattern(len(linear) // 2),
        np.array([se]),
        ["theta_0"],
        d.DiagnosticConfig(),
        seed,
    )


def test_an_exact_reading_has_an_exact_bound():
    # Where a reading is exact on every sample, every resample reads it too, so the bound is the
    # reading: the identity and a rigid shift for both readings, any affine map for the shape
    # reading, and an odd map for the location reading -- which holds only because a direction's
    # two signs are resampled together, keeping every resample symmetric.
    rng = np.random.default_rng(3)
    half = rng.standard_normal(100)
    linear = np.concatenate([half, -half])
    for resolved, location, shape in (
        (linear, 0.95, 0.95),
        (linear + 0.5, d.wald_coverage_at_bias(0.5), 0.95),
        (1.2 * linear - 0.3, d.wald_coverage_at_bias(0.25), 0.95),
        (linear + 0.05 * linear**3, 0.95, None),
    ):
        readings = _readings_for(linear, resolved)
        assert readings["location"]["theta_0"] == pytest.approx(location, abs=1e-12)
        assert readings["location_upper"]["theta_0"] == pytest.approx(
            location, abs=1e-12
        )
        if shape is not None:
            assert readings["shape"]["theta_0"] == pytest.approx(shape, abs=1e-12)
            assert readings["shape_upper"]["theta_0"] == pytest.approx(shape, abs=1e-12)


def test_tail_noise_on_an_undistorted_ensemble_does_not_fire_the_gates():
    # Re-solves that scatter 0.3 SE around their linearized values, with no distortion at all:
    # on this ensemble both readings fall below the warn level by chance -- the shape reading
    # below the fail level -- and neither bound does.
    rng = np.random.default_rng(21)
    half = rng.standard_normal(100)
    linear = 2.0 * np.concatenate([half, -half])
    resolved = linear + 2.0 * 0.3 * rng.standard_normal(200)
    readings = _readings_for(linear, resolved, se=2.0)
    warn_level, fail_level = d._wald_coverage_levels(d.DiagnosticConfig())
    assert readings["location"]["theta_0"] < warn_level
    assert readings["shape"]["theta_0"] < warn_level
    assert readings["location_upper"]["theta_0"] > warn_level
    assert readings["shape_upper"]["theta_0"] > warn_level
    gate = d._evaluate_wald_coverage_gate(readings, d.DiagnosticConfig())
    assert gate["wald_coverage_gate_evaluable"] and gate["wald_width_gate_evaluable"]
    assert not (gate["wald_coverage_warned"] or gate["wald_width_warned"])


def _gate(location, location_upper, shape, shape_upper, total=None, total_upper=None):
    # The tail-total reading defaults to quiet (95%, wherever the location reading exists), so a
    # test of the location or shape gate is not also a test of the total.
    if total is None:
        total = {
            label: math.nan if math.isnan(value) else 0.95
            for label, value in location.items()
        }
    if total_upper is None:
        total_upper = dict(total)
    return d._evaluate_wald_coverage_gate(
        {
            "location": location,
            "location_upper": location_upper,
            "shape": shape,
            "shape_upper": shape_upper,
            "total": total,
            "total_upper": total_upper,
        },
        d.DiagnosticConfig(),
    )


@pytest.mark.parametrize(
    ("reading", "upper", "expected"),
    [
        # (warned, failed)
        pytest.param(0.950, 0.950, (False, False), id="quiet"),
        pytest.param(0.930, 0.945, (False, False), id="below warn, bound above"),
        pytest.param(0.925, 0.935, (True, False), id="bound below warn"),
        pytest.param(0.900, 0.930, (True, False), id="below fail, bound below warn"),
        pytest.param(0.900, 0.915, (True, True), id="bound below fail"),
    ],
)
def test_each_tail_gate_fires_on_its_bound_not_its_reading(reading, upper, expected):
    nominal = {"theta_0": 0.95}
    location = _gate({"theta_0": reading}, {"theta_0": upper}, nominal, nominal)
    assert (
        location["wald_coverage_warned"],
        location["wald_coverage_failed"],
    ) == expected
    assert not (location["wald_width_warned"] or location["wald_width_failed"])
    shape = _gate(nominal, nominal, {"theta_0": reading}, {"theta_0": upper})
    assert (shape["wald_width_warned"], shape["wald_width_failed"]) == expected
    assert not (shape["wald_coverage_warned"] or shape["wald_coverage_failed"])


def test_the_tail_gates_judge_the_target_with_the_lowest_bound():
    # theta_0 has the lower reading but the noisier ensemble; theta_1 is the one whose coverage
    # is confidently short. theta_2 has no identified SE.
    gate = _gate(
        {"theta_0": 0.95, "theta_1": 0.95, "theta_2": math.nan},
        {"theta_0": 0.95, "theta_1": 0.95, "theta_2": math.nan},
        {"theta_0": 0.910, "theta_1": 0.915, "theta_2": math.nan},
        {"theta_0": 0.948, "theta_1": 0.919, "theta_2": math.nan},
    )
    assert gate["wald_width_worst_target"] == "theta_1"
    assert gate["wald_width_worst"] == pytest.approx(0.915)
    assert gate["wald_width_worst_upper"] == pytest.approx(0.919)
    assert gate["wald_width_failed"] is True
    unevaluable = _gate(
        {"theta_0": math.nan},
        {"theta_0": math.nan},
        {"theta_0": 0.9},
        {"theta_0": math.nan},
    )
    assert not unevaluable["wald_coverage_gate_evaluable"]
    assert not unevaluable["wald_width_gate_evaluable"]
    assert not (unevaluable["wald_coverage_warned"] or unevaluable["wald_width_warned"])


@pytest.mark.parametrize(
    "name", ["multiplier_bootstrap", "exact_nonlinear_perturbation"]
)
@pytest.mark.parametrize(
    "drivers",
    [["wald_width"], ["mean_shift", "wald_width"], ["wald_coverage", "wald_width"]],
)
def test_a_tail_width_failure_is_invalid_like_a_failing_se_ratio(name, drivers):
    check = _resolve_check(name, CheckStatuses.FAILED, drivers)
    assert not d._is_location_only(check)
    verdict, _ = _verdict_for(check)
    assert verdict == DiagnosticVerdicts.INVALID


def test_a_tail_width_warning_is_not_the_conservative_signal():
    # The width warning says the interval is too NARROW, the opposite of what CONSERVATIVE
    # reports.
    verdict, _ = _verdict_for(
        _resolve_check(
            "multiplier_bootstrap",
            CheckStatuses.WARNING,
            [],
            ["wald_width"],
            shift=0.1,
        )
    )
    assert verdict == DiagnosticVerdicts.CERTIFIED


def test_the_location_caveat_reads_only_the_tail_location_gate():
    # A tail-shape finding is about the interval's width, not where it sits.
    assert (
        d._fired_location_gates(
            {
                "wald_coverage_warned": False,
                "wald_coverage_failed": False,
                "wald_width_warned": True,
                "wald_width_failed": False,
                "wald_width_worst": 0.93,
            }
        )
        == {}
    )
    assert d._fired_location_gates(
        {
            "wald_coverage_warned": True,
            "wald_coverage_failed": False,
            "wald_coverage_worst": 0.93,
        }
    ) == {"wald_coverage": (False, 0.93)}


def _scalar_step_bootstrap(k, k_low, start, span):
    stacks, B, V_hat = _scalar_bootstrap_inputs()
    w = math.sqrt(float(V_hat[0, 0]))
    return _run_scalar_bootstrap(
        _symmetric_step_map(w, k, k_low, start, span),
        stacks,
        B,
        V_hat,
        d.DiagnosticConfig(
            num_bootstrap_draws=100, nonlinear_solver_max_iterations=400
        ),
    )


def _assert_only_the_tail_shape_sees_it(result):
    # The spread is within its limits, the map is odd so neither the average nor the
    # tail-location reading moves, and every re-solve converged.
    assert result.metrics["se_ratio_warned"] is False
    assert result.metrics["se_ratio_conservative"] is False
    assert result.metrics["mean_shift_se"] < result.metrics["mean_shift_warn_threshold"]
    assert result.metrics["wald_coverage_upper_by_target"]["theta_0"] == pytest.approx(
        0.95, abs=1e-6
    )
    assert result.metrics["num_converged_trials"] == result.metrics["num_trials"]
    return result.metrics["wald_width_worst"], result.metrics["wald_width_worst_upper"]


def test_the_bootstrap_fails_a_symmetric_tail_spill_its_other_gates_cannot_see():
    result = _scalar_step_bootstrap(1.066, 0.1, 1.5, 0.6)
    coverage, upper = _assert_only_the_tail_shape_sees_it(result)
    assert coverage == pytest.approx(0.906, abs=0.01)
    assert upper < result.metrics["wald_coverage_fail_level"]
    assert result.status == CheckStatuses.FAILED
    assert result.metrics["failure_drivers"] == ["wald_width"]
    assert result.metrics["variance_confirmed"] is False
    assert any("interval's WIDTH" in message for message in result.warnings)
    # A width failure is INVALID, like a failing SE ratio, and gets no location NEXT STEP.
    report = _report_with_verdict({"multiplier_bootstrap": result})
    assert report.verdict == DiagnosticVerdicts.INVALID
    assert d._verdict_next_step_lines(report) == []


def test_a_tail_width_warning_keeps_the_verdict_and_prints_a_width_caveat():
    result = _scalar_step_bootstrap(1.058, 0.1, 1.6, 0.5)
    coverage, upper = _assert_only_the_tail_shape_sees_it(result)
    assert (
        result.metrics["wald_coverage_fail_level"]
        < upper
        < result.metrics["wald_coverage_warn_level"]
    )
    assert result.status == CheckStatuses.WARNING
    assert result.metrics["warning_drivers"] == ["wald_width"]
    assert result.metrics["failure_drivers"] == []
    # The interval's width was not confirmed, whatever the standard deviation did.
    assert result.metrics["variance_confirmed"] is False
    report = _report_with_verdict({"multiplier_bootstrap": result})
    assert report.verdict == DiagnosticVerdicts.CERTIFIED
    text = _next_step_text(report)
    assert text.startswith(
        "CAVEAT: multiplier_bootstrap found the re-solved estimates' tails heavier than"
    )
    assert f"cover about {coverage:.1%}" in text
    # It claims nothing about the SE comparison, unlike the location caveat.
    assert "VARIANCE was confirmed" not in text


def test_the_exact_check_judges_the_tail_spill_at_its_bound():
    # At its default 15 paired directions -- 30 draws, one past each 2.5% point -- the exact
    # check's shape reading falls below the fail level, but resampling 15 directions moves it so
    # much that the bound clears the warn level: 30 draws cannot tell this distortion from
    # chance, and the bootstrap's 200 can (above). Its own quantile-width gate, interpolating
    # between the two outermost draws on each side, misses it too.
    stacks, B, V_hat = _scalar_bootstrap_inputs()
    w = math.sqrt(float(V_hat[0, 0]))
    result = _run_scalar_exact_check(
        _symmetric_step_map(w, 1.066, 0.1, 1.5, 0.6),
        stacks,
        B,
        V_hat,
        d.DiagnosticConfig(
            num_exact_directions=15, nonlinear_solver_max_iterations=400
        ),
    )
    assert (
        result.metrics["wald_width_worst"] < result.metrics["wald_coverage_fail_level"]
    )
    assert (
        result.metrics["wald_width_worst_upper"]
        > result.metrics["wald_coverage_warn_level"]
    )
    assert result.status == CheckStatuses.PASSED


def _width_warning_check(
    shape, location=0.95, warning_drivers=("wald_width",), shift=0.1
):
    check = _resolve_check(
        "multiplier_bootstrap",
        CheckStatuses.WARNING,
        [],
        list(warning_drivers),
        shift=shift,
    )
    check.metrics.update(
        {
            "wald_coverage_by_target": {"theta_0": location},
            "wald_coverage_worst": location,
            "wald_coverage_worst_target": "theta_0",
            "wald_coverage_warned": location < 0.9396,
            "wald_coverage_failed": False,
            "wald_width_by_target": {"theta_0": shape},
            "wald_width_worst": shape,
            "wald_width_worst_upper": shape + 0.005,
            "wald_width_worst_target": "theta_0",
            "wald_width_warned": True,
            "wald_width_failed": False,
            "wald_coverage_warn_level": 0.9396,
            "wald_coverage_fail_level": 0.9209,
        }
    )
    return check


def test_a_width_warning_replaces_the_location_caveat():
    # A run with both a location and a width warning: the location caveat would say the
    # variance was confirmed and only the center was off, which the width warning contradicts.
    check = _width_warning_check(
        0.927, warning_drivers=("mean_shift", "wald_width"), shift=0.35
    )
    report = _report_with_verdict({"multiplier_bootstrap": check})
    assert report.verdict == DiagnosticVerdicts.CERTIFIED
    text = _next_step_text(report)
    assert "VARIANCE was confirmed" not in text
    assert "heavier than their standard deviation implies" in text
    assert "cover about 92.7% of them" in text
    # With the location caveat withheld, the width caveat says the estimates were found off
    # center, and names no remedy (sections 32 and 33).
    assert "percentile_bootstrap_ci" not in text
    assert "A re-solve check also found the re-solved estimates off center" in text
    assert "No interval in this package is validated to correct for this" in text


def test_no_width_caveat_under_a_verdict_that_does_not_report():
    check = _width_warning_check(0.93)
    indeterminate = _cr("influence_concentration", CheckStatuses.INDETERMINATE)
    report = _report_with_verdict(
        {"multiplier_bootstrap": check, "influence_concentration": indeterminate}
    )
    assert report.verdict == DiagnosticVerdicts.NOT_CERTIFIED
    assert d._width_caveat_lines(report) == []


# ---------------------------------------------------------------------------
# 28. REGRESSION (PR #79, Copilot re-review of a8e3927), five findings:
#     (1) The location and shape readings each isolate one cause, while the levels are about
#         what the causes cost together: re-solves a little off center with tails a little
#         heavy read 92.9% and 93.2%, each above the 92.1% failure level, while the reported
#         interval covers 91.5% of them. A tail-TOTAL reading now judges both together, and
#         where the tail shape does not account for its firing it is a location finding.
#     (2) A tail gate passed when one target had a bound and another, with a reading, had none.
#     (3, 4) The mean shift's coverage figure holds only for a rigid shift of a normal
#         distribution with the reported SE, which a quiet tail gate does not establish.
#     (5) Setting a location failure aside read PASSED although the tail gates were unevaluable,
#         so the fail-tier NEXT STEP printed on a run the ladder holds at INDETERMINATE.
# ---------------------------------------------------------------------------


def _combined_distortion_map(shift=0.49):
    """
    Copilot's example as a map of the linearized draws: the quantile function of
    0.88 N(0, 0.8^2) + 0.06 N(-2, 0.4^2) + 0.06 N(2, 0.4^2), rescaled to unit standard
    deviation and displaced by `shift` SE.
    """
    grid = np.linspace(-6.0, 6.0, 24001)
    weights = np.array([0.88, 0.06, 0.06])
    means = np.array([0.0, -2.0, 2.0])
    sds = np.array([0.8, 0.4, 0.4])
    cdf = (weights * scipy.stats.norm.cdf((grid[:, None] - means) / sds)).sum(axis=1)
    mixture_sd = math.sqrt(float(np.sum(weights * (sds**2 + means**2))))

    def T(z):
        return np.interp(scipy.stats.norm.cdf(z), cdf, grid) / mixture_sd + shift

    return T


def _antithetic(pairs=100, seed=0):
    x = np.random.default_rng(seed).standard_normal(pairs)
    pattern = [(1.0, j) for j in range(pairs)] + [(-1.0, j) for j in range(pairs)]
    return np.concatenate([x, -x]), pattern


def test_the_total_reading_matches_each_reading_where_its_cause_acts_alone():
    linear, _ = _antithetic()
    # A change of spread alone: nothing for the total to see.
    assert d._implied_wald_total_coverage(linear, 1.3 * linear, 1.0) == pytest.approx(
        0.95, abs=1e-12
    )
    # A displacement (with a change of spread): the tail-location reading, exactly the rigid
    # formula in units of the re-solves' own spread.
    affine = 0.9 * linear + 0.4
    assert d._implied_wald_total_coverage(linear, affine, 1.0) == pytest.approx(
        d._implied_wald_coverage(linear, affine, 1.0), abs=1e-12
    )
    assert d._implied_wald_total_coverage(linear, affine, 1.0) == pytest.approx(
        d.wald_coverage_at_bias(0.4 / 0.9), abs=1e-12
    )
    # A centered odd distortion: the tail-shape reading.
    step = np.where(
        np.abs(linear) < 1.62, linear / 3, linear / 3 + 2.6 * np.sign(linear)
    )
    assert d._implied_wald_total_coverage(linear, step, 1.0) == pytest.approx(
        d._implied_wald_shape_coverage(linear, step, 1.0), abs=1e-9
    )
    assert math.isnan(d._implied_wald_total_coverage(linear[:2], linear[:2], 1.0))
    assert math.isnan(
        d._implied_wald_total_coverage(linear, np.zeros_like(linear), 1.0)
    )


def test_the_total_reading_sees_location_and_shape_together():
    # Population limit: 200,000 equally weighted quantile points.
    n = 200_000
    linear = scipy.stats.norm.ppf((np.arange(n) + 0.5) / n)
    resolved = _combined_distortion_map()(linear)
    warn, fail = d._wald_coverage_levels(d.DiagnosticConfig())
    location = d._implied_wald_coverage(linear, resolved, 1.0)
    shape = d._implied_wald_shape_coverage(linear, resolved, 1.0)
    total = d._implied_wald_total_coverage(linear, resolved, 1.0)
    assert location == pytest.approx(0.9293, abs=1e-3)
    assert shape == pytest.approx(0.9322, abs=1e-3)
    assert fail < location < warn and fail < shape < warn
    # The reported interval's own coverage of the re-solves, which neither reading shows.
    assert total == pytest.approx(float(np.mean(np.abs(resolved) <= 1.96)), abs=1e-3)
    assert total == pytest.approx(0.9148, abs=1e-3)
    assert total < fail


def test_the_total_gate_fails_where_neither_reading_alone_does():
    config = d.DiagnosticConfig()
    linear, pattern = _antithetic(seed=0)
    resolved = _combined_distortion_map()(linear)
    readings = d._tail_coverage_readings(
        linear[:, None],
        resolved[:, None],
        pattern,
        np.array([1.0]),
        ["theta_0"],
        config,
        config.random_seed + 19,
    )
    gate = d._evaluate_wald_coverage_gate(readings, config)
    assert gate["wald_total_failed"]
    assert not gate["wald_coverage_failed"] and not gate["wald_width_failed"]
    findings = d._tail_gate_findings(gate)
    # The shape alone does not reach the failing level, so the shortfall is where the interval
    # sits: a location finding.
    assert findings["location_failed"] and findings["total_as_location_failed"]
    assert not findings["width_failed"]
    rows = [
        row
        for row in d._wald_coverage_criteria(gate)
        if "where they sit and the shape of their tails together" in row.description
    ]
    assert [row.ok for row in rows] == [False, False]


def _one_target_gate(shape, total):
    quiet = {"theta_0": 0.95}
    return _gate(
        quiet,
        quiet,
        {"theta_0": shape},
        {"theta_0": shape},
        {"theta_0": total},
        {"theta_0": total},
    )


@pytest.mark.parametrize(
    ("shape", "total", "expected"),
    [
        pytest.param(
            0.95,
            0.91,
            {"location_failed": True, "location_warned": True, "width_failed": False},
            id="total alone fails: location",
        ),
        pytest.param(
            0.93,
            0.91,
            {"location_failed": True, "width_warned": True, "width_failed": False},
            id="total fails, shape only warns: location failure",
        ),
        pytest.param(
            0.91,
            0.91,
            {"location_failed": False, "location_warned": False, "width_failed": True},
            id="total and shape fail: width only",
        ),
        pytest.param(
            0.95,
            0.93,
            {"location_warned": True, "location_failed": False},
            id="total alone warns: location warning",
        ),
        pytest.param(
            0.93,
            0.93,
            {"location_warned": False, "width_warned": True},
            id="total and shape warn: width only",
        ),
    ],
)
def test_the_total_gate_is_a_location_finding_unless_the_shape_accounts_for_it(
    shape, total, expected
):
    findings = d._tail_gate_findings(_one_target_gate(shape, total))
    assert {key: findings[key] for key in expected} == expected


@pytest.mark.parametrize(
    ("metrics", "expected"),
    [
        pytest.param(
            {},
            {
                "location_warned": False,
                "location_failed": False,
                "width_warned": False,
                "width_failed": False,
                "evaluable": True,
            },
            id="a report written before the gates",
        ),
        pytest.param(
            {"wald_total_gate_evaluable": False},
            {"evaluable": False},
            id="an unevaluable total gate",
        ),
    ],
)
def test_the_tail_findings_read_a_report_missing_their_keys(metrics, expected):
    findings = d._tail_gate_findings(metrics)
    assert {key: findings[key] for key in expected} == expected


@pytest.mark.parametrize(
    ("total", "upper", "status", "verdict", "lead"),
    [
        (
            0.910,
            0.915,
            CheckStatuses.FAILED,
            DiagnosticVerdicts.NOT_CERTIFIED,
            "NEXT STEP",
        ),
        (0.930, 0.935, CheckStatuses.WARNING, DiagnosticVerdicts.CERTIFIED, "CAVEAT"),
    ],
)
def test_a_total_finding_routes_through_the_bootstrap_as_a_location_finding(
    monkeypatch, total, upper, status, verdict, lead
):
    def readings(linear_rows, resolved_rows, pattern, se, labels, config, seed):
        quiet = dict.fromkeys(labels, 0.95)
        return {
            "location": quiet,
            "location_upper": quiet,
            "shape": quiet,
            "shape_upper": quiet,
            "total": dict.fromkeys(labels, total),
            "total_upper": dict.fromkeys(labels, upper),
        }

    monkeypatch.setattr(d, "_tail_coverage_readings", readings)
    stacks, B, V_hat = _scalar_bootstrap_inputs()
    result = _run_scalar_bootstrap(
        _affine_map(B), stacks, B, V_hat, d.DiagnosticConfig(num_bootstrap_draws=100)
    )
    assert result.status == status
    drivers = "failure_drivers" if status == CheckStatuses.FAILED else "warning_drivers"
    assert result.metrics[drivers] == ["wald_coverage"]
    assert result.metrics["variance_confirmed"] is True
    assert any("Total tail coverage" in w for w in result.warnings)
    report = _report_with_verdict({"multiplier_bootstrap": result})
    assert report.verdict == verdict
    text = _next_step_text(report)
    assert text.startswith(lead)
    assert f"cover about {total:.1%}" in text
    assert "rescaled to the linearized draws' spread" in text


def test_a_tail_gate_with_a_target_missing_its_bound_cannot_pass():
    # theta_1 has a reading but too few usable resamples for a bound: the gate cannot vouch for
    # it, though it still fails on theta_0's bound.
    gate = _gate(
        {"theta_0": 0.95, "theta_1": 0.93},
        {"theta_0": 0.96, "theta_1": math.nan},
        {"theta_0": 0.95, "theta_1": 0.95},
        {"theta_0": 0.96, "theta_1": 0.96},
    )
    assert gate["wald_coverage_gate_evaluable"] is False
    assert not gate["wald_coverage_warned"]
    assert gate["wald_width_gate_evaluable"] is True
    assert d._tail_gate_findings(gate)["evaluable"] is False
    failing = _gate(
        {"theta_0": 0.90, "theta_1": 0.93},
        {"theta_0": 0.91, "theta_1": math.nan},
        {"theta_0": 0.95, "theta_1": 0.95},
        {"theta_0": 0.96, "theta_1": 0.96},
    )
    assert failing["wald_coverage_gate_evaluable"] is False
    assert failing["wald_coverage_failed"] is True


def test_the_mean_shift_message_promises_its_coverage_only_for_a_rigid_normal_shift():
    message = d._mean_shift_message(0.6, 0.5, "failure", 0.5)
    assert (
        "If the re-solves moved as a whole (a rigid shift of a normal distribution with the "
        "reported SE)" in message
    )
    assert f"would cover about {d.wald_coverage_at_bias(0.6):.1%}" in message
    assert "is expected to cover" not in message


def test_setting_a_location_failure_aside_keeps_an_unevaluable_tail_gate_indeterminate():
    def report_with(evaluable):
        check = _resolve_check(
            "multiplier_bootstrap", CheckStatuses.FAILED, ["mean_shift"]
        )
        check.metrics.update(
            {
                "mean_shift_gate_evaluable": True,
                "wald_coverage_gate_evaluable": evaluable,
                "wald_width_gate_evaluable": evaluable,
                "wald_total_gate_evaluable": evaluable,
            }
        )
        return _report_with_verdict({"multiplier_bootstrap": check})

    # e.g. tail_coverage_resamples=1: no tail bound, yet a healthy SE comparison. Without the
    # mean-shift failure the ladder would read INDETERMINATE, so the NEXT STEP must not print.
    unevaluable = report_with(False)
    assert unevaluable.verdict == DiagnosticVerdicts.NOT_CERTIFIED
    assert (
        d._verdict_with_location_failures_set_aside(unevaluable)
        == DiagnosticVerdicts.NOT_CERTIFIED
    )
    assert d._verdict_next_step_lines(unevaluable) == []

    evaluable = report_with(True)
    assert (
        d._verdict_with_location_failures_set_aside(evaluable)
        == DiagnosticVerdicts.CERTIFIED
    )
    assert _next_step_text(evaluable).startswith("NEXT STEP")


# ---------------------------------------------------------------------------
# 29. REGRESSION (PR #79, Copilot re-review of c59b9bb), two slips in section 28's fixes:
#     (1) The tail-total attribution read the gates' aggregate flags, so a tail-shape warning on
#         one target absorbed a tail-total warning on another whose own shape passed, dropping
#         that target's displacement from the drivers and findings. It is now made target by
#         target, against the same target's shape bound, and a finding quotes the target it was
#         attributed to.
#     (2) A gate that failed on one target while another lacked a bound showed [not evaluated]
#         in the summary, though the status counted the failure.
# ---------------------------------------------------------------------------


def _two_target_gate(shape, total):
    quiet = {"theta_0": 0.95, "theta_1": 0.95}
    labels = ("theta_0", "theta_1")
    return _gate(
        quiet,
        quiet,
        dict(zip(labels, shape, strict=True)),
        dict(zip(labels, shape, strict=True)),
        dict(zip(labels, total, strict=True)),
        dict(zip(labels, total, strict=True)),
    )


def test_a_shape_warning_on_one_target_does_not_absorb_another_targets_total_warning():
    # Copilot's example: theta_0's shape warns; theta_1's shape passes, so its total shortfall
    # is where its interval sits.
    gate = _two_target_gate(shape=(0.935, 0.947), total=(0.935, 0.932))
    findings = d._tail_gate_findings(gate)
    assert findings["width_warned"] and not findings["width_failed"]
    assert findings["location_warned"] and not findings["location_failed"]
    assert findings["total_as_location_target_warned"] == "theta_1"
    messages = d._wald_coverage_messages(gate, "warning")
    assert any(m.startswith("Tail-shape coverage 93.5% on theta_0") for m in messages)
    assert any(m.startswith("Total tail coverage 93.2% on theta_1") for m in messages)
    assert d._fired_location_gates(gate) == {"wald_total": (False, 0.932)}


def test_a_shape_failure_on_one_target_does_not_absorb_another_targets_total_failure():
    gate = _two_target_gate(shape=(0.91, 0.95), total=(0.91, 0.915))
    findings = d._tail_gate_findings(gate)
    assert findings["width_failed"] and findings["location_failed"]
    assert findings["total_as_location_target_failed"] == "theta_1"
    messages = d._wald_coverage_messages(gate, "failure")
    assert any(m.startswith("Total tail coverage 91.5% on theta_1") for m in messages)


def test_a_total_shortfall_the_same_targets_shape_accounts_for_stays_a_width_finding():
    gate = _two_target_gate(shape=(0.935, 0.95), total=(0.935, 0.95))
    findings = d._tail_gate_findings(gate)
    assert findings["width_warned"]
    assert not findings["location_warned"]
    assert findings["total_as_location_target_warned"] == ""
    assert not any(
        m.startswith("Total tail coverage")
        for m in d._wald_coverage_messages(gate, "warning")
    )


def test_a_total_location_finding_quotes_its_own_target_not_the_gates_worst():
    # The gate's worst total is theta_0's, which its own shape accounts for (a width failure);
    # the location finding is theta_1's warning, and that is the target and figure quoted.
    gate = _two_target_gate(shape=(0.91, 0.95), total=(0.91, 0.93))
    assert gate["wald_total_worst_target"] == "theta_0"
    findings = d._tail_gate_findings(gate)
    assert findings["location_warned"] and not findings["location_failed"]
    assert findings["total_as_location_target_warned"] == "theta_1"
    assert d._total_as_location_quote(gate, failed=False) == ("theta_1", 0.93, 0.93)
    assert d._fired_location_gates(gate) == {"wald_total": (False, 0.93)}
    assert any(
        m.startswith("Total tail coverage 93.0% on theta_1")
        for m in d._wald_coverage_messages(gate, "warning")
    )


def _location_rows(gate):
    return [
        row
        for row in d._wald_coverage_criteria(gate)
        if "sits off center enough to cost" in row.description
    ]


def test_a_failure_measured_on_one_target_shows_as_failed_when_another_has_no_bound():
    gate = _gate(
        {"theta_0": 0.90, "theta_1": 0.93},
        {"theta_0": 0.91, "theta_1": math.nan},
        {"theta_0": 0.95, "theta_1": 0.95},
        {"theta_0": 0.96, "theta_1": 0.96},
    )
    assert gate["wald_coverage_failed"] and not gate["wald_coverage_gate_evaluable"]
    rows = _location_rows(gate)
    assert [(row.severity, row.ok) for row in rows] == [
        ("fail", False),
        ("warn", False),
    ]
    assert all(
        row.value == "worst 90.0% (theta_0); bound 91.0%; not judged on theta_1"
        for row in rows
    )


def test_a_gate_with_no_shortfall_and_a_missing_bound_is_not_evaluated():
    gate = _gate(
        {"theta_0": 0.95, "theta_1": 0.93},
        {"theta_0": 0.96, "theta_1": math.nan},
        {"theta_0": 0.95, "theta_1": 0.95},
        {"theta_0": 0.96, "theta_1": 0.96},
    )
    rows = _location_rows(gate)
    assert [row.ok for row in rows] == [None, None]
    assert all(row.value.endswith("; not judged on theta_1") for row in rows)
    no_bounds = _gate(
        {"theta_0": 0.95},
        {"theta_0": math.nan},
        {"theta_0": 0.95},
        {"theta_0": math.nan},
    )
    rows = _location_rows(no_bounds)
    assert [row.ok for row in rows] == [None, None]
    assert all(row.value == "not evaluable on this ensemble" for row in rows)


def test_an_unevaluable_tail_gate_names_the_target_it_could_not_bound(monkeypatch):
    def readings(linear_rows, resolved_rows, pattern, se, labels, config, seed):
        quiet = dict.fromkeys(labels, 0.95)
        return {
            "location": quiet,
            "location_upper": quiet,
            "shape": quiet,
            "shape_upper": quiet,
            "total": quiet,
            "total_upper": dict.fromkeys(labels, math.nan),
        }

    monkeypatch.setattr(d, "_tail_coverage_readings", readings)
    stacks, B, V_hat = _scalar_bootstrap_inputs()
    result = _run_scalar_bootstrap(
        _affine_map(B), stacks, B, V_hat, d.DiagnosticConfig(num_bootstrap_draws=100)
    )
    assert result.status == CheckStatuses.INDETERMINATE
    assert any(
        "could not judge target(s) theta_0 (no reading, or too few usable resamples"
        in w
        for w in result.warnings
    )
    assert not any("for any target" in w for w in result.warnings)


# ---------------------------------------------------------------------------
# 30. REGRESSION (PR #79, Copilot re-review of ea59916): a tail gate's completeness rule asked a
#     bound only of the targets that had a reading, on the premise that a missing reading means
#     an unidentified SE. But _quantile_matching also rejects a constant linearized or re-solved
#     sample with a finite SE -- possible with discrete multipliers and few directions -- so with
#     another target healthy all three gates read evaluable and the run could certify without
#     judging that target. Every requested target now needs a reading and a bound.
# ---------------------------------------------------------------------------


def _readings_with_an_unreadable_target(unreadable_linear, unreadable_resolved):
    rng = np.random.default_rng(0)
    n = 100
    healthy = rng.normal(size=n)
    pattern = [(1.0, j) for j in range(n)]
    return d._tail_coverage_readings(
        np.column_stack([healthy, unreadable_linear(n, rng)]),
        np.column_stack([healthy, unreadable_resolved(n, rng)]),
        pattern,
        np.array([1.0, 1.0]),
        ["theta_0", "theta_1"],
        d.DiagnosticConfig(),
        7,
    )


@pytest.mark.parametrize(
    ("unreadable_linear", "unreadable_resolved"),
    [
        pytest.param(
            lambda n, rng: np.zeros(n),
            lambda n, rng: rng.choice([-0.5, 0.5], size=n),
            id="constant linearized draws",
        ),
        pytest.param(
            lambda n, rng: rng.normal(size=n),
            lambda n, rng: np.full(n, 0.3),
            id="constant re-solves",
        ),
    ],
)
def test_a_target_the_matching_cannot_read_leaves_the_tail_gates_unevaluable(
    unreadable_linear, unreadable_resolved
):
    readings = _readings_with_an_unreadable_target(
        unreadable_linear, unreadable_resolved
    )
    assert math.isnan(readings["location"]["theta_1"])
    assert not math.isnan(readings["location"]["theta_0"])
    gate = d._evaluate_wald_coverage_gate(readings, d.DiagnosticConfig())
    for prefix in ("wald_coverage", "wald_width", "wald_total"):
        assert gate[f"{prefix}_gate_evaluable"] is False
        assert not gate[f"{prefix}_warned"]
    assert d._tail_gate_findings(gate)["evaluable"] is False
    rows = d._wald_coverage_criteria(gate)
    assert all(row.ok is None for row in rows)
    assert all(row.value.endswith("; not judged on theta_1") for row in rows)


def test_a_failure_measured_on_one_target_still_fails_beside_an_unread_one():
    gate = _gate(
        {"theta_0": 0.90, "theta_1": math.nan},
        {"theta_0": 0.91, "theta_1": math.nan},
        {"theta_0": 0.95, "theta_1": math.nan},
        {"theta_0": 0.96, "theta_1": math.nan},
    )
    assert gate["wald_coverage_failed"]
    assert not gate["wald_coverage_gate_evaluable"]
    assert d._tail_targets_unjudged(gate, "wald_coverage") == ["theta_1"]
    assert [row.ok for row in _location_rows(gate)] == [False, False]


# ---------------------------------------------------------------------------
# 31. REGRESSION (PR #79, Copilot re-review of 4a2b33d): the location findings named ADR 0003's
#     percentile refit bootstrap as the remedy, saying it re-centered the interval. ADR 0003
#     validated it on a different problem (a noisy SE, not a biased estimate), and under the
#     premise the location gates use to quote coverage it moves the interval the same way as
#     the shift, lowering coverage further. The printed text now names no remedy.
# ---------------------------------------------------------------------------


def test_the_percentile_interval_moves_with_a_rigid_shift_and_covers_less():
    # The premise behind every coverage figure the location gates quote: the re-solves'
    # displacement D stands in for the estimate's error. Under a rigid shift of delta SE the
    # Wald interval covers wald_coverage_at_bias(delta), while the percentile interval
    # [theta_hat + q_lo(D), theta_hat + q_hi(D)] follows the re-solves and covers
    # wald_coverage_at_bias(2 * delta): it doubles the displacement instead of undoing it.
    rng = np.random.default_rng(0)
    for delta in (0.30, 0.50):
        displacement = rng.standard_normal(2_000_000) + delta
        q_lo, q_hi = np.quantile(displacement, [0.025, 0.975])
        wald = np.mean(np.abs(displacement) <= 1.959964)
        percentile = np.mean((displacement >= -q_hi) & (displacement <= -q_lo))
        assert wald == pytest.approx(d.wald_coverage_at_bias(delta), abs=2e-3)
        assert percentile == pytest.approx(d.wald_coverage_at_bias(2 * delta), abs=2e-3)
        assert percentile < wald


def test_the_failing_tier_next_step_names_no_remedy():
    text = _next_step_text(_report_with_verdict({"multiplier_bootstrap": _fail_tier()}))
    assert text.startswith("NEXT STEP")
    assert "Do not report it as a 95% interval" in text
    assert (
        "no interval in this package is validated to correct for such a shift" in text
    )
    assert "The percentile refit bootstrap (docs/adr/0003) does not" in text
    assert "re-center" not in text
    assert "remedy" not in text.lower()


def test_the_warn_tier_caveat_names_no_remedy():
    text = _next_step_text(_report_with_verdict({"multiplier_bootstrap": _warn_tier()}))
    assert text.startswith("CAVEAT") and "is usable" in text
    assert "percentile" not in text
    assert "re-center" not in text


def test_the_location_findings_say_no_correction_is_validated():
    quiet = {"theta_0": 0.95}
    location = _gate({"theta_0": 0.90}, {"theta_0": 0.91}, quiet, quiet)
    total = _gate(
        quiet,
        quiet,
        quiet,
        quiet,
        total={"theta_0": 0.90},
        total_upper={"theta_0": 0.91},
    )
    messages = [
        d._mean_shift_message(0.6, 0.5, "failure", 0.5),
        *d._wald_coverage_messages(location, "failure"),
        *d._wald_coverage_messages(total, "failure"),
    ]
    assert len(messages) == 3
    for message in messages:
        assert "no interval in this package is validated to correct for it" in (
            message.lower()
        )
        assert "re-center" not in message


def test_the_verdict_key_names_no_remedy_for_a_location_finding():
    cause = d._VERDICT_KEY_CAUSES[DiagnosticVerdicts.NOT_CERTIFIED]
    assert "re-center" not in cause
    assert "no interval in this package is validated to correct for it" in cause


# ---------------------------------------------------------------------------
# 32. REGRESSION (PR #79, Copilot re-review of 82d4a05): with a location warning beside a
#     tail-shape warning, the location caveat is withheld (a width finding is not a
#     location-only one), and the width caveat still told the reader to report the percentile
#     interval, which moves the same way as the shift. Section 33 goes further: the caveat now
#     names no remedy at all, and says when a location shift accompanies it.
# ---------------------------------------------------------------------------


def test_a_width_caveat_alone_names_no_remedy():
    report = _report_with_verdict({"multiplier_bootstrap": _width_warning_check(0.93)})
    assert report.verdict == DiagnosticVerdicts.CERTIFIED
    text = _next_step_text(report)
    assert "heavier than their standard deviation implies" in text
    assert "percentile_bootstrap_ci" not in text
    assert "No interval in this package is validated to correct for this" in text
    assert "A re-solve check also found" not in text


def test_a_location_warning_in_the_other_check_is_named_in_the_width_caveat():
    report = _report_with_verdict(
        {
            "multiplier_bootstrap": _width_warning_check(0.93),
            "exact_nonlinear_perturbation": _warn_tier("exact_nonlinear_perturbation"),
        }
    )
    assert report.verdict == DiagnosticVerdicts.CERTIFIED
    text = _next_step_text(report)
    assert "heavier than their standard deviation implies" in text
    assert "VARIANCE was confirmed" not in text
    assert "percentile_bootstrap_ci" not in text
    assert "A re-solve check also found the re-solved estimates off center" in text


# ---------------------------------------------------------------------------
# 33. REGRESSION (PR #79, Copilot re-review of 02c2484): a quiet location check does not
#     establish a zero shift, so even alone the width caveat's pointer to the percentile
#     interval could make coverage worse. The unit-SD mixture shifted 0.29 SE leaves the
#     location gates quiet and the shape and total gates warning, and on the premise the gates
#     quote coverage on, the percentile interval covers less than the Wald one. The caveat now
#     names no remedy.
# ---------------------------------------------------------------------------


def test_a_sub_threshold_shift_beside_heavy_tails_makes_the_percentile_interval_worse():
    n = 200_000
    linear = scipy.stats.norm.ppf((np.arange(n) + 0.5) / n)
    resolved = _combined_distortion_map(shift=0.29)(linear)
    warn, fail = d._wald_coverage_levels(d.DiagnosticConfig())
    location = d._implied_wald_coverage(linear, resolved, 1.0)
    shape = d._implied_wald_shape_coverage(linear, resolved, 1.0)
    total = d._implied_wald_total_coverage(linear, resolved, 1.0)
    # The location gates stay quiet: the mean shift is under its 0.30 SE warning floor and
    # the tail-location reading is above its warning level.
    assert float(np.mean(resolved)) == pytest.approx(0.29, abs=1e-3)
    assert location == pytest.approx(0.9423, abs=1e-3)
    assert location > warn
    # The shape and total gates warn, the total counted as width because the shape fires at
    # the same tier on the same target.
    assert fail < shape < warn
    assert fail < total < warn
    findings = d._tail_gate_findings(
        _gate(
            {"theta_0": location},
            {"theta_0": location},
            {"theta_0": shape},
            {"theta_0": shape},
            total={"theta_0": total},
            total_upper={"theta_0": total},
        )
    )
    assert findings["width_warned"]
    assert not findings["location_warned"]
    # On that premise -- the re-solves' displacement stands in for the estimate's error --
    # the percentile interval covers less than the Wald interval.
    q_lo, q_hi = np.quantile(resolved, [0.025, 0.975])
    wald = float(np.mean(np.abs(resolved) <= 1.959964))
    percentile = float(np.mean((resolved >= -q_hi) & (resolved <= -q_lo)))
    assert wald == pytest.approx(0.9264, abs=1e-3)
    assert percentile == pytest.approx(0.9218, abs=1e-3)
    assert percentile < wald


def test_the_width_caveat_for_that_case_names_no_remedy():
    check = _width_warning_check(0.9322, location=0.9423, shift=0.29)
    report = _report_with_verdict({"multiplier_bootstrap": check})
    assert report.verdict == DiagnosticVerdicts.CERTIFIED
    text = _next_step_text(report)
    assert "cover about 93.2% of them" in text
    assert "percentile_bootstrap_ci" not in text
    assert "even one too small for the location checks to flag" in text
    assert "A re-solve check also found" not in text
