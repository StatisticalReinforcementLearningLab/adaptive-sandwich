import os
import pickle

import numpy as np
import pandas as pd


def get_abs_path(code_path, relative_path):
    return os.path.abspath(os.path.join(os.path.dirname(code_path), relative_path))


def assert_real_run_output_as_expected(test_file_path, relative_path_to_output_dir):
    # Load the observed and expected pickle files
    with (
        open(
            get_abs_path(
                test_file_path,
                f"{relative_path_to_output_dir}/study_df.pkl",
            ),
            "rb",
        ) as observed_analysis_df_pickle,
        open(
            get_abs_path(
                test_file_path,
                f"{relative_path_to_output_dir}/analysis.pkl",
            ),
            "rb",
        ) as observed_analysis_pickle,
        open(
            get_abs_path(
                test_file_path,
                f"{relative_path_to_output_dir}/debug_pieces.pkl",
            ),
            "rb",
        ) as observed_debug_pieces_pickle,
        open(
            get_abs_path(test_file_path, "expected_study_df.pkl"),
            "rb",
        ) as expected_analysis_df_pickle,
        open(
            get_abs_path(test_file_path, "expected_analysis.pkl"),
            "rb",
        ) as expected_analysis_pickle,
        open(
            get_abs_path(test_file_path, "expected_debug_pieces.pkl"),
            "rb",
        ) as expected_debug_pieces_pickle,
    ):
        observed_study_df = pickle.load(observed_analysis_df_pickle)
        observed_analysis_dict = pickle.load(observed_analysis_pickle)
        observed_debug_pieces_dict = pickle.load(observed_debug_pieces_pickle)

        # The expected df is generated from a time when these were set as Int64.
        # I don't remember why we had to change to float64; I believe it was
        # necessary on the analysis side.
        expected_study_df = pickle.load(expected_analysis_df_pickle).astype(
            {"policy_num": "float64", "action": "float64"}
        )
        expected_analysis_dict = pickle.load(expected_analysis_pickle)
        expected_debug_pieces_dict = pickle.load(expected_debug_pieces_pickle)

        # Each check below is run independently and its failure collected rather
        # than raised immediately: these checks have repeatedly turned out to fail
        # one at a time in CI (ubuntu-latest) on cross-platform float32
        # reassociation noise not reproducible locally (macOS) -- with a bare
        # sequence of asserts, fixing the first failure just exposes the next one,
        # costing a full CI round-trip per check. Collecting every failure and
        # raising them together means one CI run surfaces the complete picture.
        failures = []

        def _check(name, check_fn):
            try:
                check_fn()
            except AssertionError as e:
                failures.append(f"[{name}] {e}")

        ### Check base study dataframes equal. This is important so that
        # we are even in the game, trying to produce the right inference results.
        _check(
            "study_df",
            lambda: pd.testing.assert_frame_equal(observed_study_df, expected_study_df),
        )

        # A note on the tolerances below.  These results are computed in float32, and
        # their last few bits depend on the CPU model the run lands on, which is why CI
        # and a Mac disagree: one commit gives byte-identical output on two runners
        # with the same CPU model and slightly different output on another model,
        # whatever the OS image.  (Measured on GitHub's EPYC 7763, EPYC 9V74, EPYC 9V45
        # and Xeon 6975P-C runners and an Apple silicon Mac.)  That rounding error
        # scales with the array an entry belongs to, not with the entry itself, so a
        # relative tolerance alone asks more of a near-zero entry than float32 can
        # deliver, and raising it until that entry passes loosens every other entry
        # with it.  Hence a relative tolerance paired with an absolute one sized to
        # each array.

        # Check that we have the same theta estimate in both cases.
        _check(
            "theta_est",
            lambda: np.testing.assert_allclose(
                observed_analysis_dict["theta_est"],
                expected_analysis_dict["theta_est"],
                # theta_est is O(1) (largest component about 0.66), so atol=1e-6
                # allows every component about what rtol allows the largest one.
                # The component that fails rtol=1e-6 on its own is 0.002, and is
                # 5.8e-9 from its stored value; the largest difference in any
                # component, on any of those CPUs, is 1.2e-8.
                rtol=1e-6,
                atol=1e-6,
            ),
        )

        # Too hard to go back in time and add expected values for all the keys here,
        # but we can at least check the keys are present in the observed dict now,
        # and then still compare the most important ones to observed.
        expected_debug_keys = [
            "theta_est",
            "adjusted_sandwich_var_estimate",
            "classical_sandwich_var_estimate",
            "joint_bread_matrix",
            "joint_meat_matrix",
            "classical_bread_matrix",
            "classical_meat_matrix",
            "all_estimating_function_stacks",
            "joint_bread_condition_number",
            "max_eigenvalue_joint_sandwich",
            "all_eigenvalues_joint_sandwich",
            "max_to_median_ratio_joint_sandwich",
            "max_eigenvalue_theta_only_adjusted_sandwich",
            "all_eigenvalues_theta_only_adjusted_sandwich",
            "max_to_median_ratio_theta_only_adjusted_sandwich",
            "all_post_update_betas",
            "per_subject_adjusted_meat_adjustments",
        ]
        observed_keys = list(observed_debug_pieces_dict.keys())

        def _check_debug_keys():
            assert observed_keys == expected_debug_keys, (
                f"The observed debug pieces dict does not have the expected keys: {observed_keys} vs. {expected_debug_keys}"
            )

        _check("debug_keys", _check_debug_keys)

        ### Check joint meat and bread, uniting RL and inference
        _check(
            "joint_meat_matrix",
            lambda: np.testing.assert_allclose(
                observed_debug_pieces_dict["joint_meat_matrix"],
                expected_debug_pieces_dict["joint_meat_matrix"],
                # The meat's entries run from about 2e-4 to 27, and a near-zero
                # entry is an average of products on the diagonal's scale that
                # nearly cancel, so its rounding error is on that scale too.  On
                # those CPUs no entry M_ij is further from its stored value than
                # 9.3e-7 * sqrt(M_ii * M_jj), about 8 float32 epsilons.  atol=1e-4
                # allows nine to ten times that at every entry of every stored
                # matrix (2e-5 would allow about twice), and it outweighs rtol
                # only where |M_ij| < 0.1.
                #
                # The entry behind the largest relative difference seen in CI
                # (0.0024, which rtol=1e-3 fails on its own) is the smallest in
                # its matrix: -2.0e-4, between diagonal entries of 5.0 and 18.5,
                # and 4.9e-7 from its stored value.
                rtol=1e-3,
                atol=1e-4,
            ),
        )
        _check(
            "joint_bread_matrix",
            lambda: np.testing.assert_allclose(
                observed_debug_pieces_dict["joint_bread_matrix"],
                # This is confusing, but we flipped terminology on bread vs
                # bread inverse at some point.
                expected_debug_pieces_dict["joint_bread_inverse_matrix"],
                # The bread's largest entries are about 20, where float32 values
                # are 1.9e-6 apart.  On those CPUs the worst of them is up to 5
                # of those spacings (9.5e-6) from its stored value, and the CPUs
                # differ from each other by as much; atol=1e-5 allowed 6.
                # atol=1e-4 is about ten times the largest difference.
                atol=1e-4,
            ),
        )

        ### Check final results
        _check(
            "adjusted_sandwich_var_estimate",
            lambda: np.testing.assert_allclose(
                observed_analysis_dict["adjusted_sandwich_var_estimate"],
                # Note we removed the adaptive sandwich terminology at some point
                expected_analysis_dict["adaptive_sandwich_var_estimate"],
                atol=1e-8,
            ),
        )
        _check(
            "classical_sandwich_var_estimate",
            lambda: np.testing.assert_allclose(
                observed_analysis_dict["classical_sandwich_var_estimate"],
                expected_analysis_dict["classical_sandwich_var_estimate"],
                atol=1e-8,
            ),
        )

        if failures:
            raise AssertionError(
                f"{len(failures)} check(s) failed:\n\n" + "\n\n".join(failures)
            )


def finite_difference_gradient(func, param, h=1e-5):
    """
    Compute the finite difference approximation of the gradient of a function.

    Parameters:
    func (callable): The function for which the gradient is to be approximated.
                     It should take a single argument which is a numpy array.
    param (numpy.ndarray): The point at which the gradient is to be approximated.
    h (float, optional): The step size for the finite difference approximation.
                         Default is 1e-5.

    Returns:
    numpy.ndarray: The approximated gradient of the function at the given point.
    """
    grad_approx = np.zeros_like(param)
    for i in range(len(param)):
        param_plus = param.copy()
        param_minus = param.copy()
        param_plus[i] += h
        param_minus[i] -= h
        grad_approx[i] = (func(param_plus) - func(param_minus)) / (2 * h)
    return grad_approx


def finite_difference_jacobian(f, x, h=None):
    """
    Computes the Jacobian matrix of a vector-valued function f at x using central differences.

    Parameters:
    f  : function R^n -> R^m
    x  : numpy array (point where Jacobian is computed)
    h  : finite difference step size

    Returns:
    J  : Jacobian matrix (m x n)
    """
    if h is None:
        h = np.linalg.norm(x) * 1.66e-2
    n = len(x)
    m = len(f(x))
    J = np.zeros((m, n))
    identity = np.eye(n)  # Identity matrix to get unit vectors

    for i in range(n):
        # This handles the cases in which x is a row OR column vector
        perturbation = h * identity[i].reshape(x.shape)
        J[:, i] = (f(x + perturbation) - f(x - perturbation)) / (2 * h)
    return J


def finite_difference_hessian(f, x, h=None):
    """
    Computes the Hessian matrix of f at x using central differences.

    Parameters:
    f  : function R^n -> R
    x  : numpy array (point where Hessian is computed)
    h  : finite difference step size

    Returns:
    H  : Hessian matrix (n x n)
    """

    if h is None:
        h = np.linalg.norm(x) * 1.66e-2
    n = len(x)
    H = np.zeros((n, n))
    identity = np.eye(n)  # Identity matrix to get unit vectors

    # Handles the cases where x is a row OR column vector
    for i in range(n):
        perturbation_i = h * identity[i].reshape(x.shape)
        for j in range(i, n):  # Compute only upper triangle, exploit symmetry
            perturbation_j = h * identity[j].reshape(x.shape)
            if i == j:
                # Second derivative wrt x_i^2
                H[i, i] = (
                    f(x + perturbation_i) - 2 * f(x) + f(x - perturbation_i)
                ) / h**2
            else:
                # Mixed derivative wrt x_i, x_j
                H[i, j] = H[j, i] = (
                    f(x + perturbation_i + perturbation_j)
                    - f(x + perturbation_i - perturbation_j)
                    - f(x - perturbation_i + perturbation_j)
                    + f(x - perturbation_i - perturbation_j)
                ) / (4 * h**2)

    return H


def finite_difference_mixed_derivative(f, x, y, h=1e-5):
    """
    Computes the mixed derivative matrix of f at (x, y) using central differences.

    Parameters:
    f  : function R^n x R^m -> R
    x  : numpy array (first vector input)
    y  : numpy array (second vector input)
    h  : finite difference step size

    Returns:
    H  : Mixed derivative matrix (n x m)
    """
    n = len(x)
    m = len(y)
    D = np.zeros((n, m))
    I_x = np.eye(n)  # Identity matrix for x
    I_y = np.eye(m)  # Identity matrix for y

    # Handles the cases where x is a row OR column vector
    for i in range(n):
        perturbation_i = h * I_x[i].reshape(x.shape)
        for j in range(m):
            perturbation_j = h * I_y[j].reshape(y.shape)
            D[i, j] = (
                f(x + perturbation_i, y + perturbation_j)
                - f(x + perturbation_i, y - perturbation_j)
                - f(x - perturbation_i, y + perturbation_j)
                + f(x - perturbation_i, y - perturbation_j)
            ) / (4 * h**2)

    return D
