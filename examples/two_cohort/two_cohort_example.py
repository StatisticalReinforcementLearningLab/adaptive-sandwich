"""
Reproduction script for the two-cohort workflow example in the lifejacket JSS article
(the second example of the "Synthetic example analyses" section).

The example is built so that the population target of a misspecified inferential model is
known exactly, so confidence-interval coverage can be checked against ground truth rather than
against a Monte Carlo average.

Design (every draw is independent):

* n subjects with X_i ~ Unif[-1, 1].
* Cohort 1, the first n1 = round(rho * n) subjects, takes part at decision time 1 only. Its
  actions are randomized with probability 1/2 (the initial policy), and its outcome
  R_i = X_i / 4 + U_i, with U_i ~ N(0, 1), does not depend on the action.
* After decision time 1 the algorithm fits least squares through the origin to cohort 1,
  beta_hat = sum X R / sum X^2, whose population target is beta* = 1/4. This is the single
  algorithm update.
* Cohort 2, the remaining n2 = n - n1 subjects, takes part at decision time 2 only, with
  A_i ~ Bernoulli(p(X_i)), p(x) = 1/2 + clip(beta_hat, -0.4, 0.4) x, and outcome
  Y_i = A_i (1 + X_i^2) + eps_i, eps_i ~ N(0, 1). The clip keeps p in [0.1, 0.9].
* The analysis fits a constant treatment effect with the action-centred estimating equation

      0 = sum over cohort 2 of (A_i - p_i) [Y_i - (A_i - p_i) theta].

  The model is misspecified (the true effect 1 + x^2 is not constant), and its population
  target under the policy with slope beta is

      theta*(beta) = (1/3 - 8 beta^2 / 15) / (1/4 - beta^2 / 3),

  so theta* = theta*(1/4) = 72/55 exactly. Because d theta*/d beta = -128/605 is not zero, the
  sampling error of beta_hat enters theta_hat at first order: the asymptotic variance of
  sqrt(n) (theta_hat - theta*) is v / (1 - rho) + 3 (128/605)^2 / rho, where v = 6.5004 is the
  variance per subject of cohort 2 with the policy held fixed, and the classical sandwich
  estimates only the first term.

Two data-collection regimes share that target:

* adaptive: cohort 2 is treated with the learned policy described above;
* oracle:   cohort 2 is treated with the fixed policy p(x) = 1/2 + x/4, which ignores beta_hat
            (a negative control: the adjusted and classical sandwiches must agree).

For a given replication both regimes use the same random numbers, so their comparison is
paired.

Subcommands (run from the repository root, e.g. ``uv run python examples/two_cohort/...``):

    exact      print the exact target and asymptotic variances (no simulation)
    single     simulate one deployment and analyze it with lifejacket (the paper's walkthrough)
    study      repeat deployments over a grid of (rho, n, regime), one CSV row per deployment;
               resumable and parallel. --backend closed_form swaps lifejacket for the
               independent closed-form implementation below, for fast exploration of large grids
    summarize  summarize a study's CSV into the quantities reported in the paper

See README.md in this folder for the commands that produce each result in the paper.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import io
import logging
import multiprocessing
import os
import pathlib
import pickle
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy import integrate, stats

from lifejacket.post_deployment_analysis import analyze_dataset

# --------------------------------------------------------------------------------------
# Design constants
# --------------------------------------------------------------------------------------

# The first-stage slope, and so the population target of the algorithm update.
BETA_STAR = 0.25
# The deployed slope is clipped to [-0.4, 0.4], which keeps p in [0.1, 0.9].
BETA_BOUND = 0.4
THETA_STAR = 72 / 55  # exact population target, the same for both regimes and every rho
DTHETA_DBETA = -128 / 605  # d theta*(beta) / d beta at beta = 1/4
REGIMES = ("adaptive", "oracle")
Z_975 = stats.norm.ppf(0.975)

COLUMN_NAMES = {
    "active_col_name": "in_study",
    "action_col_name": "action",
    "policy_num_col_name": "policy_num",
    "calendar_t_col_name": "calendar_t",
    "subject_id_col_name": "subject_id",
    "action_prob_col_name": "action1prob",
    "reward_col_name": "reward",
}


@dataclasses.dataclass(frozen=True)
class NoiseLevels:
    """Standard deviations of the stage-1 noise U and the stage-2 noise eps."""

    stage_one_sd: float = 1.0
    stage_two_sd: float = 1.0


UNIT_NOISE = NoiseLevels()


# --------------------------------------------------------------------------------------
# The functions lifejacket needs (the listings shown in the paper)
# --------------------------------------------------------------------------------------


def two_cohort_action_prob(beta, x, bound):
    """Learned policy: P(A = 1) = 1/2 + clip(beta, -bound, bound) * x."""
    return 0.5 + jnp.clip(beta[0], -bound, bound) * x


def two_cohort_oracle_action_prob(beta, x, slope):
    """Fixed policy 1/2 + slope * x. It ignores beta, so no adjustment is needed."""
    return 0.5 + slope * x


def two_cohort_update_estimating_function(beta, x, reward):
    """Least squares through the origin: phi(beta) = x (reward - x beta)."""
    return jnp.array([jnp.sum(x * (reward - x * beta[0]))])


def two_cohort_inference_estimating_function(
    theta, action, action1prob, reward, stage_two
):
    """Action-centred constant effect: psi(theta) = (A - p) (Y - (A - p) theta)."""
    centered_action = action - action1prob
    residual = reward - centered_action * theta[0]
    psi = stage_two * centered_action * residual
    return jnp.array([jnp.sum(psi)])


def two_cohort_estimate_theta(analysis_df):
    """Closed-form solution of the inference estimating equation over cohort 2."""
    active = analysis_df["in_study"] == 1
    stage_two = analysis_df["stage_two"] == 1
    rows = analysis_df[active & stage_two]
    action = rows["action"].to_numpy()
    action1prob = rows["action1prob"].to_numpy()
    reward = rows["reward"].to_numpy()
    centered_action = action - action1prob
    numerator = np.sum(centered_action * reward)
    denominator = np.sum(centered_action**2)
    return jnp.array([numerator / denominator])


# --------------------------------------------------------------------------------------
# Simulating one deployment
# --------------------------------------------------------------------------------------


@dataclasses.dataclass
class Deployment:
    """The raw data of one simulated deployment."""

    n: int
    rho: float
    regime: str
    seed: int
    x: np.ndarray
    cohort_one: np.ndarray  # boolean; cohort 2 is its complement
    # Each subject's one action (at time 1 for cohort 1, at time 2 for cohort 2).
    action: np.ndarray
    action_prob: np.ndarray
    reward: np.ndarray  # R for cohort 1, Y for cohort 2
    beta_hat: float

    @property
    def clipped(self) -> bool:
        return self.regime == "adaptive" and abs(self.beta_hat) >= BETA_BOUND


def simulate_deployment(
    n: int, rho: float, regime: str, seed: int, noise: NoiseLevels = UNIT_NOISE
) -> Deployment:
    """
    Simulate one two-cohort deployment.

    For a given seed the two regimes see the same covariates, noise and action uniforms, so
    they differ only through the policy that treats cohort 2.
    """
    if regime not in REGIMES:
        raise ValueError(f"regime must be one of {REGIMES}, not {regime!r}")
    n1 = int(round(rho * n))
    if not 1 <= n1 < n:
        raise ValueError(f"rho * n must leave both cohorts nonempty (n1={n1}, n={n})")

    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, size=n)
    noise_draws = rng.standard_normal(size=n)
    action_uniforms = rng.uniform(size=n)
    cohort_one = np.arange(n) < n1

    # Stage 1 (cohort 1): the initial policy p = 1/2; the outcome ignores the action.
    stage_one_reward = BETA_STAR * x + noise.stage_one_sd * noise_draws

    # The single algorithm update: least squares through the origin on cohort 1.
    x1, r1 = x[cohort_one], stage_one_reward[cohort_one]
    beta_hat = float(np.sum(x1 * r1) / np.sum(x1**2))

    # Stage 2 (cohort 2): the learned (adaptive) or fixed (oracle) policy.
    if regime == "adaptive":
        slope = float(np.clip(beta_hat, -BETA_BOUND, BETA_BOUND))
    else:
        slope = BETA_STAR
    action_prob = np.where(cohort_one, 0.5, 0.5 + slope * x)
    action = (action_uniforms < action_prob).astype(float)
    stage_two_reward = action * (1.0 + x**2) + noise.stage_two_sd * noise_draws
    reward = np.where(cohort_one, stage_one_reward, stage_two_reward)

    return Deployment(
        n=n,
        rho=rho,
        regime=regime,
        seed=seed,
        x=x,
        cohort_one=cohort_one,
        action=action,
        action_prob=action_prob,
        reward=reward,
        beta_hat=beta_hat,
    )


# --------------------------------------------------------------------------------------
# lifejacket's inputs, and the call
# --------------------------------------------------------------------------------------


@dataclasses.dataclass
class LifejacketInputs:
    analysis_df: pd.DataFrame
    action_prob_func: callable
    action_prob_func_args: dict
    alg_update_func_args: dict


def build_lifejacket_inputs(d: Deployment) -> LifejacketInputs:
    """
    The analysis DataFrame and the two argument dictionaries lifejacket takes.

    Every subject gets a row at both decision times; the row at the time a subject does not
    take part is inactive, with NaN in the policy, action, probability and outcome columns.
    """
    n = d.n
    subject_ids = np.arange(1, n + 1)
    cohort_two = ~d.cohort_one
    frames = []
    for t, active, policy_num, stage_two in [
        (1, d.cohort_one, 0.0, 0.0),
        (2, cohort_two, 1.0, 1.0),
    ]:
        frames.append(
            pd.DataFrame(
                {
                    "subject_id": subject_ids,
                    "calendar_t": np.full(n, t, dtype=np.int64),
                    "in_study": active.astype(np.int64),
                    "policy_num": np.where(active, policy_num, np.nan),
                    "action": np.where(active, d.action, np.nan),
                    "action1prob": np.where(active, d.action_prob, np.nan),
                    "reward": np.where(active, d.reward, np.nan),
                    "x": d.x,
                    "stage_two": np.full(n, stage_two),
                }
            )
        )
    analysis_df = (
        pd.concat(frames)
        .sort_values(["subject_id", "calendar_t"], kind="stable")
        .reset_index(drop=True)
    )

    # Action probability function arguments, keyed by decision time and then subject id, with
    # an empty tuple when the subject is not active. Time 1 uses the initial parameter 0 (so
    # p = 1/2); time 2 uses beta_hat. Under the oracle regime the third argument is the fixed
    # slope (0 for the initial policy, then 1/4) instead of the clipping bound.
    beta_by_time = {1: jnp.array([0.0]), 2: jnp.array([d.beta_hat])}
    if d.regime == "adaptive":
        action_prob_func = two_cohort_action_prob
        third_arg_by_time = {1: BETA_BOUND, 2: BETA_BOUND}
    else:
        action_prob_func = two_cohort_oracle_action_prob
        third_arg_by_time = {1: 0.0, 2: BETA_STAR}
    active_by_time = {1: d.cohort_one, 2: cohort_two}
    x = d.x.tolist()
    action_prob_func_args = {
        t: {
            int(sid): (beta_by_time[t], x[i], third_arg_by_time[t])
            if active_by_time[t][i]
            else ()
            for i, sid in enumerate(subject_ids)
        }
        for t in (1, 2)
    }

    # Algorithm update arguments, keyed by the policy number the update produced (1) and then
    # subject id; empty for cohort 2, whose data the update never saw.
    reward = d.reward.tolist()
    alg_update_func_args = {
        1: {
            int(sid): (beta_by_time[2], x[i], reward[i]) if d.cohort_one[i] else ()
            for i, sid in enumerate(subject_ids)
        }
    }
    return LifejacketInputs(
        analysis_df, action_prob_func, action_prob_func_args, alg_update_func_args
    )


def analyze_with_lifejacket(
    inputs: LifejacketInputs, output_dir: str | os.PathLike, run_diagnostics: bool
) -> dict:
    """Run lifejacket on one deployment: the call shown in the paper."""
    return analyze_dataset(
        output_dir=output_dir,
        analysis_df=inputs.analysis_df,
        action_prob_func=inputs.action_prob_func,
        action_prob_func_args=inputs.action_prob_func_args,
        action_prob_func_args_beta_index=0,
        alg_update_func=two_cohort_update_estimating_function,
        alg_update_func_type="estimating",
        alg_update_func_args=inputs.alg_update_func_args,
        alg_update_func_args_beta_index=0,
        alg_update_func_args_action_prob_index=-1,
        alg_update_func_args_action_prob_times_index=-1,
        alg_update_func_args_previous_betas_index=-1,
        inference_func=two_cohort_inference_estimating_function,
        inference_func_type="estimating",
        inference_func_args_theta_index=0,
        theta_calculation_func=two_cohort_estimate_theta,
        **COLUMN_NAMES,
        suppress_interactive_data_checks=True,
        suppress_all_data_checks=False,
        form_adjusted_meat_adjustments_explicitly=False,
        run_diagnostics=run_diagnostics,
    )


# --------------------------------------------------------------------------------------
# An independent closed-form implementation, used to check lifejacket's output
# --------------------------------------------------------------------------------------


def closed_form_sandwiches(d: Deployment) -> dict:
    """
    The estimates lifejacket computes, written out by hand for this design.

    With a single update, and each subject contributing to exactly one block of the stacked
    estimating functions, the theta block of the adjusted sandwich is

        Var_adj = Var_cl + (B_tb / B_tt)^2 * Var_hat(beta_hat),

    where Var_cl is the classical sandwich, Var_hat(beta_hat) the sandwich for beta_hat, B_tt
    the inference bread and B_tb the coupling entry of the joint bread. B_tb averages the
    beta-derivative of the importance-weighted inference estimating function, which reaches
    beta through both the weight and the action centring. Breads average over all n subjects,
    as lifejacket's do (the ratio B_tb / B_tt does not depend on that choice).
    """
    one, two = d.cohort_one, ~d.cohort_one
    x1, r1 = d.x[one], d.reward[one]
    beta_hat = np.sum(x1 * r1) / np.sum(x1**2)
    var_beta_hat = np.sum((x1 * (r1 - x1 * beta_hat)) ** 2) / np.sum(x1**2) ** 2

    x2, a2, p2, y2 = d.x[two], d.action[two], d.action_prob[two], d.reward[two]
    centered = a2 - p2
    theta_hat = np.sum(centered * y2) / np.sum(centered**2)
    psi = centered * (y2 - centered * theta_hat)
    var_classical = np.sum(psi**2) / np.sum(centered**2) ** 2

    # Derivative of the deployed slope in beta: 1 inside the clip, 0 beyond it, and 0 for the
    # oracle policy, which ignores beta.
    dslope = float(d.regime == "adaptive" and abs(beta_hat) < BETA_BOUND)
    prob_of_taken_action = np.where(a2 == 1, p2, 1 - p2)
    dweight = dslope * (2 * a2 - 1) * x2 / prob_of_taken_action
    dpsi = -dslope * x2 * (y2 - 2 * centered * theta_hat)
    bread_theta_beta = np.sum(dweight * psi + dpsi) / d.n
    bread_theta_theta = -np.sum(centered**2) / d.n
    var_adjusted = (
        var_classical + (bread_theta_beta / bread_theta_theta) ** 2 * var_beta_hat
    )
    return {
        "theta_hat": theta_hat,
        "var_classical": var_classical,
        "var_adjusted": var_adjusted,
        "bread_theta_beta": bread_theta_beta,
        "bread_theta_theta": bread_theta_theta,
        "var_beta_hat": var_beta_hat,
    }


# --------------------------------------------------------------------------------------
# Exact asymptotic quantities
# --------------------------------------------------------------------------------------


def theta_star_of_beta(beta: float) -> float:
    """Population target of the constant-effect model under the policy with slope beta."""
    return (1 / 3 - 8 * beta**2 / 15) / (1 / 4 - beta**2 / 3)


def per_subject_classical_variance(noise: NoiseLevels = UNIT_NOISE) -> float:
    """
    E[psi^2] / E[(A - p)^2]^2 at beta* and theta*, by numerical integration over x.

    The asymptotic variance of sqrt(n2) (theta_hat - theta*) when the policy is held fixed;
    for unit noise it equals 83276304 / 12810875 = 6.5004...
    """

    def conditional_psi_squared(x):
        p = 0.5 + BETA_STAR * x
        tau = 1 + x**2
        total = 0.0
        for action, prob in ((1.0, p), (0.0, 1 - p)):
            centered = action - p
            mean_part = centered * (action * tau - centered * THETA_STAR)
            total += prob * (mean_part**2 + centered**2 * noise.stage_two_sd**2)
        return total

    e_psi_sq = integrate.quad(lambda x: conditional_psi_squared(x) / 2, -1, 1)[0]
    e_centered_sq = 1 / 4 - BETA_STAR**2 / 3
    return e_psi_sq / e_centered_sq**2


def asymptotic_summary(rho: float, noise: NoiseLevels = UNIT_NOISE) -> dict:
    """
    Asymptotic variances of sqrt(n) (theta_hat - theta*), with n the total number of subjects.

    v_ordinary is what the classical sandwich estimates. v_policy is the extra variance from
    estimating the policy, sigma_U^2 / E[X^2] * (d theta*/d beta)^2 / rho, because
    sqrt(n1) (beta_hat - beta*) -> N(0, sigma_U^2 / E[X^2]) with E[X^2] = 1/3, and the two
    cohorts are independent.
    """
    v_ordinary = per_subject_classical_variance(noise) / (1 - rho)
    v_policy = 3 * noise.stage_one_sd**2 * DTHETA_DBETA**2 / rho
    ratio = v_ordinary / (v_ordinary + v_policy)
    return {
        "v_ordinary": v_ordinary,
        "v_policy": v_policy,
        "v_adaptive": v_ordinary + v_policy,
        "classical_coverage": 2 * stats.norm.cdf(Z_975 * np.sqrt(ratio)) - 1,
    }


def clip_probability(n: int, rho: float, noise: NoiseLevels = UNIT_NOISE) -> float:
    """Normal approximation to P(|beta_hat| >= BETA_BOUND)."""
    sd = noise.stage_one_sd * np.sqrt(3 / (rho * n))
    return stats.norm.sf((BETA_BOUND - BETA_STAR) / sd) + stats.norm.cdf(
        (-BETA_BOUND - BETA_STAR) / sd
    )


# --------------------------------------------------------------------------------------
# Subcommands
# --------------------------------------------------------------------------------------


def run_exact(args) -> None:
    noise = NoiseLevels(args.stage_one_sd, args.stage_two_sd)
    step = 1e-6
    numeric_slope = (
        theta_star_of_beta(BETA_STAR + step) - theta_star_of_beta(BETA_STAR - step)
    ) / (2 * step)
    numeric_curvature = (
        theta_star_of_beta(BETA_STAR + 1e-4)
        - 2 * theta_star_of_beta(BETA_STAR)
        + theta_star_of_beta(BETA_STAR - 1e-4)
    ) / 1e-8
    print(
        f"theta* = 72/55 = {THETA_STAR:.6f} (formula: {theta_star_of_beta(0.25):.6f})"
    )
    print(
        f"d theta*/d beta = -128/605 = {DTHETA_DBETA:.6f} (numeric: {numeric_slope:.6f})"
    )
    print(
        f"d^2 theta*/d beta^2 = {numeric_curvature:.4f}, so theta_hat has a bias of about "
        f"(1/2) theta*'' Var(beta_hat) = {1.5 * numeric_curvature:.3f} sigma_U^2 / (rho n)"
    )
    print(
        "per-subject classical variance at beta* (unit noise: 83276304/12810875 = "
        f"{83276304 / 12810875:.6f}): {per_subject_classical_variance(noise):.6f}"
    )
    print(
        "\n  rho  V_ordinary  V_policy  V_adaptive  classical coverage  "
        "P(clip) at n = " + ", ".join(f"{n:,}" for n in args.ns)
    )
    for rho in args.rhos:
        s = asymptotic_summary(rho, noise)
        clips = ", ".join(f"{clip_probability(n, rho, noise):.4f}" for n in args.ns)
        print(
            f"  {rho:4.2f} {s['v_ordinary']:10.4f} {s['v_policy']:9.4f} "
            f"{s['v_adaptive']:11.4f} {s['classical_coverage']:19.4f}  {clips}"
        )


def run_single(args) -> None:
    noise = NoiseLevels(args.stage_one_sd, args.stage_two_sd)
    output_dir = pathlib.Path(args.output_dir) / f"single_{args.regime}"
    output_dir.mkdir(parents=True, exist_ok=True)
    deployment = simulate_deployment(args.n, args.rho, args.regime, args.seed, noise)
    inputs = build_lifejacket_inputs(deployment)
    n1 = int(deployment.cohort_one.sum())
    print(
        f"Simulated one deployment: n = {args.n} (rho = {args.rho}, so {n1} subjects in "
        f"cohort 1), regime = {args.regime}, seed = {args.seed}; "
        f"beta_hat = {deployment.beta_hat:.4f}"
    )
    # The excerpts shown in the paper: the first subject of each cohort.
    df = inputs.analysis_df
    # Narrow enough to fit the page: pandas wraps the columns into two blocks.
    with pd.option_context(
        "display.width", 76, "display.max_columns", 20, "display.precision", 3
    ):
        print(f'\n>>> analysis_df[analysis_df["subject_id"].isin([1, {n1 + 1}])]')
        print(df[df["subject_id"].isin([1, n1 + 1])])
    for name, key, sid in [
        ("action_prob_func_args", 1, 1),
        ("action_prob_func_args", 2, 1),
        ("action_prob_func_args", 2, n1 + 1),
        ("alg_update_func_args", 1, 1),
        ("alg_update_func_args", 1, n1 + 1),
    ]:
        print(f">>> {name}[{key}][{sid}]")
        print(getattr(inputs, name)[key][sid])

    tic = time.perf_counter()
    result = analyze_with_lifejacket(inputs, output_dir, run_diagnostics=True)
    elapsed = time.perf_counter() - tic

    with open(output_dir / "debug_pieces.pkl", "rb") as f:
        joint_bread = np.asarray(pickle.load(f)["joint_bread_matrix"])
    print("\n>>> joint bread (rows: phi, psi; columns: beta, theta)")
    print(joint_bread)
    print(
        "estimated d theta*/d beta = -B[1,0] / B[1,1] = "
        f"{-joint_bread[1, 0] / joint_bread[1, 1]:.4f} (exact {DTHETA_DBETA:.4f})"
    )

    check = closed_form_sandwiches(deployment)
    theta_hat = float(np.asarray(result["theta_est"])[0])
    print(f"\nlifejacket ran in {elapsed:.1f} s.")
    print(f"theta_hat = {theta_hat:.5f} (closed form {check['theta_hat']:.5f})")
    for label, key in [("adjusted", "adjusted"), ("classical", "classical")]:
        var = float(np.asarray(result[f"{key}_sandwich_var_estimate"])[0, 0])
        se = np.sqrt(var)
        print(
            f"{label:9s} variance {var:.6g} (closed form {check['var_' + key]:.6g}); "
            f"SE {se:.5f}; 95% CI [{theta_hat - Z_975 * se:.4f}, "
            f"{theta_hat + Z_975 * se:.4f}]"
        )
    s = asymptotic_summary(args.rho, noise)
    print(
        f"asymptotic SD of theta_hat: {np.sqrt(s['v_adaptive'] / args.n):.5f} "
        f"(with the policy held fixed: {np.sqrt(s['v_ordinary'] / args.n):.5f}); "
        f"theta* = {THETA_STAR:.5f}"
    )


def replication_seed(base_seed: int, rho: float, n: int, rep: int) -> int:
    """One seed per (rho, n, rep), shared by both regimes so that they are paired."""
    sequence = np.random.SeedSequence([base_seed, int(round(rho * 1000)), n, rep])
    return int(sequence.generate_state(1)[0])


def _study_rows(task: tuple) -> list[dict]:
    """Simulate and analyze a batch of deployments; runs in a worker process."""
    n, rho, regime, reps, base_seed, noise, backend, run_diagnostics = task
    logging.getLogger("lifejacket").setLevel(logging.WARNING)
    rows = []
    for rep in reps:
        seed = replication_seed(base_seed, rho, n, rep)
        deployment = simulate_deployment(n, rho, regime, seed, noise)
        check = closed_form_sandwiches(deployment)
        row = {
            "n": n,
            "rho": rho,
            "regime": regime,
            "rep": rep,
            "seed": seed,
            "beta_hat": deployment.beta_hat,
            "clipped": int(deployment.clipped),
        }
        tic = time.perf_counter()
        if backend == "lifejacket":
            inputs = build_lifejacket_inputs(deployment)
            with (
                tempfile.TemporaryDirectory() as tmp,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                result = analyze_with_lifejacket(inputs, tmp, run_diagnostics)
                with open(pathlib.Path(tmp) / "debug_pieces.pkl", "rb") as f:
                    joint_bread = np.asarray(pickle.load(f)["joint_bread_matrix"])
            row.update(
                theta_hat=float(np.asarray(result["theta_est"])[0]),
                var_adjusted=float(
                    np.asarray(result["adjusted_sandwich_var_estimate"])[0, 0]
                ),
                var_classical=float(
                    np.asarray(result["classical_sandwich_var_estimate"])[0, 0]
                ),
                bread_theta_beta=float(joint_bread[1, 0]),
                bread_theta_theta=float(joint_bread[1, 1]),
            )
            if run_diagnostics:
                row["diagnostics_flagged"] = int(
                    bool(result.get("diagnostics_flagged"))
                )
                row["diagnostic_verdict"] = str(result.get("diagnostic_verdict", ""))
        else:
            row.update(
                {
                    k: check[k]
                    for k in (
                        "theta_hat",
                        "var_adjusted",
                        "var_classical",
                        "bread_theta_beta",
                        "bread_theta_theta",
                    )
                }
            )
        row.update(
            closed_form_var_adjusted=check["var_adjusted"],
            closed_form_var_classical=check["var_classical"],
            seconds=time.perf_counter() - tic,
        )
        rows.append(row)
    return rows


def run_study(args) -> None:
    noise = NoiseLevels(args.stage_one_sd, args.stage_two_sd)
    results_path = pathlib.Path(args.results)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if results_path.exists():
        previous = pd.read_csv(results_path, usecols=["n", "rho", "regime", "rep"])
        done = set(
            zip(
                previous["n"],
                previous["rho"].round(6),
                previous["regime"],
                previous["rep"],
                strict=True,
            )
        )
    chunk = args.chunk or (1 if args.backend == "lifejacket" else 500)
    tasks, num_deployments = [], 0
    for rho in args.rhos:
        for n in args.ns:
            for regime in args.regimes:
                todo = [
                    rep
                    for rep in range(args.reps)
                    if (n, round(rho, 6), regime, rep) not in done
                ]
                num_deployments += len(todo)
                for start in range(0, len(todo), chunk):
                    tasks.append(
                        (
                            n,
                            rho,
                            regime,
                            todo[start : start + chunk],
                            args.seed,
                            noise,
                            args.backend,
                            args.diagnostics,
                        )
                    )
    # Largest deployments first, so that the slowest tasks do not straggle at the end.
    tasks.sort(key=lambda task: -task[0])
    print(
        f"{num_deployments} deployments to run with the {args.backend} backend "
        f"({len(done)} already in {results_path})."
    )
    if not tasks:
        return

    # One thread per worker process: the workers already use every core between them.
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    os.environ.setdefault(
        "XLA_FLAGS",
        "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
    )
    write_header = not results_path.exists()
    tic = time.perf_counter()
    finished = 0
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:
        futures = [pool.submit(_study_rows, task) for task in tasks]
        for future in as_completed(futures):
            rows = future.result()
            pd.DataFrame(rows).to_csv(
                results_path, mode="a", header=write_header, index=False
            )
            write_header = False
            before, finished = finished, finished + len(rows)
            if finished // args.progress_every > before // args.progress_every or (
                finished == num_deployments
            ):
                rate = finished / (time.perf_counter() - tic)
                print(
                    f"  {finished}/{num_deployments} deployments ({rate:.2f}/s; about "
                    f"{(num_deployments - finished) / rate / 60:.0f} min left)",
                    flush=True,
                )


def summarize_cell(cell: pd.DataFrame, n: int, rho: float, noise: NoiseLevels) -> dict:
    reps = len(cell)
    error = cell["theta_hat"] - THETA_STAR
    se_adj = np.sqrt(cell["var_adjusted"])
    se_cl = np.sqrt(cell["var_classical"])
    asymptotic = asymptotic_summary(rho, noise)
    t_adj, t_cl = error / se_adj, error / se_cl
    covered_adj, covered_cl = np.abs(t_adj) <= Z_975, np.abs(t_cl) <= Z_975
    return {
        "reps": reps,
        "bias": error.mean(),
        "bias_mcse": error.std(ddof=1) / np.sqrt(reps),
        "sd": cell["theta_hat"].std(ddof=1),
        "asy_sd": np.sqrt(asymptotic["v_adaptive"] / n)
        if cell["regime"].iloc[0] == "adaptive"
        else np.sqrt(asymptotic["v_ordinary"] / n),
        "se_adj": np.sqrt(cell["var_adjusted"].mean()),
        "se_cl": np.sqrt(cell["var_classical"].mean()),
        "cov_adj": covered_adj.mean(),
        "cov_cl": covered_cl.mean(),
        "cov_mcse": np.sqrt(covered_adj.mean() * (1 - covered_adj.mean()) / reps),
        "asy_cov_cl": asymptotic["classical_coverage"]
        if cell["regime"].iloc[0] == "adaptive"
        else 1 - 2 * stats.norm.sf(Z_975),
        "only_adj_covers": (covered_adj & ~covered_cl).mean(),
        "width_adj": (2 * Z_975 * se_adj).mean(),
        "width_cl": (2 * Z_975 * se_cl).mean(),
        "sd_t_adj": t_adj.std(ddof=1),
        "sd_t_cl": t_cl.std(ddof=1),
        "clip_rate": cell["clipped"].mean(),
        "median_dtheta_dbeta": np.median(
            -cell["bread_theta_beta"] / cell["bread_theta_theta"]
        ),
        "max_rel_diff_closed_form": np.max(
            np.abs(cell["var_adjusted"] / cell["closed_form_var_adjusted"] - 1)
        ),
        "median_seconds": cell["seconds"].median(),
    }


def run_summarize(args) -> None:
    noise = NoiseLevels(args.stage_one_sd, args.stage_two_sd)
    results = pd.read_csv(args.results)
    rows = [
        {"regime": regime, "rho": rho, "n": n, **summarize_cell(cell, n, rho, noise)}
        for (regime, rho, n), cell in results.groupby(["regime", "rho", "n"])
    ]
    summary = pd.DataFrame(rows).sort_values(["regime", "rho", "n"])
    with pd.option_context("display.width", 300, "display.max_columns", 40):
        print(summary.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    if args.latex:
        print(
            "\n% regime & rho & n & coverage (adjusted / classical) "
            "& asymptotic classical coverage & SE / SD (adjusted / classical) & clipped"
        )
        for _, r in summary.iterrows():
            print(
                f"{r['regime']} & {r['rho']:.2f} & {int(r['n']):,} & "
                f"{100 * r['cov_adj']:.1f} & {100 * r['cov_cl']:.1f} & "
                f"{100 * r['asy_cov_cl']:.1f} & "
                f"{r['se_adj'] / r['sd']:.2f} & {r['se_cl'] / r['sd']:.2f} & "
                f"{100 * r['clip_rate']:.1f} \\\\"
            )


def _comma_separated(cast):
    def parse(value: str):
        return [cast(v) for v in value.split(",") if v.strip()]

    return parse


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--stage_one_sd", type=float, default=1.0, help="SD of the stage-1 noise U"
    )
    parser.add_argument(
        "--stage_two_sd", type=float, default=1.0, help="SD of the stage-2 noise eps"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    exact = sub.add_parser("exact", help="print exact asymptotic quantities")
    exact.add_argument("--rhos", type=_comma_separated(float), default=[0.1, 0.25, 0.5])
    exact.add_argument(
        "--ns", type=_comma_separated(int), default=[1000, 5000, 10000, 50000]
    )
    exact.set_defaults(func=run_exact)

    single = sub.add_parser("single", help="analyze one simulated deployment")
    single.add_argument("--n", type=int, default=5000)
    single.add_argument("--rho", type=float, default=0.1)
    single.add_argument("--regime", choices=REGIMES, default="adaptive")
    single.add_argument("--seed", type=int, default=2026)
    single.add_argument("--output_dir", default="examples/two_cohort/output")
    single.set_defaults(func=run_single)

    study = sub.add_parser("study", help="repeat deployments over a grid")
    study.add_argument("--rhos", type=_comma_separated(float), default=[0.1, 0.25, 0.5])
    study.add_argument("--ns", type=_comma_separated(int), default=[5000])
    study.add_argument("--regimes", type=_comma_separated(str), default=list(REGIMES))
    study.add_argument("--reps", type=int, default=1000)
    study.add_argument("--seed", type=int, default=20261218)
    study.add_argument(
        "--backend", choices=("lifejacket", "closed_form"), default="lifejacket"
    )
    study.add_argument(
        "--chunk",
        type=int,
        default=0,
        help="deployments per task (default: 1 with lifejacket, 500 in closed form)",
    )
    study.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    study.add_argument(
        "--diagnostics",
        action="store_true",
        help="also run lifejacket's diagnostic suite (about twice the time)",
    )
    study.add_argument("--progress_every", type=int, default=100)
    study.add_argument("--results", default="examples/two_cohort/output/study.csv")
    study.set_defaults(func=run_study)

    summarize = sub.add_parser("summarize", help="summarize a study's results")
    summarize.add_argument("--results", default="examples/two_cohort/output/study.csv")
    summarize.add_argument("--latex", action="store_true")
    summarize.set_defaults(func=run_summarize)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
