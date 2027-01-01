"""
The SE-ratio gate shared by check_multiplier_bootstrap and check_exact_nonlinear_perturbations:
the reading it judges (_se_ratio_readings), its limits (_se_ratio_limits), its decision
(_evaluate_se_ratio_gate), and how the two checks and the verdict route what it finds.

The reading is the standard deviation of the re-solved draws over the reported SE with the
sampling error of the draws themselves divided out. The gate it replaced judged the ratio as
drawn, against a simulated range wide enough to hold that sampling error, which an exactly
linear run leaves by chance at a fixed rate -- so a share of good runs was flagged by design,
and a real excess of the same size was often missed.

Sections 1-3 are exact properties on hand-built ensembles. Section 4 measures RATES: over many
independent ensembles, how often the gate is quiet when the draws are linear or nearly so, and
how often it fires when they spread enough to cost coverage, next to the same rates for the
range it replaced. Sections 5 and 6 run the real checks and the verdict.
"""

import dataclasses
import math

import jax.numpy as jnp
import numpy as np
import pytest
import scipy.optimize

from lifejacket import diagnostics as d
from lifejacket.constants import CheckStatuses, DiagnosticVerdicts, VerdictBases

CONFIG = d.DiagnosticConfig()
CONSERVATIVE_LIMIT, WARN_LIMIT, FAIL_LIMIT = d._se_ratio_limits(CONFIG)


def _pattern(num_directions, paired=True):
    """The (sign, direction) rows of a fully converged ensemble, in the checks' order."""
    signs = (1.0, -1.0) if paired else (1.0,)
    return [(sign, direction) for sign in signs for direction in range(num_directions)]


def _standard_normal_draws(num_directions, seed, paired=True):
    """Linearized draws in SE units: N(0, 1), each with its mirror image when paired."""
    half = np.random.default_rng(seed).standard_normal(num_directions)
    return np.concatenate([half, -half]) if paired else half


def _read(linear, resolved, pattern, *, exact_sd=1.0, se=1.0, seed=0, config=CONFIG):
    """_se_ratio_readings for one target, "t", as {reading: value}."""
    readings = d._se_ratio_readings(
        np.asarray(linear, dtype=float)[:, None],
        np.asarray(resolved, dtype=float)[:, None],
        pattern,
        np.array([exact_sd]),
        np.array([se]),
        ["t"],
        config,
        seed,
    )
    return {key: values["t"] for key, values in readings.items()}


def _readings(corrected, lower, upper):
    """Hand-built readings for the decision tests: {target: (corrected, lower, upper)} each."""
    return {
        "corrected": dict(corrected),
        "lower": dict(lower),
        "upper": dict(upper),
        "draw_noise": dict.fromkeys(corrected, 1.0),
    }


def _decide(corrected, lower, upper, config=CONFIG):
    gate = d._evaluate_se_ratio_gate(
        _readings({"t": corrected}, {"t": lower}, {"t": upper}), config
    )
    return (
        gate["se_ratio_warned"],
        gate["se_ratio_failed"],
        gate["se_ratio_conservative"],
    )


# ---------------------------------------------------------------------------
# 1. The reading. Under an affine estimating equation the re-solved draws ARE the linearized
#    ones, so the reading is exactly 1 and its bounds have no width, whatever the draws were.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "num_directions, paired",
    [(3, False), (8, True), (15, True), (100, True), (100, False)],
)
def test_exactly_linear_draws_read_one_at_any_number_of_draws(num_directions, paired):
    pattern = _pattern(num_directions, paired)
    raw_ratios = []
    for seed in range(20):
        linear = _standard_normal_draws(num_directions, seed, paired)
        reading = _read(linear, linear, pattern, seed=seed)
        for key in ("corrected", "lower", "upper"):
            assert reading[key] == pytest.approx(1.0, abs=1e-12), (seed, key)
        # What was divided out is the ratio as drawn -- the number the old range judged.
        assert reading["draw_noise"] == pytest.approx(np.std(linear, ddof=1))
        raw_ratios.append(reading["draw_noise"])
    # And that number does move from one set of draws to the next.
    assert max(raw_ratios) - min(raw_ratios) > 0.05


@pytest.mark.parametrize("scale", [0.5, 0.8, 1.1, 1.5])
def test_re_solves_that_spread_k_times_their_linear_predictions_read_k(scale):
    pattern = _pattern(40)
    for seed in range(5):
        linear = _standard_normal_draws(40, seed)
        # A shift changes where the re-solves sit, not how far they spread.
        reading = _read(linear, scale * linear + 0.3, pattern, seed=seed)
        for key in ("corrected", "lower", "upper"):
            assert reading[key] == pytest.approx(scale, abs=1e-12)


def test_the_reading_is_against_the_reported_se():
    # The draws' known standard deviation comes from the stacks and the bread. A reported SE
    # that disagrees with them moves the reading by exactly the disagreement -- so a V_hat that
    # is not the sandwich of its own inputs is still caught, as it was by the ratio as drawn.
    pattern = _pattern(30)
    linear = _standard_normal_draws(30, 3)
    assert _read(linear, linear, pattern, se=2.0)["corrected"] == pytest.approx(0.5)
    assert _read(0.5 * linear, 0.5 * linear, pattern, exact_sd=0.5)[
        "corrected"
    ] == pytest.approx(0.5)
    assert _read(linear, linear, pattern, se=0.5)["lower"] == pytest.approx(2.0)


def test_the_known_sd_of_a_linearized_draw_is_the_sandwich_se():
    rng = np.random.default_rng(4)
    n, dim = 80, 3
    stacks = rng.standard_normal((n, dim)) * np.array([1.0, 3.0, 0.2])
    B = np.eye(dim) + 0.3 * rng.standard_normal((dim, dim))
    L = rng.standard_normal((2, dim))
    B_inv = np.linalg.inv(B)
    sandwich = B_inv @ (stacks.T @ stacks / n) @ B_inv.T / n
    exact = d._linearized_draw_se(stacks, d.factor_bread(B), n, L)
    np.testing.assert_allclose(exact, np.sqrt(np.diag(L @ sandwich @ L.T)), rtol=1e-10)

    # And it is what the draws' standard deviation converges to: Rademacher multipliers,
    # pushed through the same linearization.
    multipliers = rng.choice([-1.0, 1.0], size=(40_000, n))
    draws = (multipliers @ stacks / n) @ B_inv.T @ L.T
    np.testing.assert_allclose(np.std(draws, axis=0), exact, rtol=0.02)


def test_a_target_that_cannot_be_read_is_nan_not_one():
    pattern = _pattern(30)
    linear = _standard_normal_draws(30, 0)
    # No identified SE: nothing to compare against.
    assert all(
        math.isnan(value) for value in _read(linear, linear, pattern, se=0.0).values()
    )
    # Fewer rows than any ensemble statistic needs.
    two_rows = _read(linear[:2], linear[:2], [(1.0, 0), (1.0, 1)])
    assert math.isnan(two_rows["corrected"])
    # Linearized draws with no spread at all.
    assert math.isnan(_read(np.zeros(60), linear, pattern)["corrected"])


def test_a_ratio_with_no_bound_leaves_the_target_unjudged(monkeypatch):
    # One surviving direction cannot be resampled (_direction_resamples returns nothing), and
    # a ratio nobody could put a bound on is not judged: the gate is then not evaluable.
    monkeypatch.setattr(d, "_direction_resamples", lambda *args: [])
    linear = _standard_normal_draws(30, 0)
    reading = _read(linear, 1.5 * linear, _pattern(30))
    assert reading["corrected"] == pytest.approx(1.5)
    assert math.isnan(reading["lower"]) and math.isnan(reading["upper"])
    gate = d._evaluate_se_ratio_gate(
        {key: {"t": value} for key, value in reading.items()}, CONFIG
    )
    assert gate["se_ratio_unjudged_targets"] == ["t"]
    assert gate["se_ratio_gate_evaluable"] is False
    assert not (gate["se_ratio_warned"] or gate["se_ratio_failed"])


def test_resamples_draw_both_signs_of_a_direction_together():
    # Directions 0-5 with both signs, 6-7 with one: a censored antithetic ensemble.
    pattern = [(1.0, j) for j in range(8)] + [(-1.0, j) for j in range(6)]
    resamples = d._direction_resamples(pattern, 50, seed=3)
    assert len(resamples) == 50
    sizes = set()
    for rows in resamples:
        sizes.add(rows.size)
        for direction in range(6):
            plus = np.sum(rows == direction)
            minus = np.sum(rows == 8 + direction)
            assert plus == minus
    # Eight directions are drawn each time; the row count varies with how many came paired.
    assert min(sizes) >= 8 and max(sizes) <= 16 and len(sizes) > 1
    # Reproducible for a seed, different across seeds, and empty for a lone direction.
    again = d._direction_resamples(pattern, 50, seed=3)
    assert all(np.array_equal(a, b) for a, b in zip(resamples, again, strict=True))
    other = d._direction_resamples(pattern, 50, seed=4)
    assert not all(np.array_equal(a, b) for a, b in zip(resamples, other, strict=True))
    assert d._direction_resamples([(1.0, 0), (-1.0, 0)], 50, seed=3) == []


def test_the_bounds_tighten_with_more_draws():
    scale = _sinh_scale(1.2)

    def median_width(num_directions):
        widths = []
        for seed in range(15):
            linear = _standard_normal_draws(num_directions, seed)
            reading = _read(
                linear,
                scale * np.sinh(linear / scale),
                _pattern(num_directions),
                seed=seed,
            )
            assert reading["lower"] <= reading["corrected"] <= reading["upper"]
            widths.append(reading["upper"] - reading["lower"])
        return float(np.median(widths))

    assert median_width(400) < 0.6 * median_width(25)


# ---------------------------------------------------------------------------
# 2. The limits: the coverage levels every other gate holds the interval to, expressed as a
#    ratio of standard deviations.
# ---------------------------------------------------------------------------


def test_the_limits_are_the_mean_shift_floors_coverage_levels():
    assert (CONSERVATIVE_LIMIT, WARN_LIMIT, FAIL_LIMIT) == pytest.approx(
        (0.8486, 1.0436, 1.1162), abs=5e-4
    )
    warn_level, fail_level = d._wald_coverage_levels(CONFIG)
    assert d.wald_coverage_at_se_ratio(WARN_LIMIT) == pytest.approx(warn_level)
    assert d.wald_coverage_at_se_ratio(FAIL_LIMIT) == pytest.approx(fail_level)
    assert warn_level == pytest.approx(d.wald_coverage_at_bias(0.30))
    assert fail_level == pytest.approx(d.wald_coverage_at_bias(0.50))
    # The conservative limit over-covers by as much as the failing one under-covers.
    nominal = d.wald_coverage_at_se_ratio(1.0)
    assert nominal == pytest.approx(0.95, abs=1e-6)
    assert d.wald_coverage_at_se_ratio(CONSERVATIVE_LIMIT) - nominal == pytest.approx(
        nominal - fail_level
    )


def test_the_limits_move_with_the_floors_they_are_derived_from():
    stricter = dataclasses.replace(
        CONFIG, mean_shift_warn_tolerance_se=0.20, mean_shift_tolerance_se=0.40
    )
    conservative, warn, fail = d._se_ratio_limits(stricter)
    assert 1.0 < warn < WARN_LIMIT and warn < fail < FAIL_LIMIT
    assert CONSERVATIVE_LIMIT < conservative < 1.0
    assert d.wald_coverage_at_se_ratio(warn) == pytest.approx(
        d.wald_coverage_at_bias(0.20)
    )


def test_coverage_and_se_ratio_convert_both_ways():
    for ratio in (0.5, 0.85, 1.0, 1.05, 1.5, 3.0):
        coverage = d.wald_coverage_at_se_ratio(ratio)
        assert d._se_ratio_at_wald_coverage(coverage) == pytest.approx(ratio)
    assert d.wald_coverage_at_se_ratio(1.2) < 0.95 < d.wald_coverage_at_se_ratio(0.8)
    assert math.isnan(d.wald_coverage_at_se_ratio(math.nan))
    # No spread at all is always covered; no positive ratio covers everything or nothing.
    assert d.wald_coverage_at_se_ratio(0.0) == 1.0
    assert d._se_ratio_at_wald_coverage(1.0) == 0.0
    assert d._se_ratio_at_wald_coverage(0.0) == math.inf


# ---------------------------------------------------------------------------
# 3. The decision. A warning needs confidence that the ratio is past the warn limit; a failure
#    needs that and an estimate past the fail limit; the conservative call needs confidence.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "corrected, lower, upper, expected",
    [
        # (warned, failed, conservative)
        (1.00, 1.00, 1.00, (False, False, False)),
        (1.03, 1.02, 1.04, (False, False, False)),
        # Confidently past the warn limit, estimate short of the fail limit.
        (1.08, 1.05, 1.11, (True, False, False)),
        (1.10, 1.09, 1.11, (True, False, False)),
        # Confidently past the warn limit, and estimated past the fail limit.
        (1.13, 1.05, 1.20, (True, True, False)),
        (1.40, 1.25, 1.60, (True, True, False)),
        # Estimated past the fail limit, but the draws cannot rule out a ratio under the warn
        # limit: an estimate this uncertain fires nothing.
        (1.13, 1.03, 1.25, (False, False, False)),
        # Confidently under the conservative limit.
        (0.80, 0.70, 0.84, (False, False, True)),
        (0.50, 0.50, 0.50, (False, False, True)),
        # Estimated under it, not confidently.
        (0.80, 0.70, 0.90, (False, False, False)),
        (0.93, 0.90, 0.96, (False, False, False)),
    ],
)
def test_the_three_findings(corrected, lower, upper, expected):
    assert _decide(corrected, lower, upper) == expected


def test_the_limits_themselves_do_not_fire():
    assert _decide(FAIL_LIMIT, WARN_LIMIT, 1.3) == (False, False, False)
    assert _decide(FAIL_LIMIT, WARN_LIMIT + 1e-9, 1.3) == (True, False, False)
    assert _decide(FAIL_LIMIT + 1e-9, WARN_LIMIT + 1e-9, 1.3) == (True, True, False)
    assert _decide(0.8, 0.7, CONSERVATIVE_LIMIT) == (False, False, False)
    assert _decide(0.8, 0.7, CONSERVATIVE_LIMIT - 1e-9) == (False, False, True)


def test_a_failure_is_always_a_warning_too():
    rng = np.random.default_rng(0)
    for _ in range(2000):
        corrected = rng.uniform(0.5, 1.6)
        lower = corrected - rng.uniform(0.0, 0.3)
        upper = corrected + rng.uniform(0.0, 0.3)
        warned, failed, conservative = _decide(corrected, lower, upper)
        assert warned or not failed
        assert not (warned and conservative)


def test_one_unreadable_target_blocks_a_pass_but_not_a_finding():
    nan = math.nan
    quiet = d._evaluate_se_ratio_gate(
        _readings({"a": 1.0, "b": nan}, {"a": 1.0, "b": nan}, {"a": 1.0, "b": nan}),
        CONFIG,
    )
    assert quiet["se_ratio_gate_evaluable"] is False
    assert quiet["se_ratio_unjudged_targets"] == ["b"]
    assert not (quiet["se_ratio_warned"] or quiet["se_ratio_conservative"])

    firing = d._evaluate_se_ratio_gate(
        _readings({"a": 1.3, "b": nan}, {"a": 1.2, "b": nan}, {"a": 1.4, "b": nan}),
        CONFIG,
    )
    assert firing["se_ratio_gate_evaluable"] is False
    assert firing["se_ratio_failed"] is True
    assert firing["se_ratio_highest_target"] == "a"

    # A ratio with one bound missing is not judged either.
    half_read = d._evaluate_se_ratio_gate(
        _readings({"a": 1.3}, {"a": nan}, {"a": 1.4}), CONFIG
    )
    assert half_read["se_ratio_unjudged_targets"] == ["a"]
    assert half_read["se_ratio_failed"] is False
    assert half_read["se_ratio_highest_target"] == ""


def test_the_findings_quote_the_target_that_decided_them():
    gate = d._evaluate_se_ratio_gate(
        _readings(
            # "wide" has the highest ratio but is too uncertain to fire; "failing" failed;
            # "warning" only warned; "narrow" is the conservative one.
            {"wide": 1.50, "failing": 1.20, "warning": 1.08, "narrow": 0.70},
            {"wide": 1.00, "failing": 1.10, "warning": 1.06, "narrow": 0.65},
            {"wide": 2.00, "failing": 1.30, "warning": 1.10, "narrow": 0.75},
        ),
        CONFIG,
    )
    assert gate["se_ratio_failed"] and gate["se_ratio_warned"]
    assert gate["se_ratio_conservative"]
    assert gate["se_ratio_highest_target"] == "failing"
    assert gate["se_ratio_lowest_target"] == "narrow"
    assert gate["se_ratio_gate_evaluable"] is True
    (failure,) = d._se_ratio_messages(gate, "bootstrap", "failure")
    assert "1.2 times the sandwich SE on failing" in failure
    assert "anticonservative" in failure
    (conservative,) = d._se_ratio_messages(gate, "bootstrap", "conservative")
    assert "0.7 times the sandwich SE on narrow" in conservative
    assert "overstated (conservative)" in conservative


def test_no_message_without_a_finding():
    quiet = d._evaluate_se_ratio_gate(
        _readings({"t": 1.0}, {"t": 1.0}, {"t": 1.0}), CONFIG
    )
    for finding in ("failure", "warning", "conservative"):
        assert d._se_ratio_messages(quiet, "bootstrap", finding) == []
    rows = d._se_ratio_criteria(quiet, "bootstrap")
    assert [row.ok for row in rows] == [True, True, True]
    # Warned but not failed: the failing row passes, the warning row does not.
    warned = d._evaluate_se_ratio_gate(
        _readings({"t": 1.08}, {"t": 1.05}, {"t": 1.11}), CONFIG
    )
    assert d._se_ratio_messages(warned, "bootstrap", "failure") == []
    (message,) = d._se_ratio_messages(warned, "bootstrap", "warning")
    assert "at least 1.05 at 95% confidence, above its warning limit 1.04" in message
    assert [row.ok for row in d._se_ratio_criteria(warned, "bootstrap")] == [
        True,
        False,
        True,
    ]


# ---------------------------------------------------------------------------
# 4. RATES. Each scenario draws many independent ensembles whose re-solves have a known
#    population standard deviation, in units of the reported SE, and counts how often each
#    finding fires -- for the gate, and for the simulated range it replaced. The thresholds
#    sit well inside what was measured (in the comments), so they assert the rate's size, not
#    these particular seeds.
# ---------------------------------------------------------------------------

NUM_ENSEMBLES = 120


def _sinh_scale(ratio):
    """w with SD(w sinh(Z / w)) = ratio for Z ~ N(0, 1): Var = w^2 (exp(2 / w^2) - 1) / 2."""
    return scipy.optimize.brentq(
        lambda w: w * w * math.expm1(2.0 / (w * w)) / 2.0 - ratio * ratio, 0.3, 200.0
    )


def _asinh_scale(ratio):
    """w with SD(w asinh(Z / w)) = ratio for Z ~ N(0, 1), by quadrature."""
    grid = np.linspace(-9.0, 9.0, 20001)
    weights = np.exp(-(grid**2) / 2.0)
    weights /= weights.sum()

    def sd(w):
        values = w * np.arcsinh(grid / w)
        return math.sqrt(float(np.sum(weights * values**2)))

    return scipy.optimize.brentq(lambda w: sd(w) - ratio, 0.05, 500.0)


def _wider(ratio):
    """Re-solves that run ahead of their linear predictions: an odd map, SD = ratio."""
    w = _sinh_scale(ratio)
    return lambda linear, extra: w * np.sinh(linear / w)


def _narrower(ratio):
    """Re-solves that fall behind their linear predictions: an odd map, SD = ratio."""
    w = _asinh_scale(ratio)
    return lambda linear, extra: w * np.arcsinh(linear / w)


def _noisier(amount):
    """Spread the linearization does not predict at all: SD = sqrt(1 + amount^2)."""
    return lambda linear, extra: linear + amount * extra


def _rates(resolve, num_directions=100, num_ensembles=NUM_ENSEMBLES):
    """
    Shares of ensembles, as a dict: the gate's "failed", "warned" (either tier),
    "conservative" and "quiet", and "old_above" / "old_below" -- the ratio as drawn outside the
    simulated range the gate used to judge it against.
    """
    pattern = _pattern(num_directions)
    band = d._simulate_perturbation_null_bands(
        pattern, 1, CONFIG.confidence_level, 11, CONFIG.num_null_band_samples
    )
    counts = dict.fromkeys(
        ("failed", "warned", "conservative", "quiet", "old_above", "old_below"), 0
    )
    for seed in range(num_ensembles):
        rng = np.random.default_rng(10_000 + seed)
        linear = rng.standard_normal(num_directions)
        extra = rng.standard_normal(num_directions)
        linear, extra = (
            np.concatenate([linear, -linear]),
            np.concatenate([extra, -extra]),
        )
        resolved = resolve(linear, extra)
        reading = _read(linear, resolved, pattern, seed=seed)
        warned, failed, conservative = _decide(
            reading["corrected"], reading["lower"], reading["upper"]
        )
        counts["failed"] += failed
        counts["warned"] += warned
        counts["conservative"] += conservative
        counts["quiet"] += not (warned or conservative)
        raw = float(np.std(resolved, ddof=1))
        counts["old_above"] += raw > band["per_target_sd_upper"]
        counts["old_below"] += raw < band["per_target_sd_lower"]
    return {key: count / num_ensembles for key, count in counts.items()}


def test_exactly_linear_draws_are_never_flagged_where_the_old_range_flagged_one_in_twenty():
    rates = _rates(lambda linear, extra: linear)
    assert rates["quiet"] == 1.0
    # The range was built to be left by 5% of exactly linear runs, and it is. Measured: 3.3%
    # above (then INVALID) and 2.5% below (then CONSERVATIVE).
    assert 0.02 <= rates["old_above"] + rates["old_below"] <= 0.10


@pytest.mark.parametrize("ratio", [0.95, 0.90, 1.02])
def test_a_spread_too_close_to_the_reported_se_to_matter_passes(ratio):
    # 0.95 and 0.90 over-cover by less than the conservative limit asks for (97.9% coverage,
    # a ratio of 0.849); 1.02 under-covers by 0.4 points. Measured: quiet on 100% of each,
    # where the old range called 29% of the 0.90 runs CONSERVATIVE and 5% of the 1.02 runs
    # INVALID.
    rates = _rates(_wider(ratio) if ratio > 1 else _narrower(ratio))
    assert rates["quiet"] >= 0.97


def test_a_spread_that_costs_about_two_points_of_coverage_warns():
    # A true ratio of 1.08 leaves a 95% interval 93.0% coverage: past the warning level
    # (94.0%), short of the failing one (92.1%). Measured: a finding on 89%, a failure on 3%.
    rates = _rates(_wider(1.08))
    assert rates["warned"] >= 0.75
    assert rates["failed"] <= 0.15
    assert rates["conservative"] == 0.0


@pytest.mark.parametrize(
    "ratio, least_failed", [(1.16, 0.75), (1.20, 0.90), (1.30, 0.97)]
)
def test_a_spread_that_costs_more_than_three_points_fails(ratio, least_failed):
    # 90.9%, 89.8% and 86.8% coverage. Measured: failed on 88%, 98% and 100%, and flagged at
    # one tier or the other on every ensemble -- against 48%, 59% and 83% for the old range.
    rates = _rates(_wider(ratio))
    assert rates["failed"] >= least_failed
    assert rates["warned"] >= 0.99
    assert rates["failed"] > rates["old_above"] + 0.10


def test_spread_the_linearization_does_not_predict_at_all_still_fails():
    # Independent noise on top of the linear prediction, SD ratio 1.22: the worst case for a
    # reading that uses the linearized draws as its reference, because the excess is not a
    # function of them. Measured: failed on 87%, against 82% for the old range.
    rates = _rates(_noisier(0.7))
    assert rates["failed"] >= 0.75
    assert rates["failed"] >= rates["old_above"]


@pytest.mark.parametrize("ratio, least", [(0.80, 0.70), (0.70, 0.97)])
def test_a_reported_se_that_is_far_too_wide_is_called_conservative(ratio, least):
    # 98.6% and 99.5% coverage. Measured: conservative on 87% and 100%.
    rates = _rates(_narrower(ratio))
    assert rates["conservative"] >= least
    assert rates["warned"] == 0.0


def test_the_rates_hold_at_the_exact_checks_fifteen_directions():
    # Fifteen antithetic pairs is check_exact_nonlinear_perturbations' default, where the old
    # range ran from 0.66 to 1.39. Measured: linear quiet on 100%; a ratio of 1.3 failed on
    # 87% (old range: 31%); a ratio of 0.7 conservative on 80% (old range: 35%).
    assert _rates(lambda linear, extra: linear, num_directions=15)["quiet"] == 1.0
    wide = _rates(_wider(1.30), num_directions=15)
    assert wide["failed"] >= 0.70
    assert wide["failed"] > wide["old_above"] + 0.25
    narrow = _rates(_narrower(0.70), num_directions=15)
    assert narrow["conservative"] >= 0.65
    assert narrow["conservative"] > narrow["old_below"] + 0.25


# ---------------------------------------------------------------------------
# 5. The real checks: the same rates, with the re-solves done by the checks' own solver on a
#    one-parameter estimating equation whose roots have a closed form.
# ---------------------------------------------------------------------------


def _scalar_inputs(seed=0, n=50, stack_scale=3.0):
    """Root at 0, bread [[1]], stacks ~ N(0, stack_scale^2); V_hat is their sandwich."""
    rng = np.random.default_rng(seed)
    stacks = rng.standard_normal((n, 1)) * stack_scale
    V_hat = np.array([[float((stacks.T @ stacks)[0, 0]) / n / n]])
    return stacks, np.eye(1), V_hat


def _bootstrap(g_tilde, stacks, B, V_hat, **config):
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
        d.DiagnosticConfig(
            num_bootstrap_draws=100, nonlinear_solver_max_iterations=200, **config
        ),
    )


def _exact_check(g_tilde, stacks, B, V_hat, **config):
    config.setdefault("num_exact_directions", 15)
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
        d.DiagnosticConfig(nonlinear_solver_max_iterations=200, **config),
    )


def _affine(eta):
    return eta


def _spreading_map(ratio, V_hat):
    """g with exact roots w sinh(s / w): re-solves about `ratio` times as spread as linear."""
    w = math.sqrt(float(V_hat[0, 0])) * _sinh_scale(ratio)
    return lambda eta: w * jnp.arcsinh(eta / w)


def _report(check_results):
    report = d.DiagnosticReport(
        classification="",
        check_results={
            "local_nonlinearity": d.CheckResult(
                name="local_nonlinearity", status=CheckStatuses.PASSED, metrics={}
            ),
            **check_results,
        },
        input_check_results={},
        metrics={},
        tolerances_used={},
        warnings=[],
        monte_carlo_counts={},
        target_labels=["theta_0"],
        rank_diagnostics={},
    )
    report.verdict, report.verdict_basis = d._derive_verdict(
        report.check_results, report.input_check_results, False, 1, CONFIG
    )
    return report


def _next_step_text(report):
    return " ".join(" ".join(d._verdict_next_step_lines(report)).split())


@pytest.mark.parametrize(
    "seed, old_finding", [(29, "above"), (21, "below"), (36, "below")]
)
def test_an_affine_run_whose_draws_came_out_wide_or_narrow_passes(seed, old_finding):
    # REGRESSION. These are exactly linear runs: every re-solve is its linear prediction. At
    # these seeds the 100 draws' own standard deviation came out 14% above or 17-19% below its
    # expected value, outside the simulated range, and the check reported FAILED (INVALID) or
    # WARNING (CONSERVATIVE) about an estimating equation with no nonlinearity in it.
    stacks, B, V_hat = _scalar_inputs()
    result = _bootstrap(_affine, stacks, B, V_hat, random_seed=seed)
    raw = result.metrics["se_ratio_by_target"]["theta_0"]
    band_lo, band_hi = result.metrics["se_ratio_null_band"]
    assert raw > band_hi if old_finding == "above" else raw < band_lo
    assert result.status == CheckStatuses.PASSED
    assert result.metrics["failure_drivers"] == []
    assert result.metrics["warning_drivers"] == []
    assert result.metrics["variance_confirmed"] is True
    for key in (
        "se_ratio_corrected_by_target",
        "se_ratio_corrected_lower_by_target",
        "se_ratio_corrected_upper_by_target",
    ):
        assert result.metrics[key]["theta_0"] == pytest.approx(1.0, abs=1e-6)
    assert result.metrics["se_ratio_draw_noise_by_target"]["theta_0"] == pytest.approx(
        raw, abs=1e-6
    )
    report = _report({"multiplier_bootstrap": result})
    assert report.verdict == DiagnosticVerdicts.CERTIFIED
    assert report.verdict_basis == VerdictBases.BOOTSTRAP
    assert d._verdict_next_step_lines(report) == []


@pytest.mark.slow
def test_every_affine_run_is_certified_across_seeds():
    stacks, B, V_hat = _scalar_inputs()
    outside_the_old_range = 0
    for seed in range(20, 40):
        result = _bootstrap(_affine, stacks, B, V_hat, random_seed=seed)
        assert result.status == CheckStatuses.PASSED, seed
        assert _report({"multiplier_bootstrap": result}).verdict == (
            DiagnosticVerdicts.CERTIFIED
        )
        band_lo, band_hi = result.metrics["se_ratio_null_band"]
        raw = result.metrics["se_ratio_by_target"]["theta_0"]
        outside_the_old_range += not band_lo <= raw <= band_hi
    # Four of these twenty were flagged before (seeds 21, 23, 29, 36).
    assert outside_the_old_range >= 3


@pytest.mark.slow
def test_the_exact_check_passes_every_affine_run_across_seeds():
    stacks, B, V_hat = _scalar_inputs()
    for seed in range(20):
        result = _exact_check(_affine, stacks, B, V_hat, random_seed=seed)
        assert result.status == CheckStatuses.PASSED, seed
        assert result.metrics["se_ratios_within_tolerance"] is True
        assert result.metrics["se_ratio_corrected_by_target"]["theta_0"] == (
            pytest.approx(1.0, abs=1e-6)
        )


@pytest.mark.slow
@pytest.mark.parametrize(
    "ratio, status, most_misses",
    [
        # Measured over these ten seeds: 10 of 10 passed; 9 of 10 warned; 9 of 10 failed (the
        # other warned); 10 of 10 failed.
        (1.02, CheckStatuses.PASSED, 0),
        (1.08, CheckStatuses.WARNING, 2),
        (1.20, CheckStatuses.FAILED, 2),
        (1.30, CheckStatuses.FAILED, 0),
    ],
)
def test_the_bootstrap_sorts_real_spread_excess_by_size_across_seeds(
    ratio, status, most_misses
):
    stacks, B, V_hat = _scalar_inputs()
    g_tilde = _spreading_map(ratio, V_hat)
    statuses = []
    for seed in range(10):
        result = _bootstrap(g_tilde, stacks, B, V_hat, random_seed=seed)
        assert result.metrics["num_converged_trials"] == result.metrics["num_trials"]
        statuses.append(result.status)
        if ratio >= 1.2:
            # Whatever the tier, a spread this far past the SE is never reported clean.
            assert result.status in (CheckStatuses.WARNING, CheckStatuses.FAILED)
            assert result.metrics["variance_confirmed"] is False
    assert sum(found != status for found in statuses) <= most_misses


def test_the_se_ratio_gate_reads_the_spread_of_a_displacing_map():
    # A bump that displaces the re-solved roots also pulls them apart: by quadrature this
    # one's re-solves have 1.07 times the standard deviation of their linear predictions,
    # which leaves a 95% interval 93.3% coverage before the displacement is counted. The old
    # range (0.86 to 1.14 at these 100 draws) could not see an excess of that size. The 1-SE
    # bump, at 1.28 times, is test_multiplier_bootstrap_fails_on_curvature_induced_mean_shift.
    stacks, B, V_hat = _scalar_inputs()
    w = math.sqrt(float(V_hat[0, 0]))

    def narrow_bump(eta):
        return eta + 0.55 * w * (1.0 - jnp.exp(-((eta / (0.5 * w)) ** 2)))

    result = _bootstrap(narrow_bump, stacks, B, V_hat)
    assert result.metrics["se_ratio_corrected_by_target"]["theta_0"] == pytest.approx(
        1.07, abs=0.02
    )
    band_lo, band_hi = result.metrics["se_ratio_null_band"]
    assert band_lo < result.metrics["se_ratio_by_target"]["theta_0"] < band_hi
    assert result.metrics["se_ratio_warned"] is True
    assert result.metrics["se_ratio_failed"] is False
    assert "se_ratio_above" in result.metrics["warning_drivers"]
    assert "se_ratio_above" not in result.metrics["failure_drivers"]
    assert result.metrics["variance_confirmed"] is False


# ---------------------------------------------------------------------------
# 6. Routing: what each finding does to the check's status and to the verdict.
# ---------------------------------------------------------------------------


def test_a_warned_se_ratio_keeps_the_verdict_and_prints_a_width_caveat():
    stacks, B, V_hat = _scalar_inputs()
    result = _bootstrap(_spreading_map(1.08, V_hat), stacks, B, V_hat)
    assert result.status == CheckStatuses.WARNING
    assert result.metrics["warning_drivers"] == ["se_ratio_above"]
    assert result.metrics["failure_drivers"] == []
    # The SE comparison did not confirm the variance, so nothing may say that it did.
    assert result.metrics["variance_confirmed"] is False
    (message,) = [w for w in result.warnings if "sandwich SE" in w]
    assert "above its warning limit 1.04" in message
    assert "understated (anticonservative)" in message

    report = _report({"multiplier_bootstrap": result})
    # Too narrow by a point or two of coverage: reported, with the caveat -- and not
    # CONSERVATIVE, which says the opposite about the same interval.
    assert report.verdict == DiagnosticVerdicts.CERTIFIED
    assert report.verdict_basis == VerdictBases.BOOTSTRAP
    text = _next_step_text(report)
    assert text.startswith("CAVEAT: multiplier_bootstrap found the re-solved estimates")
    assert "spread wider than the reported SE" in text
    assert "threshold 1.04" in text
    assert "This is about the interval's width." in text
    assert "No interval in this package is validated to correct for this" in text
    assert "VARIANCE was confirmed" not in text
    assert "A re-solve check also found" not in text


def test_a_failed_se_ratio_is_invalid():
    stacks, B, V_hat = _scalar_inputs()
    result = _bootstrap(_spreading_map(1.40, V_hat), stacks, B, V_hat)
    assert result.status == CheckStatuses.FAILED
    assert result.metrics["failure_drivers"] == ["se_ratio_above"]
    # A failure is not also listed as a warning.
    assert "se_ratio_above" not in result.metrics["warning_drivers"]
    (message,) = [w for w in result.warnings if "sandwich SE" in w]
    assert "above its failure limit 1.12" in message
    report = _report({"multiplier_bootstrap": result})
    assert report.verdict == DiagnosticVerdicts.INVALID
    assert d._verdict_next_step_lines(report) == []


def test_a_conservative_se_ratio_is_conservative_in_the_bootstrap_and_fails_the_exact_check():
    stacks, B, V_hat = _scalar_inputs()
    # An affine map under a V_hat four times the sandwich of its inputs: the ratio is 0.5.
    bootstrap = _bootstrap(_affine, stacks, B, 4.0 * V_hat)
    assert bootstrap.status == CheckStatuses.WARNING
    assert bootstrap.metrics["warning_drivers"] == ["se_ratio_below"]
    assert bootstrap.metrics["variance_confirmed"] is False
    assert _report({"multiplier_bootstrap": bootstrap}).verdict == (
        DiagnosticVerdicts.CONSERVATIVE
    )
    exact = _exact_check(_affine, stacks, B, 4.0 * V_hat)
    assert exact.status == CheckStatuses.FAILED
    assert exact.metrics["failure_drivers"] == ["se_ratio_below"]
    assert exact.metrics["se_ratios_within_tolerance"] is False


def test_the_exact_check_warns_and_fails_on_the_same_two_tiers():
    stacks, B, V_hat = _scalar_inputs()
    # The quantile gate is opened up so the SE ratio is the only live gate.
    warned = _exact_check(
        _spreading_map(1.12, V_hat),
        stacks,
        B,
        V_hat,
        num_exact_directions=60,
        quantile_shift_tolerance_se=1e6,
    )
    assert warned.metrics["se_ratio_warned"] is True
    assert warned.metrics["se_ratio_failed"] is False
    assert warned.status == CheckStatuses.WARNING
    assert warned.metrics["warning_drivers"] == ["se_ratio_above"]
    assert warned.metrics["se_ratios_within_tolerance"] is False
    assert warned.metrics["variance_confirmed"] is False
    # Alone in the exact check it does not move the verdict, and the caveat names the check.
    report = _report({"exact_nonlinear_perturbation": warned})
    assert report.verdict == DiagnosticVerdicts.CERTIFIED
    assert _next_step_text(report).startswith(
        "CAVEAT: exact_nonlinear_perturbation found the re-solved estimates spread wider"
    )

    failed = _exact_check(
        _spreading_map(1.40, V_hat), stacks, B, V_hat, quantile_shift_tolerance_se=1e6
    )
    assert failed.status == CheckStatuses.FAILED
    assert failed.metrics["failure_drivers"] == ["se_ratio_above"]


def _synthetic_bootstrap(warning_drivers, ratio=1.08, lower=1.05, shape=None):
    metrics = {
        "failure_drivers": [],
        "warning_drivers": list(warning_drivers),
        "variance_confirmed": False,
        "se_ratio_highest_target": "theta_0",
        "se_ratio_corrected_by_target": {"theta_0": ratio},
        "se_ratio_corrected_lower_by_target": {"theta_0": lower},
        "se_ratio_warn_limit": WARN_LIMIT,
        "se_ratio_confidence_level": 0.95,
    }
    if shape is not None:
        metrics.update(
            {
                "wald_width_worst": shape,
                "wald_width_worst_target": "theta_0",
                "wald_coverage_warn_level": 0.9396,
            }
        )
    return d.CheckResult(
        name="multiplier_bootstrap", status=CheckStatuses.WARNING, metrics=metrics
    )


def test_the_caveat_quotes_the_coverage_the_ratio_implies():
    report = _report({"multiplier_bootstrap": _synthetic_bootstrap(["se_ratio_above"])})
    assert report.verdict == DiagnosticVerdicts.CERTIFIED
    text = _next_step_text(report)
    assert "their standard deviation is 1.08 times it" in text
    assert "at least 1.05 at 95% confidence" in text
    assert (
        f"cover about {d.wald_coverage_at_se_ratio(1.08):.1%} rather than 95%" in text
    )


def test_with_two_width_findings_the_caveat_quotes_the_one_that_costs_more():
    # A ratio of 1.08 leaves 93.0%. Beside a tail-shape reading of 93.5% the ratio is quoted;
    # beside one of 92.5% the tail shape is.
    both = ["se_ratio_above", "wald_width"]
    milder_tails = _next_step_text(
        _report({"multiplier_bootstrap": _synthetic_bootstrap(both, shape=0.935)})
    )
    assert "spread wider than the reported SE" in milder_tails
    heavier_tails = _next_step_text(
        _report({"multiplier_bootstrap": _synthetic_bootstrap(both, shape=0.925)})
    )
    assert "tails heavier than their standard deviation implies" in heavier_tails
    assert "spread wider than the reported SE" not in heavier_tails


def test_a_warned_se_ratio_withholds_the_location_caveat():
    # The location caveat's claim is "the variance was confirmed, only the center was off".
    check = _synthetic_bootstrap(["se_ratio_above", "mean_shift"])
    check.metrics.update(
        {
            "mean_shift_se": 0.35,
            "mean_shift_warn_threshold": 0.3,
            "mean_shift_threshold": 0.5,
            "mean_shift_warned": True,
            "mean_shift_failed": False,
            "mean_shift_worst_contrast_wald_coverage": d.wald_coverage_at_bias(0.35),
        }
    )
    text = _next_step_text(_report({"multiplier_bootstrap": check}))
    assert "VARIANCE was confirmed" not in text
    assert "spread wider than the reported SE" in text
    assert "A re-solve check also found the re-solved estimates off center" in text


def test_no_width_caveat_for_a_conservative_se_ratio_alone():
    check = _synthetic_bootstrap(["se_ratio_below"], ratio=0.7, lower=0.65)
    report = _report({"multiplier_bootstrap": check})
    assert report.verdict == DiagnosticVerdicts.CONSERVATIVE
    assert "spread wider" not in _next_step_text(report)
