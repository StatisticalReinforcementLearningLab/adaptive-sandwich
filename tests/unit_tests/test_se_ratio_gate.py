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
range it replaced. Sections 5 and 6 run the real checks and the verdict, and section 7 covers
ensembles in which some re-solves failed. Section 8 covers the bootstrap's two passes: the
first at num_bootstrap_draws, and a second at num_bootstrap_confirmation_draws when the first
one's draws leave a question open.
"""

import dataclasses
import math
import statistics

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


def _read(
    linear,
    resolved,
    pattern,
    *,
    exact_sd=1.0,
    se=1.0,
    seed=0,
    config=CONFIG,
    censored_linear=None,
    censored_pattern=(),
):
    """
    _se_ratio_readings for one target, "t", as {reading: value}. censored_linear and
    censored_pattern are the linearized draws and (sign, direction) of failed re-solves.
    """
    readings = d._se_ratio_readings(
        np.asarray(linear, dtype=float)[:, None],
        np.asarray(resolved, dtype=float)[:, None],
        pattern,
        np.array([exact_sd]),
        np.array([se]),
        ["t"],
        config,
        seed,
        censored_linear_rows=None
        if censored_linear is None
        else np.asarray(censored_linear, dtype=float)[:, None],
        censored_pattern=censored_pattern,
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


@pytest.mark.parametrize(
    "coverage", [5e-324, 1e-300, 1e-17, 1.1102230246251565e-16, 1e-12, 1e-8, 1e-5]
)
def test_a_tiny_coverage_has_a_finite_ratio_and_not_a_division_by_zero(coverage):
    # 0.5 + 0.5 * coverage rounds to 0.5 below about 2e-16, where the normal quantile is 0.
    # Near 1/2 the quantile is sqrt(2 pi) times the distance from 1/2, so the ratio is
    # 1.96 / (sqrt(pi / 2) * coverage): huge, and positive.
    ratio = d._se_ratio_at_wald_coverage(coverage)
    assert ratio > 0
    expected = 1.959963984540054 / (math.sqrt(math.pi / 2.0) * coverage)
    if math.isfinite(expected):
        assert ratio == pytest.approx(expected, rel=1e-9)
    else:
        assert ratio == math.inf


@pytest.mark.parametrize("hand_over", [1e-4, 1.0 - 1e-4])
def test_the_computations_agree_where_one_hands_over_to_the_next(hand_over):
    # Neighboring floating-point numbers on either side of each hand-over give the same ratio.
    at = d._se_ratio_at_wald_coverage(hand_over)
    for neighbor in (math.nextafter(hand_over, 0.0), math.nextafter(hand_over, 1.0)):
        assert d._se_ratio_at_wald_coverage(neighbor) == pytest.approx(at, rel=1e-10)


@pytest.mark.parametrize(
    "coverage", [1e-4, 1e-3, 0.5, 0.9, 0.921, 0.940, 0.95, 0.979, 0.999, 1.0 - 1.01e-4]
)
def test_an_ordinary_coverage_is_computed_as_before(coverage):
    # The end cases are computed another way; between them the direct form stands, to the
    # last bit on whatever platform this runs.
    direct = d._WALD_Z / statistics.NormalDist().inv_cdf(0.5 + 0.5 * coverage)
    assert d._se_ratio_at_wald_coverage(coverage) == direct


def test_the_limits_at_the_default_floors():
    assert d._se_ratio_limits(d.DiagnosticConfig()) == pytest.approx(
        (0.8485641897, 1.0436094676, 1.1161865807), rel=1e-9
    )


def test_a_failing_floor_under_the_warning_floor_fails_at_its_own_limit():
    # Only the failing floor is set, and it lands under the default warning floor: the fail
    # limit (1.005) is below where the warn limit would be (1.044). A ratio confidently past
    # the fail limit must fail, so the warn limit is never above the fail limit.
    config = dataclasses.replace(CONFIG, mean_shift_tolerance_se=0.10)
    conservative, warn, fail = d._se_ratio_limits(config)
    assert 1.0 < fail < 1.01
    assert warn == fail
    assert 0.99 < conservative < 1.0

    def gate(corrected, lower, upper):
        return d._evaluate_se_ratio_gate(
            {
                "corrected": {"theta_0": corrected},
                "lower": {"theta_0": lower},
                "upper": {"theta_0": upper},
                "draw_noise": {"theta_0": 1.0},
            },
            config,
        )

    past = gate(1.02, 1.02, 1.03)
    assert past["se_ratio_failed"] is True
    assert past["se_ratio_warned"] is True  # failed implies warned
    assert past["se_ratio_warn_limit"] == past["se_ratio_fail_limit"] == fail
    # Not confidently past it: nothing, at either tier.
    short = gate(1.02, 1.0, 1.04)
    assert short["se_ratio_failed"] is False and short["se_ratio_warned"] is False
    # ... and that estimate, past the limit in force with nothing reported, is a question
    # for the bootstrap's second pass.
    assert "past the warning limit 1" in d._bootstrap_second_pass_reason(
        _first_pass(CheckStatuses.PASSED, 1.02), config
    )


def test_both_re_solve_checks_fail_at_a_failing_floor_under_the_warning_floor():
    # A true ratio of 1.08 warns at the default floors. With the failing floor at 0.10 SE it
    # is past the fail limit with confidence in the bootstrap, and 1.5 is in the exact check.
    stacks, B, V_hat = _scalar_inputs()
    for check, ratio in ((_bootstrap, 1.08), (_exact_check, 1.5)):
        result = check(
            _spreading_map(ratio, V_hat),
            stacks,
            B,
            V_hat,
            mean_shift_tolerance_se=0.10,
        )
        assert result.metrics["se_ratio_failed"] is True
        assert result.metrics["se_ratio_warned"] is True
        assert result.status == CheckStatuses.FAILED
        assert "se_ratio_above" in result.metrics["failure_drivers"]


def test_a_coverage_just_under_one_has_a_ratio_and_not_an_error():
    # 0.5 + 0.5 * coverage rounds to 1 here, where the normal quantile is undefined.
    coverage = math.nextafter(1.0, 0.0)
    ratio = d._se_ratio_at_wald_coverage(coverage)
    assert 0.0 < ratio < 0.3
    assert d.wald_coverage_at_se_ratio(ratio) == pytest.approx(coverage, abs=1e-15)


def test_the_ratio_falls_as_the_coverage_rises_over_the_whole_range():
    coverages = [
        5e-324,
        1e-300,
        1e-17,
        1e-12,
        9.99e-5,
        1e-4,
        1.01e-4,
        0.01,
        0.5,
        0.9,
        0.95,
        0.999,
        1 - 1.01e-4,
        1 - 1e-4,
        1 - 9.9e-5,
        1 - 1e-12,
        math.nextafter(1.0, 0.0),
    ]
    ratios = [d._se_ratio_at_wald_coverage(coverage) for coverage in coverages]
    assert all(a >= b for a, b in zip(ratios, ratios[1:], strict=False))
    assert all(a > b for a, b in zip(ratios[2:], ratios[3:], strict=False))


@pytest.mark.parametrize("tolerance", [9.0, 10.0, 10.2, 10.5, 11.0, 12.0, 40.0])
def test_a_very_loose_failing_floor_gives_limits_and_not_a_crash(tolerance):
    # A failing floor of 10.2 SE stands for a coverage of 1.1e-16, which used to divide by
    # zero in both re-solve checks. No run can reach such a limit; the limits must still exist.
    config = dataclasses.replace(CONFIG, mean_shift_tolerance_se=tolerance)
    conservative, warn, fail = d._se_ratio_limits(config)
    assert conservative == 0.0  # no ratio over-covers by 95 points
    assert warn == WARN_LIMIT
    assert fail > 1e12
    gate = d._evaluate_se_ratio_gate(
        {
            "corrected": {"theta_0": 1.3},
            "lower": {"theta_0": 1.2},
            "upper": {"theta_0": 1.4},
            "draw_noise": {"theta_0": 1.0},
        },
        config,
    )
    assert gate["se_ratio_warned"] is True
    assert gate["se_ratio_failed"] is False


def test_both_re_solve_checks_run_with_a_very_loose_failing_floor():
    stacks, B, V_hat = _scalar_inputs()
    for check in (_bootstrap, _exact_check):
        result = check(_affine, stacks, B, V_hat, mean_shift_tolerance_se=10.2)
        assert result.status == CheckStatuses.PASSED
        assert result.metrics["se_ratio_fail_limit"] > 1e12


# ---------------------------------------------------------------------------
# 3. The decision. Every finding needs confidence: a warning that the ratio is past the warn
#    limit, a failure that it is past the fail limit, the conservative call that it is under
#    the conservative limit. The estimate alone decides nothing.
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
        # Estimated past the fail limit, confidently past only the warn limit: a warning. This
        # is the case a failure on the estimate decided by the luck of the draws.
        (1.13, 1.05, 1.20, (True, False, False)),
        (1.30, 1.11, 1.50, (True, False, False)),
        # Confidently past the fail limit.
        (1.20, 1.12, 1.30, (True, True, False)),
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
    # The failing tier is decided by the bound, wherever the estimate is.
    assert _decide(1.3, FAIL_LIMIT, 1.5) == (True, False, False)
    assert _decide(1.3, FAIL_LIMIT + 1e-9, 1.5) == (True, True, False)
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
            # "wide" has the highest ratio but is too uncertain to fire; "unsettled" has the
            # next highest and only warned, its bound short of the fail limit; "failing"
            # failed; "warning" only warned; "narrow" is the conservative one.
            {
                "wide": 1.50,
                "unsettled": 1.30,
                "failing": 1.20,
                "warning": 1.08,
                "narrow": 0.70,
            },
            {
                "wide": 1.00,
                "unsettled": 1.08,
                "failing": 1.13,
                "warning": 1.06,
                "narrow": 0.65,
            },
            {
                "wide": 2.00,
                "unsettled": 1.50,
                "failing": 1.30,
                "warning": 1.10,
                "narrow": 0.75,
            },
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
    assert "at least 1.13 at 95% confidence, above its failure limit 1.12" in failure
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


def test_a_spread_that_costs_about_two_points_of_coverage_warns_and_does_not_fail():
    # A true ratio of 1.08 leaves a 95% interval 93.0% coverage: past the warning level
    # (94.0%), short of the failing one (92.1%). Measured: a warning on 89%, a failure on none
    # -- where the old range failed 22% of them.
    rates = _rates(_wider(1.08))
    assert rates["warned"] >= 0.75
    assert rates["failed"] <= 0.03
    assert rates["conservative"] == 0.0
    assert rates["old_above"] >= 0.10


def test_a_spread_at_the_failing_limit_rarely_fails():
    # A true ratio of 1.12, a hair past the failing limit (1.116). A failure here is decided
    # by which draws came up, so it has to be rare: measured, 3%, with a warning on every
    # ensemble. Failing on the estimate instead of its bound failed 43% of such ensembles, and
    # the old range 33%.
    rates = _rates(_wider(1.12))
    assert rates["failed"] <= 0.12
    assert rates["warned"] >= 0.97
    assert rates["old_above"] >= 0.20


@pytest.mark.parametrize(
    "ratio, least_failed, beats_the_old_range",
    [(1.16, 0.15, False), (1.20, 0.50, False), (1.30, 0.93, True), (1.40, 0.98, True)],
)
def test_a_spread_past_the_failing_limit_is_always_flagged_and_fails_once_the_draws_can_tell(
    ratio, least_failed, beats_the_old_range
):
    # 90.9%, 89.8%, 86.8% and 83.8% coverage. Measured: flagged at one tier or the other on
    # every ensemble, where the old range flagged 48%, 59%, 83% and 93%. FAILED on 29%, 67%,
    # 99% and 100%: near the limit 100 pairs of draws cannot tell which side of it the ratio
    # is on, so most of those runs carry the warning and its caveat instead, and fewer fail
    # than under the old range. That is the price of a failure that does not depend on the
    # draws, and more draws lower it.
    rates = _rates(_wider(ratio))
    assert rates["warned"] >= 0.99
    assert rates["warned"] > rates["old_above"]
    assert rates["failed"] >= least_failed
    if beats_the_old_range:
        assert rates["failed"] > rates["old_above"] + 0.02


def test_more_draws_settle_a_spread_the_default_number_could_not():
    # The same true ratio of 1.16, on 400 pairs instead of 100. Measured: failed on 77%
    # against 29%.
    assert _rates(_wider(1.16), num_directions=400, num_ensembles=60)["failed"] >= 0.55


@pytest.mark.parametrize(
    "amount, least_warned, least_failed", [(0.7, 0.75, 0.35), (1.0, 0.95, 0.80)]
)
def test_spread_the_linearization_does_not_predict_at_all_is_flagged(
    amount, least_warned, least_failed
):
    # Independent noise on top of the linear prediction, SD ratios 1.22 and 1.41: the worst
    # case for a reading that uses the linearized draws as its reference, because the excess
    # is not a function of them and dividing them out gains nothing. Measured: flagged on 87%
    # and 99%, failed on 52% and 93%. The old range failed 82% and 100%, so for this kind of
    # excess the gate fails fewer runs than the range did and reports the rest as warnings.
    rates = _rates(_noisier(amount))
    assert rates["warned"] >= least_warned
    assert rates["failed"] >= least_failed


@pytest.mark.parametrize("ratio, least", [(0.80, 0.70), (0.70, 0.97)])
def test_a_reported_se_that_is_far_too_wide_is_called_conservative(ratio, least):
    # 98.6% and 99.5% coverage. Measured: conservative on 87% and 100%.
    rates = _rates(_narrower(ratio))
    assert rates["conservative"] >= least
    assert rates["warned"] == 0.0


def test_the_rates_hold_at_the_exact_checks_fifteen_directions():
    # Fifteen antithetic pairs is check_exact_nonlinear_perturbations' default, where the old
    # range ran from 0.66 to 1.39. Measured: linear quiet on 100%; a ratio of 1.3 flagged on
    # 97% and failed on 26% (old range: 31%); a ratio of 1.8 failed on 86%; a ratio of 0.7
    # conservative on 80% (old range: 35%).
    assert _rates(lambda linear, extra: linear, num_directions=15)["quiet"] == 1.0
    wide = _rates(_wider(1.30), num_directions=15)
    assert wide["warned"] >= 0.85
    assert wide["warned"] > wide["old_above"] + 0.40
    assert _rates(_wider(1.80), num_directions=15)["failed"] >= 0.70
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
        # Measured over these ten seeds: 10 of 10 passed; 9 of 10 warned (the other passed); 9
        # of 10 warned (the other failed); 9 of 10 failed (the other warned); 10 of 10 failed.
        (1.02, CheckStatuses.PASSED, 0),
        (1.08, CheckStatuses.WARNING, 2),
        (1.16, CheckStatuses.WARNING, 2),
        (1.25, CheckStatuses.FAILED, 2),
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
        if ratio >= 1.16:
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
        "se_ratio_fail_limit": FAIL_LIMIT,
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
    # The estimate is short of the failing limit, so there is nothing more draws would settle.
    assert "could not tell a caveat from a failure" not in text


@pytest.mark.parametrize(
    "check, num_passes, setting",
    [
        ("multiplier_bootstrap", 1, "num_bootstrap_draws"),
        # After a second pass, the setting that sized the run being quoted.
        ("multiplier_bootstrap", 2, "num_bootstrap_confirmation_draws"),
        ("exact_nonlinear_perturbation", None, "num_exact_directions"),
    ],
)
def test_the_caveat_says_when_more_draws_would_settle_a_failure(
    check, num_passes, setting
):
    # A ratio past the failing limit whose bound is not: CERTIFIED with the caveat, which then
    # quotes a coverage below the failing level. It has to say why that is not INVALID, and
    # what would decide it.
    result = _synthetic_bootstrap(["se_ratio_above"], ratio=1.13, lower=1.06)
    result.name = check
    if num_passes is not None:
        result.metrics["num_passes"] = num_passes
    report = _report({check: result})
    assert report.verdict == DiagnosticVerdicts.CERTIFIED
    text = _next_step_text(report)
    assert "their standard deviation is 1.13 times it" in text
    assert (
        "The ratio itself is past the failure limit 1.12 and its confidence bound is not, "
        "so this run could not tell a caveat from a failure: a larger "
        f"{setting} narrows the bound." in text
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


def test_the_certification_basis_key_does_not_claim_the_standard_errors_agreed():
    # A warn-tier width finding leaves the verdict CERTIFIED on the bootstrap's basis with the
    # variance NOT confirmed, so the key for that basis cannot say the standard errors agreed.
    meaning = d._BASIS_LEGEND[VerdictBases.BOOTSTRAP]
    assert "agreed" not in meaning
    assert "nothing in it failed" in meaning
    assert "CAVEAT" in meaning


def _narrow_bump(V_hat, height=0.55):
    """Displaces the re-solved roots and spreads them about 1.07 times their predictions."""
    w = math.sqrt(float(V_hat[0, 0]))
    return lambda eta: eta + height * w * (1.0 - jnp.exp(-((eta / (0.5 * w)) ** 2)))


@pytest.mark.parametrize(
    "check", ["multiplier_bootstrap", "exact_nonlinear_perturbation"]
)
def test_a_warned_se_ratio_is_reported_when_another_gate_fails_the_check(check):
    # The tail-coverage gate fails this run. The SE ratio's warning-tier finding is recorded
    # in warning_drivers either way, and its sentence is the only place the run states what
    # was measured, so it must not depend on which branch decided the status.
    stacks, B, V_hat = _scalar_inputs()
    g_tilde = _narrow_bump(V_hat)
    if check == "multiplier_bootstrap":
        result = _bootstrap(g_tilde, stacks, B, V_hat)
        lead = "Bootstrap SE is"
    else:
        result = _exact_check(g_tilde, stacks, B, V_hat, num_exact_directions=60)
        lead = "Re-solved SE is"
    assert result.status == CheckStatuses.FAILED
    assert "se_ratio_above" not in result.metrics["failure_drivers"]
    assert "se_ratio_above" in result.metrics["warning_drivers"]
    (message,) = [w for w in result.warnings if "sandwich SE" in w]
    assert message.startswith(lead)
    assert "above its warning limit 1.04" in message


# ---------------------------------------------------------------------------
# 7. Failed re-solves. The ratio is read on the converged trials, and dropping trials can move
#    it either way -- UP when the dropped trials are large ones whose re-solves would have
#    tracked their linear predictions. A high-side finding is therefore judged on a floor that
#    no outcome of the failed re-solves could have put the full ensemble's ratio under.
# ---------------------------------------------------------------------------


def _mixed_ensemble(num_small=28, num_large=2, seed=0):
    """
    Re-solves that spread 1.2 times their linear predictions on `num_small` ordinary directions
    and track them exactly on `num_large` large ones. Returns (linear, resolved, pattern) for
    the antithetic ensemble with the large directions LAST within each sign.
    """
    rng = np.random.default_rng(seed)
    half = np.concatenate([rng.standard_normal(num_small), np.full(num_large, 6.0)])
    scale = np.concatenate([np.full(num_small, 1.2), np.ones(num_large)])
    linear = np.concatenate([half, -half])
    resolved = np.concatenate([scale * half, -scale * half])
    return linear, resolved, _pattern(num_small + num_large)


def _without_the_large_directions(linear, resolved, pattern, num_small=28):
    """Split _mixed_ensemble into its converged part and its failed (large) part."""
    large = np.array([direction >= num_small for _, direction in pattern])
    converged_pattern = [
        row for row, out in zip(pattern, large, strict=True) if not out
    ]
    failed_pattern = [row for row, out in zip(pattern, large, strict=True) if out]
    return (
        linear[~large],
        resolved[~large],
        converged_pattern,
        linear[large],
        failed_pattern,
    )


def test_dropping_failed_re_solves_cannot_create_a_high_side_finding():
    linear, resolved, pattern = _mixed_ensemble()
    # Every re-solve converged: the ensemble reads about 1.06, a warning at most.
    whole = _read(linear, resolved, pattern)
    assert whole["corrected"] == pytest.approx(1.06, abs=0.02)
    assert _decide(whole["corrected"], whole["lower"], whole["upper"])[1] is False

    kept_linear, kept_resolved, kept_pattern, failed_linear, failed_pattern = (
        _without_the_large_directions(linear, resolved, pattern)
    )
    # The two large directions' re-solves failed. What is left spreads exactly 1.2 times its
    # predictions, and read on its own -- as if the failed trials had never been run -- that
    # is a confident failure.
    alone = _read(kept_linear, kept_resolved, kept_pattern)
    assert alone["lower"] == pytest.approx(1.2)
    assert _decide(alone["corrected"], alone["lower"], alone["upper"]) == (
        True,
        True,
        False,
    )
    # Read with the failed trials' linear predictions, the estimate is still the converged
    # trials' 1.2, and the lower bound is no higher than the whole ensemble's ratio: nothing
    # fires on the high side.
    censored = _read(
        kept_linear,
        kept_resolved,
        kept_pattern,
        censored_linear=failed_linear,
        censored_pattern=failed_pattern,
    )
    assert censored["corrected"] == pytest.approx(1.2)
    assert censored["upper"] == pytest.approx(1.2)
    assert censored["lower"] < whole["corrected"]
    assert censored["lower"] < WARN_LIMIT
    assert _decide(censored["corrected"], censored["lower"], censored["upper"]) == (
        False,
        False,
        False,
    )


@pytest.mark.parametrize("seed", range(5))
def test_the_lower_bound_is_under_the_ratio_any_outcome_of_the_failed_re_solves_gives(
    seed, monkeypatch
):
    # With the resamples replaced by the ensemble itself, the lower bound IS the floor. Fill
    # the failed re-solves in with anything -- their linear predictions, zeros, three times
    # their predictions, noise -- and the full ensemble's ratio is at least that.
    rng = np.random.default_rng(100 + seed)
    num_directions, num_failed = 30, 7
    half = rng.standard_normal(num_directions)
    linear = np.concatenate([half, -half])
    resolved = 1.1 * np.sinh(linear / 1.1) + 0.2
    pattern = _pattern(num_directions)
    failed = np.zeros(linear.size, dtype=bool)
    failed[rng.choice(linear.size, size=num_failed, replace=False)] = True
    kept_pattern = [row for row, out in zip(pattern, failed, strict=True) if not out]
    failed_pattern = [row for row, out in zip(pattern, failed, strict=True) if out]
    monkeypatch.setattr(
        d,
        "_direction_resamples",
        lambda pattern, *args: [np.arange(len(pattern))] * 2,
    )
    floor = _read(
        linear[~failed],
        resolved[~failed],
        kept_pattern,
        censored_linear=linear[failed],
        censored_pattern=failed_pattern,
    )["lower"]
    assert floor < _read(linear[~failed], resolved[~failed], kept_pattern)["corrected"]
    spread_linear = np.std(linear, ddof=1)
    for fill in (
        linear[failed],
        np.zeros(num_failed),
        3.0 * linear[failed],
        resolved[failed],
        rng.standard_normal(num_failed) * 5.0,
    ):
        full = np.concatenate([resolved[~failed], fill])
        assert np.std(full, ddof=1) / spread_linear >= floor - 1e-12


def _two_wide_pairs_among_fifteen():
    """
    Fifteen antithetic pairs with linear predictions +-1. Two pairs re-solve to +-3.2 and the
    other thirteen to zero, so the whole ensemble reads sqrt(4 x 3.2^2 / 30) = 1.168. Returns
    (linear, resolved, pattern, wide), `wide` marking the four rows of the two wide pairs.
    """
    pattern = _pattern(15)
    linear = np.array([sign for sign, _ in pattern])
    wide = np.array([direction < 2 for _, direction in pattern])
    resolved = np.where(wide, 3.2 * linear, 0.0)
    return linear, resolved, pattern, wide


def test_resamples_with_few_converged_rows_keep_their_small_floors():
    # The thirteen zero pairs' re-solves failed. A resample draws neither wide pair 12% of
    # the time and one of them 27% of the time, and its floor is then 0 or 0.83: small, and
    # defined. Leaving those resamples out because fewer than three of their rows converged
    # kept only resamples holding both wide pairs, whose floors start at 1.168, and turned an
    # ensemble with no high-side finding into a confident failure.
    linear, resolved, pattern, wide = _two_wide_pairs_among_fifteen()
    whole = _read(linear, resolved, pattern)
    assert whole["corrected"] == pytest.approx(math.sqrt(4 * 3.2**2 / 30))
    assert whole["corrected"] > FAIL_LIMIT
    assert whole["lower"] == pytest.approx(0.0, abs=1e-12)

    censored = _read(
        linear[wide],
        resolved[wide],
        [row for row, kept in zip(pattern, wide, strict=True) if kept],
        censored_linear=linear[~wide],
        censored_pattern=[
            row for row, kept in zip(pattern, wide, strict=True) if not kept
        ],
    )
    # The failed re-solves would have returned zero, so the floor of every resample is that
    # resample's own ratio, and the bound is the whole ensemble's.
    assert censored["lower"] == pytest.approx(whole["lower"], abs=1e-12)
    assert _decide(censored["corrected"], censored["lower"], censored["upper"])[:2] == (
        False,
        False,
    )


@pytest.mark.parametrize("num_converged", [3, 4, 8, 20])
@pytest.mark.parametrize("seed", range(3))
def test_the_lower_bound_is_under_the_full_ensembles_however_many_re_solves_failed(
    num_converged, seed
):
    # The real resamples this time, and as few as three converged rows of thirty. Both reads
    # resample the same directions, so resample by resample the floor is at most the ratio
    # the full ensemble would have given -- and so is its quantile, PROVIDED no resample is
    # left out of either. Whatever the failed re-solves are filled in with, the censored
    # lower bound is not above the full one.
    rng = np.random.default_rng(300 + seed)
    num_directions = 15
    half = rng.standard_normal(num_directions)
    linear = np.concatenate([half, -half])
    resolved = 1.3 * np.sinh(linear / 1.1) + 0.2
    pattern = _pattern(num_directions)
    failed = np.ones(linear.size, dtype=bool)
    failed[rng.choice(linear.size, size=num_converged, replace=False)] = False
    kept_pattern = [row for row, out in zip(pattern, failed, strict=True) if not out]
    failed_pattern = [row for row, out in zip(pattern, failed, strict=True) if out]
    censored_lower = _read(
        linear[~failed],
        resolved[~failed],
        kept_pattern,
        censored_linear=linear[failed],
        censored_pattern=failed_pattern,
    )["lower"]
    assert math.isfinite(censored_lower)
    num_failed = int(failed.sum())
    for fill in (
        linear[failed],
        np.zeros(num_failed),
        3.0 * linear[failed],
        resolved[failed],
        rng.standard_normal(num_failed) * 5.0,
    ):
        full_lower = _read(
            np.concatenate([linear[~failed], linear[failed]]),
            np.concatenate([resolved[~failed], fill]),
            [*kept_pattern, *failed_pattern],
        )["lower"]
        assert censored_lower <= full_lower + 1e-12


def test_with_no_failed_re_solves_the_reading_is_unchanged():
    linear = _standard_normal_draws(40, 2)
    resolved = 1.1 * np.sinh(linear / 1.1)
    plain = _read(linear, resolved, _pattern(40))
    given_nothing = _read(
        linear, resolved, _pattern(40), censored_linear=np.empty(0), censored_pattern=[]
    )
    assert given_nothing == plain
    assert plain["lower"] < plain["corrected"] < plain["upper"]


def test_a_real_excess_still_fails_beside_failed_re_solves():
    # Re-solves that spread 1.5 times their predictions everywhere, the two largest pairs of a
    # hundred failed: the floor gives up those four rows' share and is still far past the
    # failing limit.
    half = np.random.default_rng(5).standard_normal(100)
    linear = np.concatenate([half, -half])
    pattern = _pattern(100)
    largest = set(np.argsort(np.abs(half))[-2:].tolist())
    failed = np.array([direction in largest for _, direction in pattern])
    reading = _read(
        linear[~failed],
        1.5 * linear[~failed],
        [row for row, out in zip(pattern, failed, strict=True) if not out],
        censored_linear=linear[failed],
        censored_pattern=[row for row, out in zip(pattern, failed, strict=True) if out],
    )
    assert reading["corrected"] == pytest.approx(1.5)
    assert FAIL_LIMIT < reading["lower"] < 1.5
    assert _decide(reading["corrected"], reading["lower"], reading["upper"]) == (
        True,
        True,
        False,
    )


def _fail_the_first_re_solves(monkeypatch, count):
    """Report the first `count` re-solves as non-converged, leaving their values untouched."""
    real_batched = d.solve_exact_perturbations_batched
    real_serial = d.solve_exact_perturbation
    still_to_fail = [count]

    def fail_the_first_few(row):
        if still_to_fail[0] > 0:
            still_to_fail[0] -= 1
            return dict(row, converged=False)
        return row

    monkeypatch.setattr(
        d,
        "solve_exact_perturbations_batched",
        lambda *args, **kwargs: [
            fail_the_first_few(row) for row in real_batched(*args, **kwargs)
        ],
    )
    monkeypatch.setattr(
        d,
        "solve_exact_perturbation",
        lambda *args, **kwargs: fail_the_first_few(real_serial(*args, **kwargs)),
    )


def _run(check, g_tilde, stacks, B, V_hat):
    if check == "multiplier_bootstrap":
        return _bootstrap(g_tilde, stacks, B, V_hat)
    return _exact_check(
        g_tilde,
        stacks,
        B,
        V_hat,
        num_exact_directions=60,
        quantile_shift_tolerance_se=1e6,
    )


@pytest.mark.parametrize(
    "check", ["multiplier_bootstrap", "exact_nonlinear_perturbation"]
)
def test_both_checks_hand_the_gate_their_failed_trials(check, monkeypatch):
    # An affine run with three re-solves reported failed. The converged trials still read
    # exactly 1, and so does the upper bound; the lower bound is under 1 because the three
    # failed trials' linear predictions are in its denominator and nothing of theirs is in its
    # numerator. Before the floor it read exactly 1 too.
    stacks, B, V_hat = _scalar_inputs()
    _fail_the_first_re_solves(monkeypatch, 3)
    result = _run(check, _affine, stacks, B, V_hat)
    metrics = result.metrics
    assert metrics["num_trials"] - metrics["num_converged_trials"] == 3
    assert metrics["se_ratio_corrected_by_target"]["theta_0"] == pytest.approx(
        1.0, abs=1e-6
    )
    assert metrics["se_ratio_corrected_upper_by_target"]["theta_0"] == pytest.approx(
        1.0, abs=1e-6
    )
    assert 0.9 < metrics["se_ratio_corrected_lower_by_target"]["theta_0"] < 0.999
    assert not (metrics["se_ratio_warned"] or metrics["se_ratio_conservative"])
    # Too many failures for a pass to stand, and none of it is an SE-ratio finding.
    assert result.status == CheckStatuses.INDETERMINATE
    assert metrics["failure_drivers"] == [] and metrics["warning_drivers"] == []


@pytest.mark.parametrize(
    "check", ["multiplier_bootstrap", "exact_nonlinear_perturbation"]
)
def test_a_failing_se_ratio_stands_beside_failed_re_solves(check, monkeypatch):
    stacks, B, V_hat = _scalar_inputs()
    _fail_the_first_re_solves(monkeypatch, 3)
    result = _run(check, _spreading_map(1.40, V_hat), stacks, B, V_hat)
    assert result.status == CheckStatuses.FAILED
    assert result.metrics["failure_drivers"] == ["se_ratio_above"]
    assert result.metrics["se_ratio_corrected_lower_by_target"]["theta_0"] > FAIL_LIMIT
    (message,) = [w for w in result.warnings if "sandwich SE" in w]
    assert "above its failure limit 1.12" in message


def test_a_warned_se_ratio_is_reported_when_failed_re_solves_leave_the_check_undecided(
    monkeypatch,
):
    # Three failed re-solves make the bootstrap INDETERMINATE. The warning-tier finding on the
    # rest is still recorded and still stated.
    stacks, B, V_hat = _scalar_inputs()
    _fail_the_first_re_solves(monkeypatch, 3)
    result = _bootstrap(_spreading_map(1.12, V_hat), stacks, B, V_hat)
    assert result.status == CheckStatuses.INDETERMINATE
    assert result.metrics["warning_drivers"] == ["se_ratio_above"]
    assert result.metrics["failure_drivers"] == []
    (message,) = [w for w in result.warnings if "sandwich SE" in w]
    assert "above its warning limit 1.04" in message


# ---------------------------------------------------------------------------
# 8. Two passes. The suite runs the bootstrap at num_bootstrap_draws and, when that pass's
#    draws leave a question open, again at num_bootstrap_confirmation_draws, and reports the
#    second run. A finding needs a confident bound, which 100 draws often cannot give; a run
#    with nothing to find reads the same at either size and should not pay for the larger one.
# ---------------------------------------------------------------------------

_PASS_METRICS = ("num_passes", "second_pass_reason", "first_pass")


def _in_passes(g_tilde, stacks, B, V_hat, **config):
    return d.check_multiplier_bootstrap_in_passes(
        g_tilde,
        jnp.zeros(1),
        np.zeros(1),
        d.factor_bread(B),
        stacks,
        stacks.shape[0],
        np.eye(1),
        ["theta_0"],
        V_hat,
        d.DiagnosticConfig(nonlinear_solver_max_iterations=200, **config),
    )


def _first_pass(status, ratio=1.0, failed=(), warned=()):
    """A first pass with these failure and warning drivers and this estimated SE ratio."""
    return d.CheckResult(
        name="multiplier_bootstrap",
        status=status,
        metrics={
            "se_ratio_corrected_by_target": {"theta_0": ratio},
            "failure_drivers": list(failed),
            "warning_drivers": list(warned),
        },
    )


@pytest.mark.parametrize("distribution", ["rademacher", "mammen", "gaussian"])
def test_a_larger_sample_of_draws_begins_with_the_smaller_one(distribution):
    # What makes the second pass the first pass continued: at one seed, the 400 draws start
    # with the 100.
    stacks, B, _ = _scalar_inputs()
    bread = d.factor_bread(B)
    small = d.sample_multiplier_perturbations(stacks, bread, 50, 100, 7, distribution)
    large = d.sample_multiplier_perturbations(stacks, bread, 50, 400, 7, distribution)
    for of_small, of_large in zip(small, large, strict=True):
        np.testing.assert_array_equal(np.asarray(of_small), np.asarray(of_large)[:100])


@pytest.mark.parametrize(
    "first_pass, expected",
    [
        # Clean: nothing reported and the estimate inside the limits.
        (_first_pass(CheckStatuses.PASSED, 1.0), ""),
        (_first_pass(CheckStatuses.PASSED, WARN_LIMIT), ""),
        (_first_pass(CheckStatuses.PASSED, CONSERVATIVE_LIMIT), ""),
        # Nothing reported, but the estimate is past a limit its bound did not reach.
        (_first_pass(CheckStatuses.PASSED, 1.06), "past the warning limit 1.04"),
        (_first_pass(CheckStatuses.PASSED, 1.20), "past the warning limit 1.04"),
        (_first_pass(CheckStatuses.PASSED, 0.80), "under the conservative limit 0.849"),
        # A finding at either tier from any gate that reads the draws.
        (
            _first_pass(CheckStatuses.WARNING, 1.08, warned=["se_ratio_above"]),
            "reported se_ratio_above",
        ),
        (
            _first_pass(CheckStatuses.WARNING, 0.8, warned=["se_ratio_below"]),
            "reported se_ratio_below",
        ),
        (
            _first_pass(CheckStatuses.WARNING, 1.0, warned=["wald_width"]),
            "reported wald_width",
        ),
        (
            _first_pass(
                CheckStatuses.FAILED,
                1.3,
                failed=["se_ratio_above"],
                warned=["mean_shift"],
            ),
            "reported se_ratio_above, mean_shift",
        ),
        # ... including beside failed re-solves, whatever they made of the status.
        (
            _first_pass(CheckStatuses.INDETERMINATE, 1.08, warned=["se_ratio_above"]),
            "reported se_ratio_above",
        ),
        (
            _first_pass(
                CheckStatuses.FAILED, 1.3, failed=["solver_fragility", "se_ratio_above"]
            ),
            "reported se_ratio_above",
        ),
        # Failed re-solves alone are not a question about the draws: too many to pass, ...
        (_first_pass(CheckStatuses.INDETERMINATE, 1.0), ""),
        # ... confirmed fragility, ...
        (_first_pass(CheckStatuses.FAILED, 1.0, failed=["solver_fragility"]), ""),
        # ... or an ensemble too thin to read.
        (_first_pass(CheckStatuses.INDETERMINATE, math.nan), ""),
    ],
)
def test_when_the_second_pass_is_taken(first_pass, expected):
    reason = d._bootstrap_second_pass_reason(first_pass, CONFIG)
    assert (expected in reason) if expected else (reason == "")


@pytest.mark.parametrize("confirmation_draws", [0, 100])
def test_a_second_pass_no_larger_than_the_first_is_off(confirmation_draws):
    config = dataclasses.replace(
        CONFIG, num_bootstrap_confirmation_draws=confirmation_draws
    )
    for first_pass in (
        _first_pass(CheckStatuses.FAILED, 1.3, failed=["se_ratio_above"]),
        _first_pass(CheckStatuses.PASSED, 1.06),
    ):
        assert d._bootstrap_second_pass_reason(first_pass, config) == ""


def test_a_clean_first_pass_is_the_result():
    stacks, B, V_hat = _scalar_inputs()
    for g_tilde in (_affine, _spreading_map(1.02, V_hat)):
        result = _in_passes(g_tilde, stacks, B, V_hat)
        assert result.status == CheckStatuses.PASSED
        assert result.metrics["num_passes"] == 1
        assert result.metrics["second_pass_reason"] == ""
        assert result.metrics["num_draws"] == CONFIG.num_bootstrap_draws == 100
        assert "first_pass" not in result.metrics
        assert result.message == ""


@pytest.mark.parametrize("seed", [0, 1])
def test_the_second_pass_is_the_check_at_the_larger_size(seed):
    # A true ratio of 1.16 costs four points of coverage. The first 100 draws can only warn at
    # these seeds; all 400 fail it. The result is exactly check_multiplier_bootstrap at 400
    # draws, with the first pass kept beside it.
    stacks, B, V_hat = _scalar_inputs()
    g_tilde = _spreading_map(1.16, V_hat)
    result = _in_passes(g_tilde, stacks, B, V_hat, random_seed=seed)
    first = _bootstrap(g_tilde, stacks, B, V_hat, random_seed=seed)
    assert first.status == CheckStatuses.WARNING
    at_400 = d.check_multiplier_bootstrap(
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
            num_bootstrap_draws=400,
            nonlinear_solver_max_iterations=200,
            random_seed=seed,
        ),
    )
    assert result.status == at_400.status == CheckStatuses.FAILED
    assert result.warnings == at_400.warnings
    assert result.criteria == at_400.criteria
    assert {
        key: value for key, value in result.metrics.items() if key not in _PASS_METRICS
    } == at_400.metrics
    assert result.metrics["num_draws"] == CONFIG.num_bootstrap_confirmation_draws == 400
    assert result.metrics["num_passes"] == 2
    reason = result.metrics["second_pass_reason"]
    assert reason == "reported " + ", ".join(first.metrics["warning_drivers"])
    kept = result.metrics["first_pass"]
    assert kept["status"] == CheckStatuses.WARNING
    assert kept["num_draws"] == 100
    assert "se_ratio_above" in kept["warning_drivers"]
    for key in (
        "warning_drivers",
        "failure_drivers",
        "se_ratio_corrected_by_target",
        "se_ratio_corrected_lower_by_target",
        "se_ratio_corrected_upper_by_target",
    ):
        assert kept[key] == first.metrics[key]
    assert result.message == (
        f"Second pass: the first 100 draws {reason}, so the check was run again with 400 "
        "draws, the first 100 among them, and that run is the one reported here."
    )


def test_a_failure_the_first_hundred_draws_got_by_chance_does_not_survive_the_rest():
    # REGRESSION, in miniature, for the run that prompted the second pass: a true ratio of
    # 1.12, at the failing limit and not past it. At this seed the first 100 draws read 1.16
    # with a bound of 1.119, over the limit of 1.116 by 0.003, and the run was INVALID. The 400
    # draws that begin with those 100 read 1.13 with a bound of 1.109: a caveat.
    stacks, B, V_hat = _scalar_inputs()
    g_tilde = _spreading_map(1.12, V_hat)
    first = _bootstrap(g_tilde, stacks, B, V_hat, random_seed=29)
    assert first.status == CheckStatuses.FAILED
    assert first.metrics["failure_drivers"] == ["se_ratio_above"]
    assert (
        _report({"multiplier_bootstrap": first}).verdict == DiagnosticVerdicts.INVALID
    )

    result = _in_passes(g_tilde, stacks, B, V_hat, random_seed=29)
    assert result.metrics["num_passes"] == 2
    assert result.metrics["first_pass"]["status"] == CheckStatuses.FAILED
    assert result.status == CheckStatuses.WARNING
    assert result.metrics["failure_drivers"] == []
    assert result.metrics["warning_drivers"] == ["se_ratio_above"]
    lower = result.metrics["se_ratio_corrected_lower_by_target"]["theta_0"]
    assert WARN_LIMIT < lower < FAIL_LIMIT
    report = _report({"multiplier_bootstrap": result})
    assert report.verdict == DiagnosticVerdicts.CERTIFIED
    assert "CAVEAT: multiplier_bootstrap" in _next_step_text(report)


def test_an_estimate_past_a_limit_takes_the_second_pass_without_a_finding():
    # The first 100 draws report nothing -- the bound is short of the warning limit -- but put
    # the ratio at 1.06, past it. That leaves a question open. The second pass has the
    # confidence the first lacked, and warns.
    stacks, B, V_hat = _scalar_inputs()
    g_tilde = _spreading_map(1.06, V_hat)
    first = _bootstrap(g_tilde, stacks, B, V_hat)
    assert first.status == CheckStatuses.PASSED
    assert first.metrics["se_ratio_corrected_by_target"]["theta_0"] > WARN_LIMIT
    assert first.metrics["se_ratio_corrected_lower_by_target"]["theta_0"] < WARN_LIMIT

    result = _in_passes(g_tilde, stacks, B, V_hat)
    assert result.metrics["num_passes"] == 2
    assert (
        "estimated the SE ratio of theta_0 at 1.06, past the warning limit 1.04, without "
        "the confidence to report it" in result.metrics["second_pass_reason"]
    )
    assert result.metrics["first_pass"]["status"] == CheckStatuses.PASSED
    assert result.status == CheckStatuses.WARNING
    assert result.metrics["warning_drivers"] == ["se_ratio_above"]
    assert result.metrics["second_pass_reason"] in result.message


def test_failed_re_solves_alone_do_not_bring_a_second_pass(monkeypatch):
    # Three failed re-solves in 200 make the bootstrap INDETERMINATE on an exactly linear run.
    # That is a statement about the solver, which the first pass has already made; the draws
    # that did converge raise no question, so the first pass is the result.
    stacks, B, V_hat = _scalar_inputs()
    _fail_the_first_re_solves(monkeypatch, 3)
    result = _in_passes(_affine, stacks, B, V_hat)
    assert result.status == CheckStatuses.INDETERMINATE
    assert result.metrics["failure_drivers"] == []
    assert result.metrics["warning_drivers"] == []
    assert result.metrics["num_passes"] == 1
    assert result.metrics["num_draws"] == 100
    assert result.message == ""


def test_a_finding_beside_failed_re_solves_still_brings_the_second_pass(monkeypatch):
    stacks, B, V_hat = _scalar_inputs()
    _fail_the_first_re_solves(monkeypatch, 3)
    result = _in_passes(_spreading_map(1.12, V_hat), stacks, B, V_hat)
    assert result.metrics["num_passes"] == 2
    assert result.metrics["first_pass"]["status"] == CheckStatuses.INDETERMINATE
    assert result.metrics["first_pass"]["warning_drivers"] == ["se_ratio_above"]
    assert result.metrics["second_pass_reason"] == "reported se_ratio_above"
    assert result.metrics["num_draws"] == 400


def test_with_the_second_pass_off_the_first_pass_is_the_result():
    stacks, B, V_hat = _scalar_inputs()
    result = _in_passes(
        _spreading_map(1.30, V_hat),
        stacks,
        B,
        V_hat,
        num_bootstrap_confirmation_draws=0,
    )
    assert result.status == CheckStatuses.FAILED
    assert result.metrics["num_passes"] == 1
    assert result.metrics["num_draws"] == 100
    assert "first_pass" not in result.metrics


def test_the_suite_runs_the_bootstrap_in_passes():
    stacks, B, V_hat = _scalar_inputs()
    n = stacks.shape[0]
    M_hat = V_hat * n

    def suite(g_tilde, **config):
        return d.run_diagnostic_suite(
            g_tilde,
            jnp.zeros(1),
            B,
            M_hat,
            V_hat,
            stacks,
            beta_dim=0,
            theta_dim=1,
            num_subjects=n,
            config=d.DiagnosticConfig(
                num_directions=10,
                multiplier_bootstrap="always",
                nonlinear_solver_max_iterations=200,
                **config,
            ),
        )

    clean = suite(_affine)
    assert clean.monte_carlo_counts["num_bootstrap_passes"] == 1
    assert clean.monte_carlo_counts["num_bootstrap_draws_executed"] == 100
    assert clean.monte_carlo_counts["num_bootstrap_confirmation_draws"] == 400

    flagged = suite(_spreading_map(1.30, V_hat))
    bootstrap = flagged.check_results["multiplier_bootstrap"]
    assert bootstrap.metrics["num_passes"] == 2
    assert bootstrap.metrics["first_pass"]["status"] == CheckStatuses.FAILED
    assert bootstrap.status == CheckStatuses.FAILED
    assert flagged.monte_carlo_counts["num_bootstrap_passes"] == 2
    assert flagged.monte_carlo_counts["num_bootstrap_draws_executed"] == 400
    assert flagged.monte_carlo_counts["num_bootstrap_draws"] == 100
    assert flagged.verdict == DiagnosticVerdicts.INVALID
    # The summary says a second pass was taken, on the bootstrap's row.
    summary = " ".join(d.format_diagnostic_summary(flagged).split())
    assert "Second pass: the first 100 draws reported se_ratio_above" in summary


# Rates for the two passes, on ensembles of 400 antithetic pairs whose first 100 are the first
# pass -- as in the check, where the larger sample begins with the smaller one.

NUM_TWO_PASS_ENSEMBLES = 60


def _two_pass_rates(resolve, num_ensembles=NUM_TWO_PASS_ENSEMBLES, first=100, full=400):
    """
    Shares of ensembles, as a dict: "second_pass"; the two passes' "failed", "warned" (either
    tier) and "conservative"; the same for all `full` pairs read on every ensemble ("flat_...");
    and "first_failed", the first pass's own failures.
    """
    first_rows = np.concatenate([np.arange(first), full + np.arange(first)])
    names = ("warned", "failed", "conservative")
    counts = dict.fromkeys(
        ("second_pass", "first_failed", *names, *(f"flat_{name}" for name in names)), 0
    )
    for seed in range(num_ensembles):
        rng = np.random.default_rng(10_000 + seed)
        linear = rng.standard_normal(full)
        extra = rng.standard_normal(full)
        linear, extra = (
            np.concatenate([linear, -linear]),
            np.concatenate([extra, -extra]),
        )
        resolved = resolve(linear, extra)
        at_first = _read(
            linear[first_rows], resolved[first_rows], _pattern(first), seed=seed
        )
        at_full = _read(linear, resolved, _pattern(full), seed=seed)
        found_first = _decide(
            at_first["corrected"], at_first["lower"], at_first["upper"]
        )
        found_full = _decide(at_full["corrected"], at_full["lower"], at_full["upper"])
        warned, failed, conservative = found_first
        status = (
            CheckStatuses.FAILED
            if failed
            else CheckStatuses.WARNING
            if warned or conservative
            else CheckStatuses.PASSED
        )
        first_pass = _first_pass(
            status,
            at_first["corrected"],
            failed=["se_ratio_above"] if failed else [],
            warned=[
                *(["se_ratio_above"] if warned and not failed else []),
                *(["se_ratio_below"] if conservative else []),
            ],
        )
        second_pass = bool(d._bootstrap_second_pass_reason(first_pass, CONFIG))
        final = found_full if second_pass else found_first
        counts["second_pass"] += second_pass
        counts["first_failed"] += failed
        for name, fired, fired_flat in zip(names, final, found_full, strict=True):
            counts[name] += fired
            counts[f"flat_{name}"] += fired_flat
    return {key: count / num_ensembles for key, count in counts.items()}


@pytest.mark.parametrize(
    "resolve",
    [lambda linear, extra: linear, _wider(1.02), _narrower(0.95), _narrower(0.90)],
)
def test_linear_and_nearly_linear_runs_never_pay_for_a_second_pass(resolve):
    rates = _two_pass_rates(resolve)
    assert rates["second_pass"] == 0.0
    assert rates["warned"] == rates["failed"] == rates["conservative"] == 0.0


@pytest.mark.parametrize(
    "resolve, least_failed, most_first_failed",
    [
        # Measured on 300 ensembles: the two passes fail 85%, 100%, 92%; the first pass alone
        # 28%, 72%, 46%.
        (_wider(1.16), 0.70, 0.45),
        (_wider(1.20), 0.97, 0.85),
        (_noisier(0.7), 0.80, 0.62),
    ],
)
def test_the_two_passes_fail_a_real_excess_as_often_as_the_larger_size_alone(
    resolve, least_failed, most_first_failed
):
    rates = _two_pass_rates(resolve)
    assert rates["failed"] >= least_failed
    assert rates["failed"] == rates["flat_failed"]
    assert rates["first_failed"] <= most_first_failed
    assert rates["second_pass"] >= 0.98


def test_the_two_passes_call_a_wide_se_conservative_as_often_as_the_larger_size_alone():
    # Measured on 300 ensembles at a true ratio of 0.80: 99% in two passes, 100% at 400 draws
    # throughout, 87% on the first pass alone.
    rates = _two_pass_rates(_narrower(0.80))
    assert rates["conservative"] >= 0.93
    assert rates["flat_conservative"] - rates["conservative"] <= 0.04


@pytest.mark.parametrize(
    "resolve",
    [
        _wider(1.05),
        _wider(1.08),
        _wider(1.12),
        _wider(1.30),
        _narrower(0.85),
        _noisier(0.3),
        _noisier(0.5),
    ],
)
def test_the_two_passes_never_add_a_finding_the_larger_size_would_not_make(resolve):
    # The second pass IS the larger size, and a clean first pass reports nothing, so every
    # finding of the two passes is one the larger size makes on the same draws.
    rates = _two_pass_rates(resolve, num_ensembles=40)
    for name in ("warned", "failed", "conservative"):
        assert rates[name] <= rates[f"flat_{name}"]
