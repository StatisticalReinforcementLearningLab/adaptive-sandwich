# 0002. Cluster experiment plan for calibrating enforced diagnostic thresholds

- Status: Wave 2 complete; results and consequent decisions recorded below (2026-08-29).
  Both follow-ups (undercoverage hunt, bootstrap validation) are COMPLETE -- see "Round-2
  results" below (2026-09-01)
- Date: 2026-08-27
- Ticket: ADS-142

## Context

`lifejacket.diagnostics` (see `docs/diagnostics.md`) ships a layered suite of checks, most of
which now run by default (`b28200d` turned on all but the most expensive). Every numeric
tolerance in `DiagnosticConfig` (`nonlinear_correction_tolerance_se=0.10`,
`root_error_tolerance_se=0.01`, `se_distortion_tolerance=0.05`,
`influence_n_eff_min_floor`/`influence_n_eff_min_fraction`/`influence_p_max_tolerance` in
`check_influence_concentration` (recently promoted from hardcoded literals to overridable fields,
same defaults), etc.) is documented as an
"engineering tolerance, not a theorem-derived critical value, unless a particular deployment has
calibrated them against repeated runs of its own simulator." None of them have actually been
calibrated yet.

(As written in 2026-08-27 that sentence named `lifejacket.simulator_calibration`, a module
offering a generic harness for exactly this: the caller supplied a `replay_fn`, it ran held-out
replays and issued a Clopper-Pearson certificate. It was removed on 2026-09-01 — nothing in the
package called it, and its certificate silently assumed the caller's holdout seeds were unique
and disjoint from the training seeds, so a deterministic `replay_fn` could issue a strong-looking
bound from a single independent replay. Its removal does not affect this plan: what the tolerances
need is repeated experiments against known ground truth, which is what the cluster grids below
actually provide, with or without a helper class to wrap them.) This plan designs a cluster experiment, using `adjusted-sandwich-user`'s existing
SLURM infrastructure, to do that — and separately, to decide which checks are strong enough to
actually *gate* the classification (vs. only surface a warning) once calibrated.

**Scope for this round:** `a_{j,l}` (`check_local_nonlinearity`), `n_eff`/`p_max`
(`check_influence_concentration`), and `se_distortion_tolerance`/`rank_tolerance`
(`check_bread_stability`) — the three checks that are both on-by-default and have a numeric
tolerance a caller could plausibly want enforced. `check_root_and_implementation` is excluded
(it's a correctness/solve-residual check, not a statistical calibration question).
`check_exact_nonlinear_perturbations`/`check_jacobian_drift` stay opt-in/expensive and are used
here only as an *instrument* (Track A below), not as a calibration target themselves.

**A note on `_combine_classification`:** today, a `WARNING` status (which is all `a_{j,l}` and
`check_influence_concentration` can ever produce) never changes the returned classification away
from `locally_supported` — only `FAILED`/`INDETERMINATE` do. So calibrating these tolerances is
necessary but not sufficient for "enforcing" them; actually gating on them is a follow-up code
change to `diagnostics.py`'s status logic, to be made *after* this experiment produces numbers,
not before. This plan only produces the calibration data.

## Two independent validation tracks

These three checks split into two genuinely different validation problems, and conflating them
would make the design worse.

### Track A — `a_{j,l}` vs. the exact nonlinear check (no ground truth needed)

`check_exact_nonlinear_perturbations` measures the *same thing* `a_{j,l}` approximates
(SE-ratio distortion, mean shift, quantile shift) but exactly, via continuation, rather than via a
one-step Taylor correction — `docs/diagnostics.md` already calls it out as the thing that
"supersedes the cheap `a_{j,l}` when available." That means Track A needs **no repeated-sampling
ground truth and no notion of a true theta\***: on a single simulated dataset, run both checks and
ask whether the cheap check's pass/fail at a candidate threshold agrees with what the expensive
check says is actually true.

Mechanics: one array task = one simulated dataset (one seed), diagnostics run with
`compute_exact_nonlinear_roots=True` and `num_exact_directions>=300` (the value
`docs/diagnostics.md` says is needed for the exact check's own ~1% Clopper-Pearson bound). From
the resulting `diagnostic_report.pkl`, pull `local_nonlinearity`'s per-radius `a_by_target`
quantiles and `exact_nonlinear_perturbation`'s `se_ratios`/`mean_shift_se`/`quantile_shifts_se`.
Define the exact check's own "material distortion" condition (`se_ratios` outside `[0.95, 1.05]`,
or `mean_shift_se`/`quantile_shift` above `0.10`) as the answer key, and, offline, sweep candidate
`nonlinear_correction_tolerance_se` values against it to get a false-negative-rate curve (cheap
check says fine, exact check says it isn't) with a Clopper-Pearson upper bound at each candidate
threshold, reusing `clopper_pearson_upper_bound` directly (it lived in `simulator_calibration`
when this was written; that module was removed on 2026-09-01 and the helper now lives in
`lifejacket.helper_functions`).

This needs real variation in *how nonlinear* the estimating equation actually is across scenario
cells — a grid where every cell is comfortably linear can't calibrate anything.

### Track B — influence-concentration / bread-stability vs. coverage (needs ground truth)

`n_eff`/`p_max` and `se_distortion_tolerance` are claims about the actual sampling distribution
across repeated realizations of the same design, not about one dataset — Track A's trick doesn't
apply. This needs real coverage: many replicate seeds per scenario cell, a definition of ground
truth theta\* for that cell, and per-replicate coverage indicators correlated against each
replicate's `n_eff`/`p_max`/`se_distortion` values, swept the same ROC-style way as Track A.

**Added scope: does `bread_stability`'s existing `indeterminate` deserve a `failed` tier?**
`check_bread_stability` can only ever return `passed` or `indeterminate` today — it has no path to
`failed` at all (`numerical_sensitivity_max_relative_se_change > se_distortion_tolerance` sets
`indeterminate`, never anything stronger). Whether a *more severe* SE-sensitivity value should
instead mean "this is actually wrong" rather than merely "we can't tell" is exactly a coverage
question: sweep a second, higher candidate threshold on `numerical_sensitivity_max_relative_se_change`
against the same per-replicate coverage indicators used for `n_eff`/`p_max`, and check whether
crossing it actually predicts coverage failure (as opposed to just "very fragile but still fine").
If it does, that's the calibrated severity level to gate `failed` on; if it doesn't, the current
`indeterminate`-only ceiling is already the right answer and shouldn't be hardened further.

**Ground truth (per your steer):** use both of the following, and treat their agreement as a
go/no-go gate before trusting either:

1. **Cross-replicate Monte Carlo mean**, at the *same* `n`/`T` as the test cell — run a large pool
   of independent seeds, average `theta_hat` across the pool. Simplest version uses the same pool
   for both the mean and the per-replicate coverage test (standard simulation-study practice,
   slightly optimistic if the pool is small); if you want strict separation instead, split the
   pool in half.
2. **Large-`n`, same-`T` surrogate** — a separate run (or small MC-averaged handful) at much larger
   `n`, *same* `T` — per your note that the asymptotic theory is fixed-`T`, `n -> infinity`, `T`
   should not be increased alongside `n`.
3. **Consistency check (not optional):** compare (1) and (2) for at least one scenario cell before
   trusting either downstream. You've already observed the result sometimes depends on `n`, which
   is exactly the thing that would break using either as "the" ground truth silently. If the two
   estimates disagree by more than the test-cell's own sampling SE, that's a finding to report and
   investigate — e.g. whether this deployment family's theta\* is genuinely `n`-dependent in a way
   the fixed-`T` asymptotics don't capture — not something to average over or paper past.

## Scenario grid

Both tracks reuse `rl_study_simulation.py`'s existing misspecification knobs (already exposed by
`adjusted-sandwich-user`'s `run_and_analysis_parallel_synthetic.sh` and already used for a
similar "stress the estimator" sweep in `synthetic_blowup_cases.sh`):

| Axis | Knob | Values to span |
| --- | --- | --- |
| Scale | `--n` | e.g. 50, 100, 500, 1000 (Track A); a couple of representative values (Track B, cost-limited) |
| Adaptivity / nonlinearity | `--steepness` | 0.5, 1.0, 5.0 |
| Structural misspecification | `--synthetic_mode` | `no_effect`, `delayed_1_action_dosage`, `delayed_5_action_dosage`, `delayed_1_dosage_paper` (true effect enters somewhere the fitted model doesn't expect) |
| Noise scale | `--synthetic_reward_noise_var` | 1, 10, 100 |
| Regularization / adaptivity damping | `--lambda_` | default, and a "huge regularization" cell (500.0), mirroring `synthetic_blowup_cases.sh`'s own framing of that as a deliberate adjusted-sandwich stress test |
| Noise structure | `--err_corr` | `time_corr`, `independent` |

Track A: full or near-full grid x ~20-50 seeds per cell (seeds don't need to share a ground truth,
each is an independent (cheap-check, exact-check) pair for the ROC curve — more is better, cost
permitting).

Track B: a **small** number of representative cells (e.g. 2-4 combinations spanning "easy" and
"hard"), each needing a much bigger seed pool (see resourcing below) — do not run this at the full
Track A grid's cardinality, the replicate multiplier makes that prohibitive.

## Cluster mechanics (`adjusted-sandwich-user`)

- Base job: `run_and_analysis_parallel_synthetic.sh` (already the right simulator — has all the
  misspecification knobs above, already passes `--run_diagnostics`/`--diagnostic_config_pickle`
  through to `lifejacket analyze`). One array task = one seed, `SLURM_ARRAY_TASK_ID` already used
  as `--parallel_task_index`.
- Grid submission: follow `paper_simulation_cases.sh`/`synthetic_blowup_cases.sh`'s existing
  pattern — a new driver script with one `sbatch --array=1-K ...` line per scenario cell, K =
  seeds-per-cell (small for Track A, large for Track B).
- Two pickled `DiagnosticConfig`s, generated by `make_diagnostic_configs.py` and passed via each
  cell's `--diagnostic_config_pickle`:
  - Track A config: `compute_exact_nonlinear_roots=True`, `num_exact_directions=50` (not the
    `>=300` that would give the exact check's own tightest ~1% Clopper-Pearson bound on any
    *individual* replicate — deliberately looser here, since this run's informativeness comes
    from the volume of independent (cheap-check, exact-check) pairs pooled across ~6800
    replicates, not from any single replicate's own bound being maximally tight; revisit if the
    pooled analysis turns out to need tighter per-replicate bounds after all).
  - Track B config: defaults (`compute_exact_nonlinear_roots` stays `False` — Track B doesn't
    need it and it would make each of the many replicates far more expensive for no purpose).
- Output convention: reuse the existing
  `/n/netscratch/murphy_lab/Lab/nclosser/adjusted_sandwich_simulation_results/${SLURM_ARRAY_JOB_ID}/${SLURM_ARRAY_TASK_ID}/`
  layout, so `diagnostic_report.pkl`/`analysis.pkl` land where they already do.
- Driver scripts: `ads142_track_a.sh` (4 cells x 1700 seeds = 6800 tasks) and `ads142_track_b.sh`
  (3 cells x (1000 @ n=100 + 30 @ n=10000) = 3090 tasks), both in `adjusted-sandwich-user`. Sized
  together to total 9890 — under a hard 10k-submitted-at-once ceiling on this account.

**Blocking prerequisite, found while investigating this — resolved, but not the way this section
originally proposed.** All four `run_and_analysis_parallel_*.sh` scripts did `pip install -r
requirements.txt`, but that file had been deleted from `adjusted-sandwich-user` in the local uv
migration (`461b3ab`) and never replaced in the cluster scripts. Rather than switching the cluster
itself to `uv` (which would have needed confirming the cluster's module setup can actually run it
— never resolved), the fix followed an already-proven pattern from another project
(`cosmobench_sur_lab`): a real, checked-in `requirements.txt` with `-e ../adaptive-sandwich` (pip's
native local-editable-install syntax, not a uv construct) plus the same pins already in
`pyproject.toml`, so the existing plain pip/venv cluster flow works completely unmodified. This
means `adaptive-sandwich` itself now also needs to be deployed to the cluster, as a sibling
directory — a new `deploy.sh` was added there (mirroring `adjusted-sandwich-user/deploy.sh`'s
exact rsync pattern) targeting `/n/home08/nclosser/adaptive-sandwich/`. Confirmed working via a
real small end-to-end job. One consequence worth flagging: `deploy.sh` rsyncs whatever's on disk,
uncommitted changes included — no `git push`/merge was needed to get today's changes onto the
cluster, but any further local edits need a re-deploy before they reach it.

## Aggregation

`collect_existing_analyses.py` (the existing aggregator) never reads `diagnostic_report.pkl` at
all today — it only rolls up `analysis.pkl`/`debug_pieces.pkl` into terminal plots, no
CSV/DataFrame export. Needed for this experiment: a new small aggregator (can reuse its
`glob.glob(input_glob)` + per-file load-and-discard skeleton) that, per array task, pulls the
scenario parameters (from the output-folder-name convention) plus the specific fields needed for
the offline threshold sweep — `local_nonlinearity`'s per-radius `a_by_target` quantiles,
`exact_nonlinear_perturbation`'s `se_ratios`/`mean_shift_se`/`quantile_shifts_se` (Track A),
`influence_concentration`'s `n_eff`/`p_max` and `bread_stability`'s
`numerical_sensitivity_max_relative_se_change`/`target_covariance_rank_estimate` (Track B), plus
`theta_est`/`theta_variance_estimate` — into one tidy CSV/DataFrame. The actual threshold-sweep /
ROC-curve analysis happens offline, locally, against that CSV — not on the cluster.

## Analysis-plan revisions (2026-08-28, after the first submission wave)

A critical re-review of the design after the first wave surfaced one genuine flaw and several
analysis improvements. None require re-running anything — the data being collected already
supports the corrected analysis — but the analysis must follow this section, not the original
Track A/B text above, where they conflict.

1. **Track A's answer key is `a^NL` (per-direction exact-vs-linear root displacement), NOT the
   `se_ratios` band, and NOT `report.classification`.** Confirmed by direct null simulation: under
   a *perfectly linear* estimating map, the exact check's `se_ratios` are sqrt generalized
   eigenvalues of a sample covariance built from `num_exact_directions` antithetic pairs —
   effective d.o.f. J, sqrt-eigenvalue noise ~ `0.5*sqrt(2/J)` per eigenvalue, maxed over
   `dim(theta)` eigenvalues. Measured null failure rates of the `[0.95, 1.05]` gate: **100% at
   J=50** (the experiment's setting), 99.9% at 150, 98.6% at 300, still 55% at 1000. So nearly
   every Track A replicate will read `failed` on `se_ratios` regardless of actual linearity —
   pure label noise. `a^NL` has no such problem: it compares each direction's continuation-solved
   root against its own linear guess, paired, and is ~0 under linearity (confirmed ~1e-8 on the
   affine test fixture whose `se_ratios` "failed" at 0.47). The aggregator now extracts
   `a_nl_{median,p95,max}` per target; the threshold sweep for
   `nonlinear_correction_tolerance_se` runs `a_{j,l}` against `a^NL` exceedance.
   `mean_shift_se`/`quantile_shifts` remain secondary keys (they average over directions, so
   their noise shrinks with J, unlike the eigenvalue extremes).
2. **Follow-up code fix (post-experiment, deliberately not mid-flight):** the `se_ratios`
   `[0.95, 1.05]` hard-fail gate in `check_exact_nonlinear_perturbations` is miscalibrated for
   any practical `num_exact_directions` and should be replaced with J- and dim-dependent null
   quantiles (simulate the Wishart null, as above) or dropped in favor of the mean-shift/
   quantile-shift gates. Not changed now to avoid forking the running experiment's config.
3. **Track B's primary outcome is continuous variance accuracy, not binary coverage.** Per
   replicate: `log(adjusted_var_jj / empirical_var_jj)` where the empirical variance comes from
   the cell's own replicate pool. Binary 95%-coverage failures are ~Bernoulli(0.05) under the
   null (~50 events per 1000 replicates — weak power), and the blow-up phenomenon the thresholds
   exist to catch is exactly an extreme-variance-estimate phenomenon that coverage alone provably
   obscures (a paper-documented failure mode: 100% coverage with estimates 1000x too large).
   Coverage stays as the secondary outcome.
4. **Within-cell correlation analyses are required, not optional.** The influence-stress cell
   (recruit_n=10) also stresses the linearization and bucket structure, so cross-cell contrasts
   confound mechanisms; the calibration question ("does n_eff predict failure?") must be answered
   within cells across replicates, with cross-cell as supporting evidence only.
5. **Informative censoring from timeouts.** Timeouts correlate with nonlinearity (harder
   replicates take more chord-Newton iterations), so analyzing only completed tasks censors
   exactly the most-nonlinear tail — biasing the calibration optimistic. Per-cell completion
   rates must be reported alongside results; residual non-completions at the raised 8h limit are
   findings, not omissions.
6. **Null-calibration byproduct:** the easy cell's `se_ratios` distribution across ~1700
   replicates doubles as an empirical measurement of the exact check's false-positive rate at
   J=50, validating (or correcting) the Wishart prediction above with real pipeline data.
7. **n=10000 contingency:** if the memory probe shows the surrogate is impractical even at high
   `--mem`, fall back to n=2000 x 100 replicates (comparable total subject-count for the truth
   estimate, already within known-safe memory territory).
8. **n=10000 probe results and consequent large-n design (probe job 42575297, 96G, TIMEOUT at
   1h):** MaxRSS ~27 GiB on both tasks (so `--mem=48G` is right, not 16G or 96G); simulation
   ~20 min + analysis ~10 min, `analysis.pkl` written by ~40 min. The timeout happened inside
   the diagnostic suite: the action-probability reconstruction input-check alone ran **>28
   minutes without finishing** at n=10000 -- a new, standalone scalability finding about the
   default-on suite (never profiled at this scale; the n=100 cells are unaffected).
   Consequences, all applied: (a) the large-n surrogate cells run `--run_diagnostics=0` -- they
   exist only for the truth cross-check's mean theta, their diagnostics are never used by the
   analysis plan, and skipping the suite removes the walltime hazard entirely (aggregator
   updated to emit theta/se-only rows for report-less runs, `has_diagnostic_report` column
   added); (b) two bugs found in the influence-stress large-n cell as originally scripted:
   `recruit_n=10` copied verbatim from the n=100 cell would recruit only ~500 of 10000 subjects
   within T=50 -- the surrogate must scale recruitment proportionally (`recruit_n=1000`, same
   10 waves of 10%) -- and that staggering produces ~490 shape-buckets, the exact trigger for
   the local-linearization diagnostic's JIT-compile blowup (24.7 min at n=100), which runs
   regardless of `--run_diagnostics`; so that cell is probe-first (2 tasks @ 96G/4h,
   `ads142_track_b_large_n_influence_probe.sh`) before its 30-seed submission.

## Resourcing — decided

Track A's cost per cell scales with `n` and `num_exact_directions` (50 directions x up to 50
chord-Newton iterations x `continuation_steps=10`, each iteration one `g_tilde` evaluation).
Track B's per-cell cost is cheap per replicate but multiplied by however many replicates the MC
ground truth needs. Given this session's own recent history of a real OOM at oralytics scale
(see `[[project_ads139_performance_audit]]`), a *separate* smaller pilot before the real run was
considered — but a SLURM array reports timing/memory for its earliest-completing tasks well
before the whole array finishes, so `ads142_track_a.sh`/`ads142_track_b.sh` (the real runs) double
as their own pilot data; no separate smaller submission first. `--mem`/`-t` for Track A
(`20G`/`0-2:00`) are still unvalidated guesses at the time of submission — worth confirming against
the earliest-completing tasks before assuming the rest of the 6800-task array will behave the
same way. Track B's large-`n`=10000 cells (`16G`/`0-1:00`) are grounded in real prior profiling of
this exact simulator at that scale (`[[project_ads139_performance_audit]]`: `construct_classical_
and_adjusted_sandwiches` ~49s, `local_linearization_diagnostic` ~139s, no OOM); its `n`=100 cells
(`8G`/`0-0:30`) match the already-validated "medium" benchmark scale.

## Decisions made (previously "Open decisions still needed from you")

1. **The requirements.txt blocker** — resolved via the pip-editable-sibling-repo approach
   described above, not a `uv` conversion.
2. **Track B's representative cells** — 3, not the drafted 2-4: a control (`no_effect`,
   `steepness=0.5`, well-identified, should mostly `pass` — true-negative examples for the
   ROC-style curve), an influence-concentration stress cell (`delayed_1_action_dosage`,
   `steepness=5.0`, **`recruit_n=10`** — a small early-recruitment batch disproportionately
   shapes the whole policy trajectory, the mechanism most likely to actually produce low
   `n_eff`/high `p_max`), and a bread-conditioning stress cell (reusing Track A's
   `lambda_=500.0` "huge regularization" cell).
3. **Replicate pool size / same-pool vs. split-pool** — same-pool, explicitly not split: the
   same-pool optimism bias for any one replicate is `O(1/N)` (its own weight in the pool mean),
   while the pool mean's own Monte Carlo uncertainty is `O(1/sqrt(N))` — for `N` large enough to
   make the ground truth trustworthy at all, the bias is already dominated by uncertainty the
   design has to live with anyway, so split-pool would spend replicates fixing a second-order
   problem. Sizes: **1000** replicates/cell at test-`n`=100 (serves as both the truth pool and
   the coverage-test pool), **30** replicates/cell at the `n`=10000 surrogate (a single run at
   that scale already has ~10x tighter sampling noise than at `n`=100, so far fewer replicates
   give an equally tight cross-check mean — the lever here is `n`, not replicate count).
4. **Pilot vs. go straight to the real run** — went straight to the real run; see "Resourcing"
   above for why a separate pilot wasn't needed after all.

## Follow-up decisions this experiment is meant to unblock (not decided yet)

Two concrete status-logic changes to `diagnostics.py` are deliberately **not** being made now —
they're the reason this experiment exists, not a parallel task:

1. **Should `a_{j,l}` exceeding a validated threshold actually gate classification, not just
   warn?** Today it can only ever produce `WARNING` (see the `_combine_classification` note
   above), which never moves `classification` away from `locally_supported` — the only thing that
   currently escalates `local_nonlinearity` to something that gates (`indeterminate`) is the
   unrelated joint-Mahalanobis rank-deficiency condition, not the size of `a_{j,l}` itself. Once
   Track A produces a calibrated `nonlinear_correction_tolerance_se`, wiring an exceedance of it
   into a real gating status is the natural next step.
2. **Should `bread_stability`'s fragile-SE `indeterminate` escalate to `failed` past a second,
   higher threshold?** See "Added scope" under Track B above — this is now an explicit part of
   the coverage analysis, not just a hypothetical.

Both are deliberately deferred until this experiment has numbers, so neither threshold gets
hand-picked the same way we're trying to avoid for `a_{j,l}` in the first place.

## Not in scope here

- `check_exploration_and_weights`'s floor/ceiling — those are supplied by the caller from the
  deployment's real design bounds, not something a simulator sweep calibrates.
- `check_root_and_implementation` — a correctness check, not a statistical calibration target.
  Its `backward_relative_residual` sub-check *did* get a hard gate
  (`backward_residual_tolerance`, default `1e-6`), but outside this experiment entirely and for a
  different reason: it's pinned to float64 machine epsilon regardless of `B_hat`'s conditioning
  (confirmed empirically across condition numbers spanning twelve orders of magnitude), so it's a
  software-correctness smoke detector, not an engineering tolerance needing simulator data — see
  `docs/diagnostics_tutorial.md` section 5, case E.

## Results (2026-08-29, wave 2 essentially complete)

Wave 2 (jobs 42600365/375/437/439 = Track A easy/medium/hard/hard-regularized,
42600440/442/443 = Track B control/influence/bread at n=100, 42612539/40 + 42616376 = the
n=10000 truth surrogates) delivered 9,883 aggregated runs (`aggregate_ads142_results.py`;
snapshot CSVs `ads142_results*.csv` in `adjusted-sandwich-user` on the cluster). The only
losses: 7 deterministic failures in the influence cell (below), one hard-cell timeout at 8h,
and a residual handful of stragglers immaterial to any conclusion. Analysis followed the
2026-08-28 revisions section (a^NL answer key, continuous variance accuracy, within-cell
correlations).

### Track A

1. **The `se_ratios` `[0.95, 1.05]` gate failed 6,648/6,648 replicates** -- including both
   effectively-linear cells -- empirically confirming the Wishart-null prediction of revision
   #1 at full scale. Every `classification` from these runs reads `failed` and is unusable as
   a label, as anticipated.
2. **The grid came out bimodal.** The hard-regularized cell turned out to be the *most linear*
   cell (`a^NL` median 0.046, 3.6% exceedance at 0.10): huge `lambda_` *damps* adaptivity and
   *improves* bread conditioning (condition number ~56 vs. the control cell's ~1,500), so the
   intended "bread stress" never materialized anywhere in the grid -- the influence cell is the
   only true conditioning stress (up to ~1e14). Medium/hard cells saturate (100% exceedance on
   both checks; `a^NL` medians ~92 and ~4e14, the latter dominated by solver debris -- see
   finding 4).
3. **`a_{j,l}` ranks scenarios essentially perfectly and replicates poorly.** Cell-median
   ordering matches `a^NL` and true variance accuracy exactly; within-cell Spearman vs. `a^NL`
   per-replicate maxima is only 0.17-0.35. Threshold sweep on the borderline cells (n=3,400,
   answer key `a^NL > 0.10`, base rate 25%): the default 0.10 misses 67% of exceedances;
   0.05 misses 11% while flagging 54%; 0.03 misses <1% while flagging 82%. There is no good
   per-replicate operating point -- the ROC is intrinsically shallow.
4. **The exact check's continuation solver collapses exactly where the check would matter**
   (median replicate in the hard cell: ~all 100 directions non-converged; medium: ~25%), and
   the implementation fed non-converged last iterates into every ensemble statistic, which is
   where the 1e14-1e34 "a^NL" values came from. Additionally, per-replicate `a^NL` predicted
   actual per-replicate variance accuracy nowhere (|rho| <= 0.19; <= 0.06 in the cells where
   the solver was healthy). Both checks are scenario-level instruments, not per-dataset
   verdicts; `docs/diagnostics.md`'s "supersedes the cheap check" claim was wrong and has been
   revised to "corroborates at scenario level".

### Track B

5. **The mandatory ground-truth consistency gate produced its anticipated failure, in the
   bread cell**: pool mean vs. n=10000 surrogate disagree at |z| up to 33, because a *fixed*
   `lambda_=500` regularizes ~100x less at n=10000 than at n=100 -- theta* is genuinely
   n-dependent under fixed-lambda regularization, exactly the scenario the plan said to report
   rather than average over. Control passed cleanly (|z| <= 1.4); influence marginal
   (|z| <= 2.9, expected: its recruit_n mechanism cannot be scale-matched). Consequence: the
   bread and influence cells use pool-mean truth; the surrogate is valid only for control.
6. **Nowhere in the 9,883-run grid did inference become anticonservative.** Empirical coverage
   never fell below ~0.94 in any cell. Where things "fail", they fail conservative: the
   influence cell reproduced the paper's variance blow-up (median 1.6-2.2x overestimation, p95
   ~13x, 47% of replicates >2x inflated, coverage 0.94-0.98); the hard Track A cell reached
   ~70x median overestimation with ~0.99 coverage. This has a sharp implication: **no
   anticonservativeness-detecting threshold can be calibrated from this grid at all -- it
   contains zero positive examples.**
7. **`n_eff` is the strongest per-replicate signal the suite has** (within-influence-cell
   Spearman -0.56 vs. per-replicate SE inflation; p_max +0.49; bread sensitivity +0.36). At the
   default floor (`0.1*n` = 10): precision 0.73 / recall 0.59 against >2x inflation. `n_eff<5`:
   precision 0.84 / recall 0.18. `p_max>0.5` (default): fires on 2% of replicates, recall 0.04
   -- effectively inert. Bread sensitivity at a hypothetical `failed` tier (>0.20): recall 0.05.
8. **The 7 influence-cell failures are a standalone finding**: seeds where the first policy
   update (fit on ~10 subjects x 1 decision at steepness 5.0) yields NaN action probabilities,
   crashing `rl_study_simulation.py` at decision time 2 -- the algorithm itself can emit NaN
   probabilities under extreme adaptivity, before any lifejacket code runs. Deterministic per
   seed; rerunning is pointless without an algorithm-side fix. 0.7% informative censoring of
   exactly the most extreme replicates.

### Decisions taken on these results (code landed with this update)

- `check_exact_nonlinear_perturbations`: ensemble statistics now computed on **converged solves
  only**; the fixed `se_ratios` band replaced by a **simulated finite-J null band** for the
  observed converged pattern (`_simulate_perturbation_null_bands`); solver health judged on the
  observed failure fraction (the Clopper-Pearson bound made zero-failure runs read unhealthy at
  practical J); status precedence reworked so censored ensembles can FAIL trustworthily (the
  censoring is optimistic) but can only PASS into `indeterminate`.
- **New `check_multiplier_bootstrap`** (frozen-score generalized bootstrap for Z-estimators,
  reusing the continuation machinery; `docs/diagnostics.md` section 3b): the per-dataset,
  no-simulator verdict this experiment showed `a_{j,l}`/`a^NL` cannot provide. Verdict =
  per-target bootstrap-vs-sandwich SE ratios against their own simulated null band
  (self-calibrating, no engineering tolerance); above-band -> `failed` (anticonservative
  direction), re-solve fragility -> `indeterminate`, below-band -> `warning` (the conservative
  blow-up direction). `multiplier_bootstrap="auto"` uses `a_{j,l}` as the screen
  (`bootstrap_screen_a_jl_threshold=0.05`, the measured 11%-miss / 54%-flag point) -- the
  calibrated role finding 3 leaves for the cheap check.
  On the "no policy replay" concern: the stacked system *is* the replay to first order --
  multiplier perturbations propagate through the eta-equations into reconstructed action
  probabilities along exactly the path the adjusted sandwich's cross-derivative bread terms
  linearize. On representation misspecification (correction 2026-08-31, after a fair
  pushback): the *value-level* fidelity of the stacked model IS detectable from one run, and
  the input checks detect it -- each recorded eta_k must root the claimed update equations on
  the realized data (sum-to-zero per update) and the claimed policy mapping must reproduce the
  recorded action probabilities. The residual blind spot shared by sandwich and bootstrap is
  *derivative-level* fidelity: a rule that agrees at the realized trajectory but responds
  differently to perturbed data (e.g. a clip/projection inactive on the realized path) passes
  both value checks with a wrong response model. Two consequences for the trust protocol:
  (a) the sum-to-zero check needs an SE-standardized tolerance (its absolute atol=0.01 is the
  documented non-portable one that crashed wave 1's hard cell and forced
  --suppress_all_data_checks in every calibration run -- meaning the calibration evidence was
  gathered with these checks off, harmless here since the representations were correct by
  construction, but in production they are Layer 0 and must be on). DONE 2026-08-31:
  `require_estimating_functions_sum_to_zero_se_standardized` measures the residual by the
  SE-standardized displacement it induces (a_j = |(B^-1 r)_j| / SE_j over ALL stacked
  components -- a_root's construction extended beyond the theta targets, with per-update
  attribution; soft 0.01 SE / hard 0.1 SE), and `analyze_dataset` now calls it in place of the
  raw-units version. Field-validated on wave-2 debug_pieces across reward-noise variances
  1/10/100: the raw max residual grew 2e-5 -> 2e-4 -> ~5e-3 (crossing the legacy 5e-4 gate on
  healthy runs), while the standardized statistic stayed flat at 4e-6..8e-5 -- two-plus orders
  of magnitude inside tolerance at every scale. Correction 2026-09-02: the displacement
  construction was replaced by the residual's own SE, computed directly from the per-subject
  stacks (a_j = |mean_i psi_ij| / (rms_i psi_ij / sqrt(n)), same 0.01/0.1 gates). Routing
  through B^-1 and diag(V) made the check inherit the sandwich's degeneracies, all reproduced
  in unit probes: fully masked under meat-driven SE blow-ups (the U5/B_influence regime -- with
  SEs inflated 2e5x, a residual displacing estimates by 1000 raw units passed), a silent
  all-clear ("max displacement 0") when every SE collapsed to exactly zero, a ~1e138 false
  "does not sum to zero" on a denormal SE, and an abort on a singular bread. The RMS form
  consults neither matrix, so none of those regimes exist for it; it is bounded
  (a_j <= sqrt(n) by Cauchy-Schwarz) and components at or below the stack's numerical noise
  floor (RMS <= ~1.2e-5 of the largest component's; the RL smoke fixture surfaced an update-1
  component whose only nonzero values were two identical 2-ulp float32 residues reading
  exactly sqrt(2) SE) are trivially rooted rather than judged -- provably safe, since
  |r_j| <= s_j bounds any skipped residual by the floor itself. It keeps the same
  portability, since
  numerator and denominator share the reward units (toy null ~1e-15 across noise SD 1..10
  while scale-matched wrong equations read O(0.5); the 0.01/0.1 gates are carried over --
  re-validate once on the stored wave-2 debug_pieces alongside the next deploy). Known shared
  limitation, deliberately not patched: one heavy-tailed subject dominating s_j dilutes a bug
  confined to the typical subjects -- the displacement form had the identical weakness (the
  same subject dominates the meat), and that regime is owned by the influence and
  solver-health checks; (b) future work: an
  "update replay" check closing the derivative gap to first order -- perturb update-k's input
  data slightly, re-run the actual algorithm update code, compare the realized eta shift
  against the stacked model's derivative prediction.
  The frozen-score approximation differs from the textbook weighted bootstrap at the same order
  as the bootstrap's own error. Empirical falsification designed into the validation run below:
  if the approximation broke at this scale it would undershoot empirical variance in the
  influence cell specifically (where realized-eta randomness is largest).
- `a_{j,l}` deliberately does **not** gain a gating status at any threshold (deferred decision
  #1 from this ADR: answered no on the evidence of finding 3).
- `bread_stability` keeps `indeterminate` as its ceiling (deferred decision #2: answered no --
  finding 7's recall 0.05, and the blow-ups are conservative).
- `n_eff`/`p_max` defaults stay, now documented with their measured operating characteristics
  in `docs/diagnostics.md`.
- `se_distortion_tolerance` was not re-tuned: in the only cell with real variance failure its
  signal is dominated by `n_eff`, and its false-fire cost elsewhere is nil (sensitivities ~1e-4
  in healthy cells).

### Which of this plan's thresholds are still thresholds (2026-08-31)

Two of the quantities this plan named as calibration targets have since stopped being fixed
tolerances, so the corresponding parts of the Track A/B text above and of the Aggregation section
describe fields whose meaning has moved. Recorded here rather than edited into the historical
plan:

- **`mean_shift_se` is no longer judged against a fixed `0.10`.** Track A's answer key (above) and
  revision #1's "secondary keys" both treat `mean_shift_se > 0.10` as a distortion condition. The
  check now compares it against `max(simulated finite-draw null upper quantile,
  config.mean_shift_tolerance_se)` and computes it on complete antithetic pairs only, so
  `mean_shift_tolerance_se` is a practical-significance FLOOR under a self-calibrating band — the
  same treatment `se_ratios` got from finding 1, and for the same reason: at the experiment's own
  `J`, an unpaired `||mean_j(rows)||` is sampling noise of order `sqrt(chi2_dim / J)`, well above
  `0.10`. It therefore joins `se_ratios` in the "not a calibration target" column. (Under intact
  pairing the band is exactly `0` and the floor binds, so the answer key's behavior on the
  paired wave-2 configs is unchanged.)
- **`target_covariance_rank_estimate` now measures the target block, not the joint sandwich.**
  The Aggregation section lists it as a Track B field; `check_bread_stability` now computes it
  (and the new `target_covariance_dim`, plus `target_covariance_eigenvalues`) on `L @ V_hat @ L^T`
  — the theta block by default — instead of on the full joint `V_hat`, whose healthy beta blocks
  kept the rank gate unfireable at any real study scale. Wave-2 rows collected under the old
  meaning are joint-sandwich ranks; re-derive rather than pool across the change.

Neither change affects a decision recorded above: `se_distortion_tolerance` and the `n_eff`/
`p_max` defaults, the only thresholds this experiment actually settled, are untouched.

### Follow-up experiments (submitted from `adjusted-sandwich-user`)

1. **Undercoverage hunt** (`ads142_undercoverage_hunt.sh`): 5 cells x 1000 seeds deliberately
   aimed at anticonservativeness via the levers wave 2 never exercised (n=25; steepness 10 with
   0.01/0.99 clipping = importance-weight tails; `delayed_1_dosage_paper` misspecification;
   staggered recruitment x weight tails at n=50), plus one intermediate-nonlinearity Track A
   cell (1700 seeds) to fill the empty `a^NL` in (0.1, 100) region of finding 3. Pool-mean truth
   only. Either outcome is a deliverable: positive cells calibrate the thresholds that actually
   matter; a failed hunt is a robustness statement about the adjusted sandwich.
2. **Bootstrap validation** (`ads142_bootstrap_validation.sh`): 5 known-truth wave-2 cells x 50
   seeds (same seed range = identical datasets), `multiplier_bootstrap="always"`. Expected per
   cell if the method is sound: easy/control PASS with ratios ~1; medium WARNING-low (~0.82,
   the known 1.5x conservatism); hard INDETERMINATE via re-solve fragility; influence
   below-sandwich ratios tracking the known 1.6-2.2x overestimation -- the last being the
   designed empirical test of the no-replay concern.

### Round-2 results (2026-09-01): both follow-ups complete

**0. The undercoverage hunt found its positive, and it is not the one the suite can predict.**
U5 (staggered recruitment x weight-tail clips 0.05/0.95 at n=50, job 42805193) is the **first
anticonservative cell in the whole program**: coverage 0.838-0.895 against nominal 0.95. Every
other hunt arm (U1-U4) overcovered, i.e. was conservative, with log variance ratios up to +4.6.
U5's undercoverage decomposes into two mechanisms that matter very differently for the suite:

- **9.5% collapsed-SE replicates** (reported SE exactly 0, joint bread condition number ~1e12).
  These miss with certainty, and the existing gates caught **all** of them -- they read
  `indeterminate`/`failed`, never `locally_supported`. This is the mode the verdict field's
  INVALID rung keys on via the rank-deficient target covariance.
- **A residual 11.3% miss rate among the non-collapsed replicates**, and this is the hard part:
  **72 of those 82 misses read `locally_supported`**, and no signal the suite currently computes
  predicts them -- `n_eff` included. The mechanism is weight-tail truncation, which leaves the
  linearization, the bread, and the influence distribution all looking healthy.

The honest reading is that the suite reliably catches the *catastrophic* undercoverage mode and
does not catch the *subtle* one. That residual is the open calibration target; nothing in this
round closes it, and no threshold in this ADR should be read as if it did.


321 runs across 9 jobs (`ads142_validation_final.csv`). Two findings, the second of which
supersedes an earlier reading of the partial data.

**1. The no-policy-replay concern is refuted.** The influence cell at 25 draws (job 43197763)
against its own 993-replicate pool (job 42600442, identical design: `delayed_1_action_dosage`,
steepness 5.0, n=100, T=50, clips 0.1/0.9) gives bootstrap-SE-median / pool-truth-SD of
**1.05, 1.32, 0.99, 1.31** across theta_0..3 -- no systematic undershoot, which is the opposite
of what a missing policy replay predicts. On the clean cells the same ratio is 0.96-1.01. The
bootstrap is also far better behaved in the tail than the estimator it audits: its p90/median
is ~1.4x, while the sandwich's median SE of 0.047 sits against a **maximum of 1.1e4**. Below-band
flags track genuine over-inflation (flagged runs' sandwich/truth median 2.09, IQR 1.76-2.69, vs
1.59 unflagged); the 7 above-band trips track nothing real (their sandwich inflation is *lower*
than average), i.e. small-J band noise, consistent with this grid containing no anticonservative
cell.

**2. Most FAILED verdicts in the fragile cells were artifacts of a defective gate, not findings.**
The 2026-08-31 code review confirmed that the mean-shift statistic `b_L` was compared against a
fixed 0.10 with no finite-draw null band, and that its antithetic pairing -- the only thing
suppressing pure sampling noise -- is destroyed by asymmetric convergence censoring. Decomposing
what actually drove each verdict: **24 of the influence cell's 50 failures and 16 of the medium
cell's 34 were mean-shift-only, with no band violation at all.** Clean cells never misfire
(mean-shift median 0.012, max 0.031, all 200 draws converged, pairing intact). Every one of the
50 influence runs has a solver failure fraction above 10% (median 0.56, range 0.12-0.86), so
once solver-unhealthy preempts the location gate that cell reads INDETERMINATE / cannot-certify
rather than FAILED -- matching the hard cell and U5, both at 100% solver failure.

Per-cell verdicts as recorded *before* the fix, for the record: clean cells 45/50 and 43/47
passed; medium 34/36 failed; hard 34/39 indeterminate; influence 50/50 failed; U5 36/42
indeterminate. The fix landed in `check_multiplier_bootstrap` is the simulated null band on
`b_L` plus solver-health preemption -- **not** the coverage-derived ~0.5 SE retune this ADR
speculated about earlier, which addressed the symptom rather than the missing band.

## Addendum (2026-09-01): decision-level verdict field

`DiagnosticReport` gains an additive `verdict` (`certified` / `conservative` / `uncertifiable`
/ `invalid`) plus `verdict_basis` (`bootstrap` / `screen`) -- the single-run trust protocol
these experiments calibrated, made machine-readable (`_derive_verdict` in `diagnostics.py`;
vocabulary and evidence in `constants.DiagnosticVerdicts`). `classification` is unchanged and
WARNING-blind by design; the verdict makes the calibrated conservative tier and the
rank-deficiency collapse mode (pulled up to `invalid`) visible to automated consumers.
`aggregate_ads142_results.py` extracts both columns, tolerant of pre-field reports.

## Addendum (2026-09-01): re-solve performance work

Recorded here because it touches the instrument this ADR's answer key is measured with, and
because the runtime figures that motivated it are no longer current.

**The premise moved before the work started.** The multi-hour bootstrap runs behind the ADS-142
cluster jobs (whole-task medians of 3.3-3.6 h on the clean cells, 6.4-11.5 h on the fragile ones,
against a 5 min no-bootstrap control) predate the fix that builds `post_deployment_analysis`'s
diagnostics `g_tilde` closure once and jits it, instead of rebuilding the whole `O(n*T)`
structural precompute on every call. Measured in-process against a faithful reconstruction of the
pre-fix closure at `n=100`/`T=50`/`eta_dim=200`: `797 ms` per evaluation then, `1.4-2.6 ms` now.
A 100-paired-draw check makes 8,027 evaluations, so the old closure projects `~1.8 h` for the
check alone against the cluster's `~3.5 h` marginal for that cell -- close enough, at ~2x for a
slower cluster core, that nothing else is needed to explain those rows. **Those per-cell hours
are history; do not quote them as current cost.** (Separately, and unaffected by any of this: the
n=10000 walltime finding in "Analysis-plan revisions", item 8, is about the input-check and
main-analysis passes, not the bootstrap.)

**Measured cost structure on the current code** (local: Apple-silicon laptop CPU, JAX CPU backend,
float32; ratios transfer, absolute seconds may move ~2x on the cluster):

- 100 paired draws (200 trials, 8,027 evaluations): `12.7 s` and `21.7 s` in two independent
  harnesses -- identical evaluation counts, so the spread is machine load. 25 draws: `3.5-5.4 s`.
  The suite with the bootstrap off: `6.6 s`.
- `g_tilde` is 94-97% of the check; the cost model is exactly
  `(trials) x (chord iterations) x (one g_tilde evaluation + one triangular solve)`.
- Two premises in the original brief were wrong and are recorded so they are not re-derived: a
  failing solve does **not** burn the `continuation_steps x max_iterations` ceiling (the
  continuation exits at the first step that exhausts its budget; no observed solve exceeded 336
  iterations), and cost peaks at *partial* fragility, not maximum -- 8,027 evaluations at a 0%
  failure fraction, ~24,700 at 32%, ~21,600 at 97.5%, ~12,200 at 100%.

**What landed.** Three changes, all in `lifejacket/diagnostics.py`:

1. *Divergence abort* (`nonlinear_solver_divergence_abort=True`, with `blowup_factor=1e4`,
   `stall_window=40`, `guard_factor=100.0`). Aborts a continuation step that blew past its own
   best relative residual or stalled; an aborted solve is failed on the same control-flow path an
   exhausted budget takes, so it is observationally identical to one downstream. Calibrated on
   converging steps, since a false abort is the only way it can move an answer: zero false aborts
   across ~152,000 converging steps in two independent corpora (33,351 on this repository's
   fixtures, 118,563 synthetic), worst observed blow-up ratio `1.9`/`36.7` and worst stall run
   `4`/`20`, i.e. ~270x and 2x margins. Measured saving, as a fraction of a check's `g_tilde`
   evaluations: 0% below a 0.6 failure fraction, 0.1% from 0.6 to 0.95, and 20-66% median
   (max 96%) at or above 0.95 -- i.e. it does nothing for the influence cell and everything it
   does is in the hard/U5 regime. A
   per-step iteration cap and a rate-extrapolation clause were both built, measured, and rejected
   (the cap reclassifies converging steps; the rate clause had zero false aborts in-sample and
   three out of sample).
2. *Sequential early stop* (`perturbation_early_stop="starvation"`). Stops when
   `converged_so_far + trials_remaining < 3`, the point at which the first status rung is settled
   for every completion. Provably status-preserving, and provably capped at 2 skipped trials
   (~1% at 100 paired draws, 4% at 25). On the 292 field runs with a bootstrap result it would
   have fired on 70, all in the hard and U5 cells, for a mean saving of 0.61% of trials. It does
   not compose with (3): batching can only test the predicate at a wave boundary, so at any wave
   width above 2 the stop never fires. Irrelevant for this experiment's own runs, which should
   leave batching off for the reason in (3) and therefore keep the stop live.
3. *Batched lockstep re-solves* (`batched_bootstrap_resolves="off"` by default, with
   `bootstrap_batch_width=50`, `bootstrap_batch_min_rows=4000`). ~1.5-1.75x end to end at 100
   draws, ~2.6x excluding a one-time ~5-6 s XLA compile. Verdict-equivalent but not bit-identical
   (XLA picks different float32 kernels per batch width: ~2.2 ULPs on `g_tilde`, ~1e-7 relative on
   the SE ratios, ~1e-5 on the cancellation-dominated `mean_shift_se`), which is why it is opt-in
   rather than merely guarded -- **this experiment's answer key is exactly the FAILED /
   INDETERMINATE distinction, so calibration and validation runs should leave it off.**
   End to end at 100 draws on the clean fixture it left `status`, the warnings and all 200
   per-trial convergence flags identical.

**Why the ADS-142 answer key is preserved.** `_derive_verdict` is a pure function of the check
statuses (plus `bread_stability`'s target rank and `local_nonlinearity`'s headline `a_{j,l}`), so
anything that preserves per-check status preserves `verdict`/`verdict_basis`. The early stop
preserves status by construction; the abort is status-preserving iff it never aborts a solve that
would have converged, which is what the margins above buy. The stronger stop the brief proposed --
"stop once the solver is certainly unhealthy" -- was **rejected on this ADR's own data**:
unhealthiness only confines the status to `{FAILED, INDETERMINATE}`, because the FAILED rung sits
above the unhealthy rung so that a distortion measured on the optimistically-censored converged
subset still counts. All 50 influence-cell runs were certainly unhealthy from the first trial
(failure fractions 0.12-0.86) and all 50 nevertheless reported FAILED from that subset; across the
292 runs the rule would have relabelled 119 (41%) from FAILED to INDETERMINATE, i.e. `invalid` to
`uncertifiable`.

**Honest reporting.** Both checks now report `num_planned_trials`, `early_stopped`,
`early_stop_reason` and `num_divergence_aborted_trials`; `num_trials` is the executed count. The
bootstrap adds `num_draws_executed` and `resolve_batch_width`, and
`DiagnosticReport.monte_carlo_counts` adds `num_bootstrap_draws_executed`. One reported metric
genuinely moves: a solve that would have gone non-finite *later* is now a root failure rather than
a domain failure, so `domain_failure_fraction`/`_upper_bound` are lower bounds when
`num_divergence_aborted_trials` is nonzero. No status rung reads either, but do not pool those
columns across this change.

**Pending, and not to be quoted as measured:**

- Every number above is local. No cluster re-baseline of a clean and a fragile cell on the current
  code has been run; extrapolating the historical per-cell hours by the measured ~500x collapse
  (3.5 h -> ~25 s, 11.4 h -> ~82 s) assumes those cells' cost was likewise ~all `g_tilde` rebuild,
  which is verified only on the clean cell.
- No end-to-end run on a real ADS-142 fragile cell. The influence-cell fixture could not be pushed
  through `analyze_dataset` locally -- it stalled on XLA compilation of
  `compute_local_linearization_error_ratio`'s jit, on the *main analysis* path, not the
  diagnostics one. At staggered/many-policy shapes some residual cluster wall clock may be
  one-time compilation that no bootstrap change can touch; attribute it by measurement before
  assuming otherwise.
- The batched path's verdict-equivalence is measured on clean fixtures. The case that matters -- a
  fragile ensemble with solves near the convergence boundary, where a ~5e-7 perturbation could
  flip a convergence flag -- is unmeasured. This was "the second reason it is off by
  default"; as of the 2026-09-02 addendum below the default is `"auto"` and this is the
  only remaining reason to keep `"off"` reachable.
- The abort's savings figures come from synthetic sweeps and this repository's fixtures; the
  failure-*mode* mix (blow-up caught immediately vs. slow creep never caught) is what drives them
  and could differ on the real stacked estimating function.
- Not taken: `DiagnosticConfig.g_tilde_chunk_size` is still `1`, and
  `evaluate_g_tilde_batched` still constructs its `jax.vmap` closure inside the chunk loop, so it
  retraces per chunk. Measured 10-42x on that helper alone and 19% off the non-bootstrap suite at
  `n=100`/`T=50` (`6.54 s` -> `5.29 s`), with classification, verdict and `local_nonlinearity`
  status unchanged. It is orthogonal to all three changes above and is the cheapest remaining win;
  it needs a test pinning `check_local_nonlinearity`'s status and the report's
  `verdict`/`verdict_basis` across chunk sizes, since float32 reassociation moves `a_{j,l}` by
  ~1e-6 relative and the `0.05` screen is what `verdict_basis` reads.

## Addendum (2026-09-02): the performance objection is resolved; `multiplier_bootstrap` now defaults to `"auto"`

The 2026-09-01 addendum above established that the multi-hour bootstrap figures were an artifact
of the pre-fix `g_tilde` closure and should not be quoted as current cost. This records the
consequence that had not yet been taken: **the default moved from `"off"` to `"auto"`.**

**Why the objection is gone.** With the closure built and jitted once, a 100-paired-draw check
(200 trials, 8,027 `g_tilde` evaluations) measures `12.7 s` and `21.7 s` in two independent local
harnesses at `n=100`/`T=50`/`eta_dim=200` -- the spread is machine load, not different work --
against the `~1.8 h` the same evaluation count projects under the old closure. At 25 paired draws
it is `3.5 s` / `5.4 s`. These are local numbers (Apple-silicon CPU, JAX CPU backend, float32);
absolute seconds could move by roughly 2x on a cluster core, but the ratio is the transferable
part, and no plausible factor puts seconds back into hours.

**Why the default had to move, independent of cost.** `_derive_verdict` makes the bootstrap the
verdict layer once the `a_{j,l}` screen trips. With `multiplier_bootstrap="off"`, therefore, any
run whose headline `a_{j,l}` exceeded `bootstrap_screen_a_jl_threshold` (0.05) was
`not_certified` **by construction** -- not because anything was measured wrong, but because the
evidence the verdict wanted was never gathered. A healthy run at `a_{j,l} = 0.123` could not be
certified at any cost, and nothing in the end-of-run summary said that certification was still
available or how to get it. That is a defaulting error, not a calibration one: the screen was
doing its job and the verdict layer it routed to was switched off.

Verified on this repo's `tests/benchmarks/fixtures/small`: the same dataset that returned
`not_certified` under `"off"` returns `certified (basis: bootstrap)` under `"auto"`, with a
bootstrap/sandwich SE ratio of `1.08` inside a `0.828-1.18` null band and a `0.0615 SE` mean
shift. `"auto"` costs nothing on a run whose screen stays quiet, since the screen has to trip
before the bootstrap runs at all.

**What did NOT change, and remains the reason to keep an opt-out.** The caveat in this ADR's
"Pending, and not to be quoted as measured" list still stands in full: the batched path's
verdict-equivalence is measured on *clean* fixtures only, and the case that matters -- a fragile
ensemble with solves near the convergence boundary, where a ~5e-7 perturbation could flip a
convergence flag -- is unmeasured. That list previously called this "the second reason it is off
by default"; with cost no longer being the first, it is now the *only* reason, and it argues for
keeping `"off"` reachable rather than for keeping it as the default. Runs that need the old
behavior should set `multiplier_bootstrap="off"` explicitly.

**Related output changes landed at the same time**, all aimed at the same failure mode -- a
reader could not tell why a run was not certified, or that anything could be done about it:
- the end-of-run summary now prints each check's headline measurement and the gate it is
  compared against, on passing rows as well as failing ones;
- it carries a status key, a verdict key, and a one-line description of every check it rendered;
- when the verdict is `not_certified` *because* the screen called for a bootstrap that did not
  run, the block names that cause and the remedy explicitly;
- the verdict `uncertifiable` was renamed `not_certified` (displayed `NOT CERTIFIED`). The old
  name asserted impossibility, but the verdict means "not established yet", and its most common
  cause is fixed by re-running. `DiagnosticVerdicts.UNCERTIFIABLE` remains as an alias for the
  new value; reports pickled before the rename carry the old wire value and are not
  special-cased, since re-reading one is out of scope.

## Addendum (2026-09-22): the mean-shift floor is calibrated against coverage, and split in two

**What prompted it.** A mixed-effects avg-outcome design
(`--sigma_e2=1 --steepness=30.0 --discounted_action_sum_coef=-20.0`, n=100, T=10) reported
`VERDICT: INVALID -- DO NOT REPORT the adjusted sandwich variance` on runs where every other
criterion passed, on a mean shift of `0.13-0.15 SE` against the `0.10` floor. A 5,000-task
array (job `47637338`, 4,994 complete reports, `multiplier_bootstrap="always"`) settled what
that verdict was worth:

| quantity | value |
| --- | --- |
| adjusted Wald coverage (vs pool mean / vs n=2000 surrogate truth) | 0.9405 / 0.9397 |
| classical sandwich coverage | 0.877 |
| sandwich SE median / empirical SD | **1.000** |
| bootstrap SE median / empirical SD | 0.972 |
| largest adjusted variance / median (none nonfinite, none >10x) | 3.2x |
| verdicts certified / invalid / conservative | 2562 / 1965 / 467 |
| coverage by verdict: certified / invalid / conservative | 0.944 / **0.924** / 0.989 |
| bootstrap failures that were mean-shift-ONLY | **1835 of 1965** |
| mean shift median / p90 / max | 0.080 / 0.171 / 0.596 SE |

At the `0.10` floor the gate withheld 38.5% of runs to recall 47% of the CI misses
(miss rate 0.073 among flagged vs 0.051 among clean) -- barely above chance. Misses were driven
by which replicates drew a small variance estimate (miss rate 13% / 7% / 3% / 0.6% across
adjusted-variance quartiles), which the mean shift hardly tracks (corr with log variance
-0.12). There was no directional error among flagged runs (mean standardized error within
+/-0.07 out to 0.2 SE).

**The statistic is real; the floor was not.** Re-analyzing one dataset under eight diagnostic
seeds gave 0.151-0.174 SE, so this is a stable per-dataset property, not Monte Carlo noise: the
ordinary second-order curvature bias of a nonlinear Z-estimator. The n=2000 truth surrogate
(job `47666050`) confirms it -- the n=100 pool mean sits 0.12 empirical SE below truth, matching
the 0.08 median mean shift. What was never calibrated is the threshold. `0.10` entered this ADR
as the a-priori *answer-key* definition of "material distortion" for calibrating the cheap
`a_{j,l}` screen, and survived as the floor when the null band was added.

**The fix.** Both floors are now set from the only consequence the statistic has -- Wald
coverage, `Phi(1.96 - b_L) - Phi(-1.96 - b_L)`: `0.949` at `0.10`, `0.940` at `0.30`, `0.921`
at `0.50`.

- `mean_shift_warn_tolerance_se = 0.30` (~1 coverage point) -> `warning`
- `mean_shift_tolerance_se = 0.50` (~3 coverage points) -> `failed` (was `0.10`)

Re-aggregating the stored bootstrap-validation reports shows what the raised floors keep and
what they give up (values predate the complete-pairs fix, so the censored cells' are inflated):

| cell | n | mean shift med / p90 | >0.10 | >0.30 | >0.50 | known truth |
| --- | --- | --- | --- | --- | --- | --- |
| A_easy | 50 | 0.012 / 0.024 | 0% | 0% | 0% | calibrated |
| B_control | 4 | 0.012 / 0.016 | 0% | 0% | 0% | calibrated |
| A_medium | 50 | 0.287 / 0.428 | 94% | 44% | 6% | conservative |
| B_influence@25 | 50 | 0.645 / 1.012 | 100% | 96% | 70% | conservative blow-up |
| A_hard | 50 | 1.713 / 3.628 | 100% | 100% | 80% | conservative blow-up |
| U5@25 | 42 | 1.235 / 2.845 | 100% | 100% | 100% | **anticonservative** |
| mixed-effects | 4994 | 0.080 / 0.171 | 39% | 0.2% | 0% | calibrated |

Only the `0.50` floor fails a run; `0.30` adds a caveat. Against the old `0.10` floor, the
failing floor still fails every run of the program's only anticonservative cell and none of
either clean cell's, while the healthy design's false alarms fall from 39% to 0%. What it gives
up is the conservative cells: `A_medium` falls from 94% to 6%, `B_influence@25` from 100% to
70%, and `A_hard` from 100% to 80%. That costs no coverage, since a conservative interval is
too wide rather than too narrow, but it is a real loss of separation -- `A_medium` already falls
to 44% at `0.30` -- and no cell tests an anticonservative design whose shift falls between
`0.10` and `0.50` (see the caveats below).

**Two tiers, because location degrades gracefully.** Unlike a spread gate, where the reported
variance is either right or wrong, a 0.3 SE displacement leaves a usable interval and 0.5 SE
does not. One gate could only say one of those things.

**Verdict routing: a location finding is not a variance finding.** Both re-solve checks now
record `failure_drivers` / `warning_drivers`, and `_derive_verdict` reads them:

- `failed` with only location drivers -> `not_certified`, not `invalid`. The location drivers
  are `mean_shift` and, since the tail-coverage gate below, `wald_coverage`. The Wald interval
  is unsupported, so it is not a pass; the SE comparison passed, so "DO NOT REPORT the adjusted
  sandwich variance" would be a claim about the one quantity the run verified.
- `warning` with only location drivers -> stays `certified`. It must not borrow
  `conservative`, whose meaning is "width likely inflated". A below-band ratio alongside it
  still wins.
- Both tiers print a CAVEAT/NEXT STEP block naming the displacement and the expected coverage.
  It names no remedy, since none is validated (see "No validated remedy for a location
  finding" below). It is suppressed when a spread gate also fired, since its "the variance was
  confirmed" premise would then be false -- and, for the same reason, when the quoted check's SE
  comparison never concluded (an unhealthy solver or an unevaluable band records no driver, so
  each check now also records `variance_confirmed`). What it says about the interval must also
  agree with the verdict: the warn-tier CAVEAT ("usable") prints only under `certified` or
  `conservative`, and the fail-tier NEXT STEP ("not supported as-is") only under `not_certified`
  when
  setting the location-only failures aside would certify. Before this, a bootstrap with 3 of 200
  re-solves failed (the float32 rate in the two-cohort example) and a 0.40 SE shift printed "the
  reported VARIANCE was confirmed ... is usable" directly under NOT CERTIFIED.
- Reports pickled before the drivers existed carry neither key and read exactly as they did:
  every failure a variance failure.

**The exact check's quantile gate is split the same way.** It compared the exact re-solves' raw
2.5%/97.5% endpoints with the linearized ones at `quantile_shift_tolerance_se = 0.10`, and a
displacement moves both endpoints by the same amount -- so the `0.10` location floor this
addendum removes from the mean-shift gate came back through the exact check, as a *variance*
finding (`quantile_shift`) and therefore as INVALID. On the narrow-bump fixture the bootstrap
reads a 0.40 SE mean-shift warning and certifies, while the exact check on the same estimating
function failed with both tails shifted 0.55 SE and their width unchanged to 0.005 SE. Each
target's endpoint shifts are now split into `location_shift_se` (their mean) and
`width_shift_se` (half their difference), and only the width part fires the gate; the location
part is left to the location gates (the mean shift, and the tail coverage of the next
paragraph). For a symmetric spread change the width part equals each endpoint's shift, so the
threshold there is unchanged. The exact check is opt-in (`compute_exact_nonlinear_roots=False`),
so default runs were never affected.

**A second location gate reads the coverage in the tails.** Copilot's review of the split found
what it left uncovered. The mean-shift gate converts the *average* re-solve into coverage as if
the whole distribution had moved rigidly, but a Wald interval misses when the estimate lands
more than 1.96 SE out: its coverage is decided in the tails, and the tails need not move with
the average. Copilot's monotone map
`x + 0.6*(exp(-(x-2)^2/0.72) + exp(-(x+2)^2/0.72) - 2*exp(-4/0.72))` moves the mean 0.137 SE
and the SD 1.6% but both 2.5%/97.5% points 0.594 SE, for 92.9% coverage, and fired nothing: the
width part of the split is zero. It takes no contrived shape. A plain quadratic displacement
`x + k*x^2` moves the mean `k` SE and both tails `1.96^2 * k`, about 3.8 times as far, so at the
0.30 SE warn floor the interval covers 91.7%, not the 94.0% the rigid formula promises -- below
the 92.1% failure level.

Both re-solve checks now also record `wald_coverage_by_target`: per reported target, the
coverage a 95% Wald interval would have if the re-solves were the estimator's sampling
distribution, counting only where the interval sits (`_implied_wald_coverage`). The re-solved
draws are matched to the linearized draws quantile by quantile; the interval is sized to the
re-solves' own spread (half the distance between the re-solved values matched to the linearized
+/-1.96), so a change of spread, which the SE-ratio band and the width gate judge, does not
count; and the reading is the linearized N(0, 1) probability of the draws the matching places
inside the interval. Past the outermost draws the matching is extended with the least-squares
slope of its outer 10%, clamped to [0.5, 2]: with the exact check's 30 draws, +/-1.96 sits at
the edge of the sample, and extending with slope one warned on 42% of runs of a quadratic whose
true coverage is 94.6%, against 1% with the fitted slope. Two exact properties spare the gate a
calibration of its own:

- It reads 95% whenever the re-solves reproduce the linearization, at any number of draws, and
  under any symmetric distortion (wider, narrower, odd cubic, asinh). Where the re-solves are an
  exact function of the linearized draws it therefore needs no null band; where they scatter
  around them it does, which the bound described below supplies.
- For a rigid displacement `d` it reads `Phi(1.96 - d) - Phi(-1.96 - d)`, the formula that set
  the mean-shift floors, so it inherits their levels: it warns below
  `wald_coverage_at_bias(mean_shift_warn_tolerance_se)` (94.0%) and fails below
  `wald_coverage_at_bias(mean_shift_tolerance_se)` (92.1%), on the worst target, and the levels
  move with the floors.

| displacement (population values, by integration) | mean shift | both tails moved | nominal 95% interval covers | tail reading | tier |
| --- | --- | --- | --- | --- | --- |
| Copilot's tail bends | 0.137 SE | 0.594 SE | 92.9% | 92.9% | warning |
| quadratic, `k = 0.137` | 0.137 SE | 0.53 SE | 94.6% | 94.6% | -- |
| quadratic, `k = 0.20` | 0.20 SE | 0.77 SE | 93.4% | 93.4% | warning |
| quadratic, `k = 0.30` | 0.30 SE | 1.15 SE | 91.7% | 91.8% | failed |

A firing is a location finding, `wald_coverage`, routed exactly like `mean_shift` above. The
CAVEAT/NEXT STEP then quotes the tail reading, which measures the coverage, rather than the
rigid-shift figure, and drops the mean shift's "at least": that promise is what a tail finding
contradicts. The mean-shift row now says its coverage figure assumes a rigid shift. The
narrow-bump fixture, which the bootstrap certified with a mean-shift warning of about 0.4 SE
and a caveat promising about 93%, now reads 91.5% in both checks and fails: NOT CERTIFIED.

Validation of the reading alone, before the bound described below, with the package as of this
addendum plus a separate float32 re-solve tolerance fix
(without which float32 non-convergence dominates the two-cohort verdicts), and "before"
re-derived with the tail gate removed. The two-cohort design learns a policy parameter from a
first cohort and fits a misspecified constant-effect model to a second, so its target depends on
the learned parameter through a curved function. Coverage is of the adjusted Wald interval, by
the tail gate's tier:

| design | runs | tail gate quiet / warned / failed | verdicts before -> after (cert / cons / not cert / invalid) | coverage: quiet / warned / failed |
| --- | --- | --- | --- | --- |
| two-cohort, learned policy, n=1,000 | 200 | 173 / 25 / 2 | 169/20/0/11 -> 167/20/2/11 | 94.2% / 92.0% / 2 of 2 |
| two-cohort, learned policy, n=5,000 | 100 | 85 / 14 / 1 | 87/11/0/2 -> 86/11/1/2 | 95.3% / 85.7% / 1 of 1 |
| two-cohort, oracle policy, n=5,000 | 100 | bootstrap screened out | 100/0/0/0, unchanged | -- |
| mixed-effects (above), n=100, `multiplier_bootstrap="always"` | 56 | 49 / 7 / 0 | 52/2/0/2, unchanged | 93.9% / 7 of 7 / -- |

Mixed-effects coverage is against the pool mean, as at the top of this addendum; these are the
first 56 seeds, the run cut short. Over the 356 runs on which the bootstrap ran, the gate warned
on 46 (13%), which changes no verdict, and failed 3 (0.8%), each moving CERTIFIED to NOT
CERTIFIED. On the mixed-effects design, whose shifts stay under 0.2 SE (median 0.078, p90 0.157
here), it changed no verdict and added a caveat to 6 of 52 certified runs. Pooled, warned runs
covered 91.3% (42 of 46) against 94.5% (290 of 307) for quiet ones, and the 43 runs that printed
the caveat covered 93.0%: in the direction the caveat claims, but within noise (binomial SE ~4
points).

**The tails' shape, and a confidence bound on both tail readings.** Copilot's review of the
tail-location gate found the case that gate was built not to see. The reading sizes its interval
to the re-solves' own 2.5%-97.5% range, so it is exactly 95% under any symmetric distortion --
including one that keeps the re-solves' standard deviation at 1 SE while moving mass from the
shoulders out past 1.96 SE. Copilot's example, `where(|x| < 1.62, x/3, x/3 + 2.6*sign(x))`
rescaled to unit standard deviation, leaves the reported interval 89.5% coverage, while the mean
shift (zero: the map is odd), the tail-location reading (95%) and the SE ratio (1.00) are all
quiet. The exact check's quantile-width gate can see a spill like this; the bootstrap, which is
the verdict layer, had no gate that could.

Both re-solve checks now also record `wald_width_by_target`, a tail-SHAPE reading
(`_implied_wald_shape_coverage`). On the same quantile matching, the re-solves are rescaled to
the linearized draws' standard deviation and the interval is centered on the midpoint of their
2.5%-97.5% range; the reading is the coverage +/-1.96 SE keeps there. It is exactly 95% under any
affine map -- a shift, a change of spread, or both -- which leaves a change of spread to the
SE-ratio band, whose simulated null band absorbs a standard deviation's sampling noise, and a
shift to the location readings. On Copilot's example it reads 89.5%, and on a Laplace
distribution at the same standard deviation 93.7%; plain quadratic curvature reads above 95%,
since its range fits the interval while its standard deviation grows. It takes the location
reading's two levels. A firing is a WIDTH finding, `wald_width`: a failure is INVALID, like an
above-band SE ratio, and a warning leaves the verdict CERTIFIED with a CAVEAT line of its own.

A first version read the reported interval's own coverage, spread included, and attributed a
shortfall to location or width by whether centering the interval on the re-solves would restore
it. Validation sank it. On the two-cohort design (889 runs at n = 250, 500, 1,000 and 5,000) it
would have moved 67 verdicts, 43 of them to INVALID, and 64 of those 67 runs' intervals covered.
Most were runs whose re-solves came out about 12% wider than the linearized draws, an SE ratio
inside its null band: reading spread into a tail gate re-made the SE-ratio comparison without
the band's noise allowance.

The same validation found the noise problem in the location reading as shipped. Each reading is
decided by the handful of draws past the 2.5% and 97.5% points -- five on each side of the
bootstrap's default 200 -- and wherever a re-solve depends on more of the perturbation than its
linearized value does, which draws land out there is partly chance. The property above that
spares the reading a null band holds only where the re-solves are an exact function of the
linearized draws. On the two-cohort design both readings fell below the warn level on 12-19% of
runs at every n, including 5,000, and the reading-alone location gate moved 14 of the 889
verdicts to NOT CERTIFIED, 13 of whose intervals covered.

The tail gates therefore judge a one-sided upper confidence bound on their reading, at
`confidence_level` (95%), from re-reading it on `tail_coverage_resamples` (200) resamples of the
ensemble's perturbations, a direction's two signs drawn together (`_tail_coverage_readings`). A
gate fires at a level only when the bound is below it. Where a reading is exact on every sample
-- the identity and a rigid shift for both readings, any affine map for the shape reading, any
odd map for the location reading under antithetic pairing -- every resample reads the same value
and the bound is the reading, so nothing is lost there. Synthetic ensembles, 200 per row, with
antithetic pairs; `tau` is independent noise added to each re-solve, in SE units; each cell gives
the share of ensembles at the warn tier only, then at the fail tier:

| distortion (true coverage of the reported interval) | draws | `tau` | location gate: reading -> bound (% warn / % fail) | shape gate: reading -> bound (% warn / % fail) | total gate: reading -> bound (% warn / % fail) |
| --- | --- | --- | --- | --- | --- |
| none (95%) | 200 | 0 | 0/0 -> 0/0 | 0/0 -> 0/0 | 0/0 -> 0/0 |
| none | 200 | 0.2 | 3/0 -> 0/0 | 20/2 -> 2/0 | 14/0 -> 2/0 |
| none | 200 | 0.3 | 8/0 -> 0/0 | 22/3 -> 0/0 | 18/2 -> 0/0 |
| none | 30 | 0.2 | 6/0 -> 0/0 | 22/10 -> 0/0 | 20/7 -> 0/0 |
| spread x1.12 (92.0%) | 200 | 0 | 0/0 -> 0/0 | 0/0 -> 0/0 | 0/0 -> 0/0 |
| rigid shift 0.5 SE (92.1%) | 200 | 0 | 98/2 -> 100/0 | 0/0 -> 0/0 | 97/3 -> 100/0 |
| rigid shift 0.7 SE (89.2%) | 200 | 0 | 0/100 -> 0/100 | 0/0 -> 0/0 | 0/100 -> 0/100 |
| rigid shift 0.7 SE | 200 | 0.2 | 5/95 -> 40/52 | 20/0 -> 0/0 | 0/100 -> 18/82 |
| Copilot's tail bends (92.9%) | 200 | 0 | 100/0 -> 100/0 | 0/0 -> 0/0 | 100/0 -> 100/0 |
| Copilot's tail bends | 200 | 0.2 | 64/16 -> 22/0 | 6/0 -> 0/0 | 78/5 -> 18/0 |
| Copilot's tail bends | 30 | 0 | 93/0 -> 48/0 | 0/0 -> 0/0 | 78/0 -> 14/0 |
| centered quadratic `x + 0.3(x^2 - 1)` (93.9%) | 200 | 0 | 91/0 -> 30/0 | 0/0 -> 0/0 | 0/0 -> 0/0 |
| Copilot's step at unit SD (89.5%) | 200 | 0 | 0/0 -> 0/0 | 0/100 -> 13/86 | 0/100 -> 13/86 |
| Copilot's step at unit SD | 200 | 0.2 | 4/0 -> 0/0 | 1/99 -> 12/88 | 1/99 -> 12/88 |
| Copilot's step at unit SD | 30 | 0 | 0/0 -> 0/0 | 14/61 -> 4/0 | 14/61 -> 4/0 |
| Copilot's step at unit SD | 30 | 0.2 | 2/0 -> 0/0 | 16/70 -> 14/4 | 18/68 -> 15/4 |
| Laplace at unit SD (93.7%) | 200 | 0 | 0/0 -> 0/0 | 64/2 -> 23/0 | 64/2 -> 23/0 |
| Laplace at unit SD | 30 | 0 | 0/0 -> 0/0 | 34/35 -> 24/0 | 34/35 -> 24/0 |
| Copilot's off-center heavier tails (91.5%) | 200 | 0 | 100/0 -> 100/0 | 100/0 -> 88/0 | 0/100 -> 4/96 |
| Copilot's off-center heavier tails | 200 | 0.2 | 56/29 -> 26/0 | 54/12 -> 16/0 | 22/78 -> 75/16 |
| Copilot's off-center heavier tails | 30 | 0 | 92/8 -> 100/0 | 57/7 -> 0/0 | 10/90 -> 56/44 |

At the bootstrap's 200 draws the bounds keep the large distortions in this table: the step at
unit standard deviation (flagged on 99-100% of ensembles), a rigid shift of 0.7 SE, the tail bends
without noise. They give up borderline cases -- the Laplace shape and the centered quadratic sit
within a point of the warn level -- and most of the tail bends once the re-solves scatter. At the
exact check's 30 draws the shape gate barely fires even on the step, which 30 draws cannot tell
from chance. Under noise alone the bounds reached the warn tier on at most 2% of ensembles and
the fail tier on none, against up to 32% for the readings. Neither tail gate reads spread: a
spread of 1.12 times the SE, which costs the interval three points, is the SE-ratio band's to
judge, and at 200 draws that band reaches 1.14.

**Location and shape together, and three smaller gaps.** Copilot's review of the bound found that
the two tail readings, each isolating one cause, can both stay above the failing level while the
causes together do not. Re-solves a little off center with tails a little heavy --
`0.88 N(0, 0.8^2) + 0.06 N(+/-2, 0.4^2)` rescaled to unit standard deviation and displaced 0.49
SE -- read 92.9% for location and 93.2% for shape, so each only warned and the run stayed
CERTIFIED with two caveats, while the reported interval covers 91.5% of them, below the 92.1%
failing level. Both checks now also record `wald_total_by_target`, a tail-TOTAL reading
(`_implied_wald_total_coverage`): the re-solves rescaled, about the estimate, to the linearized
draws' standard deviation, and the coverage +/-1.96 keeps over them on the same quantile
matching. A change of spread stays with the SE-ratio band; a displacement and the tails' shape
both count. It equals the tail-location reading under any affine map and the tail-shape reading
under any odd map, so it adds a finding only for a combination, and it is judged at the same
resampled bound and levels. It has no driver of its own, and is attributed target by target:
where the tail-shape gate fires at the same tier on the same target, that target's shape accounts
for the shortfall (a width finding); otherwise its shape alone is not short at that tier with
confidence, so what takes its total below the level is where its interval sits, and it is a
location finding (`wald_coverage`: NOT CERTIFIED at the failing tier,
a CAVEAT line at the warning tier). The table's last three rows are Copilot's case: at 200 draws
the total gate flags every ensemble without noise (96% at the failing tier) and 91% with
`tau = 0.2`, where the other two gates fail none. Elsewhere in the table it tracks the gate for the
one cause present -- identical under an odd map, and under a rigid shift at least as sensitive
(the 0.7 SE shift with noise, about 89% coverage, fails on 82% of ensembles against the location
gate's 52%) -- and under noise alone it reached the warn tier on at most 2% of ensembles.

The same review found three smaller gaps, now closed. A tail gate passed when one target had a
bound and another, with a reading, had none (too few usable resamples): a gate is now evaluable
only when every target with a reading has a bound, and still fails or warns on the others. The
mean shift's coverage figure, in its finding and in the CAVEAT line, was offered as the worst
contrast's coverage and every target's floor, which holds only for a rigid shift of a normal
distribution with the reported SE -- and a quiet tail gate, judged at its upper bound, does not
establish that: both now state the assumption. And the failing tier's NEXT STEP,
which asks what the verdict would be with the location failures set aside, read a set-aside check
as PASSED whenever its SE comparison had confirmed the variance, even with a tail gate that could
not be evaluated (as with `tail_coverage_resamples=1`), which the ladder holds at INDETERMINATE.
The set-aside check is now PASSED only when every one of its gates was evaluable.

A review of those fixes found two slips in them, also closed. The tail-total attribution was
first made on the gates' aggregate flags, so a tail-shape warning on one target absorbed a
tail-total warning on another whose own shape passed, dropping that target's displacement from
the drivers and findings; it is now made target by target, and a finding quotes the target it was
attributed to. And a gate that failed on one target while another lacked a bound -- a failure the
status already counted -- showed `[not evaluated]` in the summary; it now shows the measured
`[fail]` or `[warn]` and names the target it could not judge. Neither changed a verdict: the
first arises only when a tail-shape gate fires, whose width finding already sets it, and the
second is display only. A further review found the completeness rule itself too narrow: it
asked a bound only of the targets that had a reading, on the premise that a missing reading
means an unidentified SE, but the quantile matching also rejects a constant linearized or
re-solved sample with a finite SE -- possible with discrete multipliers and few directions -- so
with another target healthy the gates read evaluable without judging that one. A gate is now
evaluable only when every requested target has both a reading and a bound. With one target, as
in both validation designs, a missing reading already left the gates unevaluable, so nothing
there changes.

Validation, re-read offline from saved bootstrap draws on the same two designs -- the
two-cohort design now also at n=250 and n=500, and the mixed-effects design over all 140 seeds.
The reading-alone rates are the same draws read without the bound; runs are those on which the
bootstrap ran:

| design | runs | readings below the warn level (location / shape / total) | bounds at warn / fail (location) | bounds at warn / fail (shape) | bounds at warn / fail (total) | verdicts changed |
| --- | --- | --- | --- | --- | --- | --- |
| two-cohort, learned policy, n=250 | 291 | 15.5% / 18.2% / 18.9% | 2 / 1 | 2 / 0 | 2 / 0 | 0 |
| two-cohort, learned policy, n=500 | 298 | 18.5% / 16.4% / 19.5% | 1 / 0 | 1 / 0 | 0 / 0 | 0 |
| two-cohort, learned policy, n=1,000 | 200 | 13.5% / 18.0% / 17.5% | 2 / 0 | 2 / 0 | 4 / 0 | 0 |
| two-cohort, learned policy, n=5,000 | 100 | 15.0% / 12.0% / 8.0% | 0 / 0 | 0 / 0 | 0 / 0 | 0 |
| mixed-effects (above), n=100, `multiplier_bootstrap="always"` | 140 | 12.1% / 12.9% / 11.4% | 0 / 0 | 0 / 0 | 0 / 0 | 0 |

Counts at warn are of the warn tier only. On the two-cohort design the adjusted interval covered
94.0-94.6% of the true value at every n, and on the mixed-effects design 95.0% of the pool mean,
so neither has undercoverage for the gates to find, and they find none: the six tail-total
warnings, like the other gates' warnings, add a CAVEAT line without moving a verdict.

**No validated remedy for a location finding.** Copilot's review of the completeness rule asked
whether presenting re-centering as a sufficient remedy overstated the evidence. It did. Both
tiers of the CAVEAT/NEXT STEP block, and the location findings' own messages, named ADR 0003's
percentile refit bootstrap as the remedy, saying it re-centered the interval without changing
the variance. ADR 0003 validated that interval on clipped-policy designs where, by its own
decomposition, the Wald shortfall is a noisy SE and "not bias". And under the premise these
gates use to quote coverage -- that the re-solves' displacement `D = theta* - theta_hat` is
distributed like the estimate's error `theta_hat - theta_0` -- a shift calls for moving the
interval against it, while the percentile interval `[theta_hat + q_lo(D), theta_hat + q_hi(D)]`
follows the re-solves and so moves with it. On that premise, each interval covers:

| displacement | Wald interval | percentile interval | basic interval |
| --- | --- | --- | --- |
| rigid shift, 0.30 SE (warning floor) | 94.0% | 90.8% | 95.0% |
| rigid shift, 0.50 SE (failing floor) | 92.1% | 83.0% | 95.0% |
| narrow-bump fixture (mean shift 0.37 SE) | 91.5% | 81.1% | 95.0% |

The basic interval `[theta_hat - q_hi(D), theta_hat - q_lo(D)]` covers exactly 95% on that
premise, by construction, but ADR 0003 found that it reflects the skew the wrong way for clipped
policies, where the premise fails. So no interval in the package is validated for an estimate
the location gates find biased, and the printed text no longer names one: the failing tier's
NEXT STEP says not to report the Wald interval as a 95% interval and that the percentile
interval is no correction, the warning tier's CAVEAT states the expected coverage and stops, and
the findings say that no validated correction exists. A BCa interval, which ADR 0003 lists as
untested, is the natural candidate to study.

The tail-shape caveat named the percentile interval too, on the grounds that for a symmetric
tail distortion the percentile and basic intervals coincide. That needs a zero shift, which a
quiet location check does not establish. Copilot's example is the unit-SD mixture above,
shifted 0.29 SE: the location gates stay quiet (mean shift 0.29 SE, tail-location reading
94.2%), the shape and total gates warn (93.2% and 92.6%, the total counted as width), and on
the premise above each interval covers:

| shift of the mixture | Wald interval | percentile interval |
| --- | --- | --- |
| 0 SE | 93.2% | 95.0% |
| 0.10 SE | 93.2% | 94.6% |
| 0.20 SE | 92.9% | 93.6% |
| 0.29 SE | 92.6% | 92.2% |

So the tail-shape caveat names no remedy either. When a location warning accompanies it, whose
own caveat a width finding withholds, it also says that the re-solved estimates were found off
center.

**The CONSERVATIVE advice.** The diagnostics guide named the percentile refit bootstrap as the
interval-level remedy after a `conservative` verdict, unless a location finding was also
present. That advice predates this addendum and nothing printed carries it, but the reasoning
above applies to it too. ADR 0003 tested the interval on clipped-policy designs where the Wald
interval undercovered, and on fixed-policy controls, never on a design whose variance the
sandwich overstates. And a quiet location check does not rule out a bias below its threshold;
the percentile interval moves with such a bias, while the inflated Wald interval has room to
absorb it. On the premise above, for one target whose sandwich SE is 20% larger than the
estimate's true standard deviation, with shifts measured in that SE (0.30 SE is the mean-shift
warning floor), each interval covers:

| shift | Wald interval | percentile interval |
| --- | --- | --- |
| 0 SE | 98.1% | 95.0% |
| 0.10 SE | 98.0% | 94.3% |
| 0.20 SE | 97.8% | 92.3% |
| 0.29 SE | 97.4% | 89.3% |

So the guide and the `DiagnosticVerdicts` docstring keep the percentile interval as the
suggested way to get a narrower interval but state both limits, and the guide still says that
no interval is validated when a location finding is present.

**Caveats.** The floors' recalibration rests on one design at n=100 plus the stored ADS-142
cells, whose values predate the complete-pairs fix, and the only cell with known undercoverage,
U5@25, sits entirely above 0.50 SE: beyond the mixed-effects design itself, nothing tests the
floors where they bite. That the bootstrap's center displacement equals the estimator's true bias
is confirmed here (0.08 measured vs 0.12 actual) but not in general. The tail gates rest on
the same premise, that the re-solves' distribution is the estimator's, and
their levels carry the floors' coverage scale (about one point to warn, three to fail), which is a
choice of tolerance rather than a calibration against outcomes. No validation design undercovers,
so whether either gate singles out real undercoverage is untested; what the validation shows is
that with their bounds they stay quiet where nothing is wrong, and the synthetic table that they
still fire on large distortions. The bound's confidence level and resample count are defaults,
not calibrated choices, and its power at few draws is low by construction. The tail-total
reading's routing -- a location finding unless the tail-shape gate fires at the same tier on
the same target --
attributes a combined shortfall to where the interval sits; near a level, where the shape's bound
sits just above it and the total's just below, a shortfall that is mostly shape can be reported
as a location one, which changes the verdict's wording (NOT CERTIFIED rather than INVALID at
the failing tier) and the caveat, but not whether the run is flagged.
A location-only
bootstrap *failure* on the mean shift alone is still not reachable with the bump-map fixture
family -- a bounded even bump big enough to displace the mean by 0.5 SE inflates the SD ~30% on
the way, past the per-target band -- so that routing is pinned against `_derive_verdict`
directly; the tail gate reaches it end to end on the narrow-bump fixture.

**Unrelated fix landed alongside.** 6 of the 5,000 tasks hard-failed
`require_action_probabilities_in_analysis_df_can_be_reconstructed` on a single row disagreeing
by 1.07e-6 to 1.88e-6 against its `atol=1e-6`, while a float64 re-evaluation of the same rows
agreed to 3e-10. The check re-executes the caller's `action_prob_func` in float32, and this
policy's posterior mean cancels two ~8.2-sized terms down to ~0.036, carrying their rounding
through the link -- the old comment's premise that a probability output bounds that noise was
wrong. The tolerance is now `100 * eps_f32` (~1.19e-5), the same noise floor the SE-standardized
sum-to-zero check uses and ~15x the worst disagreement across the 4,994 passing runs (8.0e-7),
and the failure is a named `ValueError` rather than a bare `np.testing` `AssertionError`. It
stays a hard failure and keeps its discriminating power: real wiring errors move probabilities
by 1e-2 to 1. Replacing `assert_allclose` also dropped its shape check, which is now explicit:
an `action_prob_func` returning a length-one array reconstructs to `(N, 1)` against the recorded
`(N,)`, which a bare subtraction broadcasts to `N x N` -- a constant policy passed without any
row being compared to its own record, and any other crashed while formatting the message.

## Addendum (2027-01-01): the SE comparison divides out the draws' own sampling error

**What prompted it.** A two-cohort design (a first cohort's least-squares slope sets the second
cohort's treatment probabilities; one target) was flagged at a rate that did not fall with the
sample size. Of 200 runs at n = 20,000, lifejacket 2.1.0's multiplier bootstrap reported 8
`failed` (verdict INVALID) and 7 `warning` (CONSERVATIVE). In all 15 the re-solved draws' standard
deviation was within 3% of the linearized draws' (0.97 to 1.01 times it): the estimating equation
was behaving linearly. What had left the range was the other factor of the ratio, the 100 draws'
own standard deviation against its expected value (1.14 to 1.19 on the 8, 0.79 to 0.89 on the 7).
Round 2 of this ADR saw the same thing and named it: "the 7 above-band trips track nothing real
... small-J band noise".

That is the range working as designed. `se_ratio_null_band` is the central `confidence_level`
range of the ratio under perfect linearity, so `1 - confidence_level` of exactly linear runs fall
outside it, half on each side, at any sample size. A NumPy implementation of this design's
estimator, adjusted sandwich and multiplier bootstrap (each re-solve has a closed form: the
update equation is linear in the slope, and given the slope the inference equation is linear in
theta), which reproduces the package's findings on the stored runs below, puts the share outside
the range at 9.6%, 6.2% and 5.2% at n = 5,000, 10,000 and 20,000: it falls to the 5% the range
was built to admit and stays there. A gate that wide also has little power. Re-solves whose
standard deviation is truly 1.20 times the reported SE, which leaves a 95% interval 89.8%
coverage, leave a range of 0.86 to 1.14 on 62% of ensembles of 100 antithetic pairs.

**The change.** The ratio as drawn is a product,

    SD(re-solved) / SD(linearized)   x   SD(linearized) / SE,

and its second factor is known exactly: the linearized draws are the perturbations pushed through
the linearization the sandwich is built on, so their standard deviation is
`sqrt(sum_i (l B^{-1} g_i / n)^2)` (`_linearized_draw_se`), which is the reported SE whenever
`V_hat` is the sandwich of these stacks and this bread. On the stored runs below the realized
value over the known one averages 1.006 with a standard deviation of 0.067, the
`1 / sqrt(2 x draws)` expected of 100 pairs. Both re-solve checks now judge

    corrected = SD(re-solved) / SD(linearized)   x   exact SD(linearized) / SE

(`_se_ratio_readings`; `se_ratio_corrected_by_target`). It is exactly 1 under an affine estimating
equation, at any number of draws; it reads `k` when the re-solves spread `k` times as far as
their linear predictions; and a `V_hat` that disagrees with its own stacks and bread still moves
it by the disagreement. What sampling error remains comes from how the nonlinearity varies from
draw to draw, and is bounded by resampling the ensemble's perturbations
(`tail_coverage_resamples` times, both signs of a pair together), as the tail gates' bounds are.

The limits are the coverage levels the mean-shift floors stand for, written as a ratio of
standard deviations (a centered normal estimate with standard deviation `R` times the reported SE
is covered with probability `2 Phi(1.96 / R) - 1`): warn at `1.044` (94.0%), fail at `1.116`
(92.1%), and a conservative limit at `0.849` (97.9%, as far above 95% as the failing level is
below). Every finding is judged at a confidence bound (`_evaluate_se_ratio_gate`):

- `warning` when the lower bound is above the warn limit. Verdict CERTIFIED, with a CAVEAT line
  that quotes the ratio and the coverage it implies, as for the tail-shape gate.
- `failed` when the lower bound is above the fail limit. Verdict INVALID.
- the conservative finding when the upper bound is below the conservative limit. Verdict
  CONSERVATIVE from the bootstrap; `failed` in the exact check when its solver is healthy, as
  before.

A ratio estimated past the fail limit whose lower bound is past the warn limit and not the
fail limit is a `warning`. Its CAVEAT line then says that the run could not tell a caveat from
a failure and names the setting that would (`num_bootstrap_draws`,
`num_bootstrap_confirmation_draws` after a second pass, or `num_exact_directions` for the
exact check). If the lower bound is not past the warn limit either, that pass reports nothing
about the ratio, whatever the estimate; the bootstrap does not accept such a first pass ("Two
passes" below).

`check_exact_nonlinear_perturbations` takes the same per-target gate in place of its joint
generalized-eigenvalue range. `se_ratios` and `se_ratio_null_band` are still reported by both
checks, for reading.

**Failed re-solves.** The ratio is read on the converged trials, and leaving trials out can
raise it. An ensemble whose re-solves spread 1.2 times their linear predictions on ordinary
draws and track them on two large ones reads 1.06 whole and 1.20 without those two pairs. So the
lower bound is computed on a floor,

    sqrt( sum over converged (r - mean)^2 / (N - 1) )  /  SD(linearized, all N trials),

which is at most the full ensemble's ratio whatever the failed re-solves would have returned:
they add nothing to the numerator, and their linear predictions, which need no solve, stay in
the denominator. A high-side finding on a censored ensemble therefore stands, which the status
logic of both checks already assumed. With no failed re-solves the floor is the ratio itself.
Every resample counts toward the bound, however few of its trials converged: the floor is zero
when one or none did, and those resamples hold the smallest floors. Leaving them out read fifteen
pairs, two re-solving to 3.2 times their predictions and thirteen failed, as at least 1.17 at
95% confidence; the same ensemble with the thirteen re-solved to zero reads at least 0.

**Operating characteristics.** 300 simulated ensembles per row, in SE units, with linearized
draws `N(0, 1)` and re-solves of known population standard deviation; "old" is the ratio as drawn
outside its simulated range. 100 antithetic pairs, the bootstrap's default:

| Re-solves | True SD ratio | Wald coverage | Old: above range | Old: below range | New: failed | New: warned only | New: conservative |
| --- | --- | --- | --- | --- | --- | --- | --- |
| linear | 1.00 | 95.0% | 1% | 4% | 0 | 0 | 0 |
| wider, a function of the linear draw | 1.02 | 94.5% | 5% | 2% | 0 | 0 | 0 |
| | 1.05 | 93.8% | 12% | 1% | 0 | 9% | 0 |
| | 1.08 | 93.0% | 22% | 0 | 0 | 90% | 0 |
| | 1.12 | 92.0% | 37% | 0 | 2% | 98% | 0 |
| | 1.16 | 90.9% | 50% | 0 | 28% | 72% | 0 |
| | 1.20 | 89.8% | 62% | 0 | 72% | 28% | 0 |
| | 1.25 | 88.3% | 75% | 0 | 94% | 6% | 0 |
| | 1.30 | 86.8% | 83% | 0 | 99% | 1% | 0 |
| | 1.40 | 83.8% | 93% | 0 | 100% | 0 | 0 |
| narrower, a function of the linear draw | 0.95 | 96.1% | 1% | 7% | 0 | 0 | 0 |
| | 0.90 | 97.1% | 0 | 27% | 0 | 0 | 0 |
| | 0.80 | 98.6% | 0 | 93% | 0 | 0 | 87% |
| | 0.70 | 99.5% | 0 | 100% | 0 | 0 | 100% |
| wider, independent of the linear draw | 1.04 | 94.0% | 8% | 0 | 0 | 6% | 0 |
| | 1.12 | 92.0% | 36% | 0 | 6% | 48% | 0 |
| | 1.22 | 89.2% | 82% | 0 | 52% | 36% | 0 |
| | 1.41 | 83.4% | 100% | 0 | 94% | 5% | 0 |

What the table shows, and what the rule costs:

- Linear and near-linear re-solves (ratios of 0.95 to 1.02) are never flagged, where the range
  flagged 5 to 8% of them.
- An excess short of the failing level is reported as a warning and not failed. At a true ratio
  of 1.08 the range failed 22% of ensembles; the gate fails none and warns on 90%.
- At the fail limit itself the gate fails 2% (6% when the excess is independent of the linear
  draw), about what a bound at this confidence level allows.
- Past the limit every ensemble is flagged at one tier or the other, and how many fail depends
  on how far past it the ratio is: 28% at 1.16, 72% at 1.20, 94% at 1.25. The range failed 50%,
  62% and 75% of those, so between the limit and a ratio of about 1.2 the gate fails fewer runs
  than the range did. Those runs read CERTIFIED with a CAVEAT line that quotes the coverage lost
  and says more draws would settle it.
- Excess that is no function of the linear draw is the hard case for a reading that uses the
  linearized draws as its reference. At a true ratio of 1.22 the gate flags 88% and fails 52%,
  where the range failed 82%.

More draws buy the power back. At 400 pairs a true ratio of 1.16 fails on 85% of ensembles and
one of 1.20 on all; one of 1.12 fails on 6%, and linear draws fire nothing. At the exact check's
default of 15 pairs (old range 0.66 to 1.39) there is little power to fail: a true ratio of 1.30
is flagged on 96% and fails on 31% (old: 31%), one of 1.40 fails on 49% (old: 41%), and one of
0.70 is called conservative on 83% (old: 30%).

**Validation on stored runs.** The bootstrap draws saved for the 2026-09-22 addendum's
validation, re-read offline. Runs flagged by the SE comparison, old rule against new:

| Design | Runs | Old: above range | Old: below range | New: failed | New: warned only | New: conservative |
| --- | --- | --- | --- | --- | --- | --- |
| two-cohort, n = 250 | 291 | 31 | 38 | 14 | 63 | 16 |
| two-cohort, n = 500 | 298 | 35 | 38 | 5 | 74 | 20 |
| two-cohort, n = 1,000 | 200 | 11 | 18 | 1 | 17 | 6 |
| two-cohort, n = 5,000 | 100 | 2 | 7 | 0 | 0 | 0 |
| mixed-effects, n = 100 | 140 | 3 | 15 | 0 | 5 | 0 |

The 300 learned-policy runs at n = 1,000 and n = 5,000 were then rerun end to end with this
change, in a single pass of 100 draws (same seeds; estimates and variances unchanged; the two
passes the suite now takes are under "Two passes" below). Verdicts, as certified / conservative /
not certified / invalid, went from 169 / 20 / 0 / 11 to 189 / 10 / 0 / 1 at n = 1,000 and from
87 / 11 / 0 / 2 to 94 / 6 / 0 / 0 at n = 5,000.

- All 13 earlier INVALID verdicts became CERTIFIED, and so did 16 of the 31 CONSERVATIVE ones.
  Ten of the 16 CONSERVATIVE verdicts that remain come from the influence-concentration signal
  with the bootstrap passing; six come from this gate's conservative finding.
- One run at n = 1,000 moved from CERTIFIED to INVALID: a ratio of 1.17 with a lower bound of
  1.119, where the ratio as drawn was 1.04. Its fitted slope is past its clip (0.50 against a
  clip at 0.4), where the adjusted SE treats the policy as fixed and re-solves that land back
  inside the clip do not. The interval covered the true value. Over 5,000 pairs this run's ratio
  is 1.09, under the fail limit, and on nine other sets of 100 pairs its lower bound stayed
  under the limit: this is the bound exceeding the long-run value, which the seed study below
  puts at 6.5% of runs.
- Seventeen of the 189 CERTIFIED runs at n = 1,000 carry the gate's CAVEAT line (16 of those 17
  intervals covered); none does at n = 5,000. In one of the seventeen the ratio is past the fail
  limit (1.13, lower bound 1.07).

**Does a finding track coverage?** On the low side, yes. On the high side, only partly, and
this is the main limit of the change. The NumPy implementation above agrees with the package:
on the 300 rerun deployments its ratios match to five decimals, and its bounds, which are
resampled with other seeds, give the same three counts. So it was run for 20,000 deployments at
each of the three smaller sizes and 2,000 to 3,000 at the larger ones. Share of deployments
with each finding, and the coverage of those deployments' 95% Wald intervals:

| n | All | Old: above range | Old: below range | New: failed | New: warned only | New: conservative |
| --- | --- | --- | --- | --- | --- | --- |
| 250 | 95.4% | 10.6%, cover 94.3% | 12.4%, cover 97.4% | 3.4%, cover 94.4% | 22.7%, cover 95.0% | 5.7%, cover 99.0% |
| 500 | 95.3% | 8.7%, cover 95.3% | 12.7%, cover 97.9% | 0.9%, cover 93.6% | 23.3%, cover 94.9% | 5.6%, cover 98.9% |
| 1,000 | 95.0% | 5.1%, cover 95.4% | 12.8%, cover 97.5% | 0.045% (9 runs, 7 covered) | 10.3%, cover 93.7% | 4.9%, cover 99.2% |
| 5,000 | 96.0% | 3.2% | 6.4% | 0 | 0.07% | 1.2%, cover 97.1% |
| 10,000 | 95.5% | 2.3% | 3.9% | 0 | 0 | 0.25% |
| 20,000 | 96.0% | 3.2% | 2.0% | 0 | 0 | 0 |

- The conservative finding holds at every size: those intervals cover 99%. It picks deployments
  whose fitted slope is just inside its clip (median 0.35 to 0.37 against a clip at 0.4, none
  past it), where re-solves that cross the clip stop responding to the slope. The range called
  more than twice as many runs conservative, and those covered 97.4% to 97.9%.
- At n = 250 and 500 the failing tier fires on 3.4% and 0.9% of deployments, a third and a
  tenth as often as the range's failing side, and those intervals cover about as well as the
  rest (the second figure is 173 deployments). The spread it reports is in the re-solves: the
  median ratio among them is 1.16 to 1.17. More than four fifths of those deployments have a
  fitted slope within 0.1 of zero (median absolute slope 0.04 to 0.05, against 0.26 to 0.30
  overall). The target depends on the slope only through its square, so there the first-order
  sensitivity the sandwich carries is near zero and the second-order term, which the re-solves
  see, is what is left. With a first cohort of 25 or 50 subjects that term is large in the
  re-solves and does not show up as lost coverage.
- At n = 1,000 the failing tier fires on 9 deployments in 20,000, too few to read on their own.
  Pooled over eight sets of draws (below) the runs it fails cover 77%.
- The warning tier picks the same kind of deployment at all three sizes, and those intervals
  cover 93.7% to 95.0%.

So a high-side finding reports a measured departure from linearity in the re-solves. It is a
statement about coverage only as far as the re-solves' distribution is the estimator's -- the
premise the tail gates rest on -- and on this design that does not hold at n = 250 or 500. The
change removes the runs flagged for their draws; it does not make a high ratio a coverage
statement. "Across a family of designs" below asks the same question of 102 designs.

**Why every finding is judged at its bound.** An earlier form of the rule failed a run when its
lower bound cleared the warn limit and the ratio itself was past the fail limit. That has more
power at a given number of draws: on the simulated ensembles of 100 pairs it failed 43%, 88% and
98% of those with a true ratio of 1.12, 1.16 and 1.20, against 2%, 28% and 72%. It was dropped
because its failures belonged to the set of draws as much as to the dataset.

- 200 deployments of the two-cohort design at n = 1,000 were each read on 40 independent sets
  of 100 pairs, with the ratio over 5,000 pairs as the long-run value. No deployment had a
  long-run ratio above the fail limit; 45 were between the warn and fail limits. The earlier
  rule failed 17 of the 8,000 runs, on 7 deployments, none of them on more than 7 of its 40
  sets. Judged at the bound, none failed.
- In the same study the lower bound was above the long-run ratio on 6.5% of runs and the upper
  bound below it on 7.2%, against a nominal 5%. Warnings came to 13.5 per 200 deployments, 99%
  of them on a deployment whose long-run ratio is above the warn limit. Conservative findings
  came to 7.1 per 200, 98% of them on a deployment whose long-run ratio is below the
  conservative limit; such deployments were called on 63% of their sets. Two sets of draws
  disagreed about a deployment's outcome 8.4% of the time, against 17.9% under the range.
- The 20,000 deployments at n = 1,000 were read on eight sets of draws. The earlier rule would
  have failed 695 of the 160,000 runs, and those intervals covered 90.9%. The 44 of them that
  fail at the bound covered 77% (34 of 44). The other 651 covered 91.9%, which is about the
  coverage their CAVEAT line quotes for a ratio of that size. Warned runs with a ratio under the
  fail limit covered 93.5%. So at this size the bound separates the runs whose intervals cover
  worst, and the ratio alone does not.
- One set of draws is not enough to see that. On the package's default set the earlier rule's
  80 failures covered 80% (64 of 80); on the other seven sets they covered 90% to 95%. Of those
  80 deployments, 15 have a ratio above the fail limit over 5,000 pairs.

The price is the power given up between the fail limit and a ratio of about 1.2 at the default
number of draws (table above). Those runs read CERTIFIED with a CAVEAT line that quotes a
coverage below the failing level and says that more draws would settle it.

**Two passes.** The bootstrap takes most of that price back with draws, and charges only the
runs that need them. The suite runs the check with `num_bootstrap_draws` (100) and, when that
pass's draws leave a question open, again with `num_bootstrap_confirmation_draws` (400), and
reports the second run (`check_multiplier_bootstrap_in_passes`). The draws leave a question open
when a gate that reads them reported a finding at either tier (any driver other than
`solver_fragility`), or when some target's estimated ratio is outside the conservative and warn
limits with nothing reported about it. The second run uses the same seed, and a sample of 400
draws begins with the sample of 100, so it is the first pass continued and is exactly the check
at 400 draws. A run is therefore flagged only if 400 draws alone would flag it, and the two
passes can differ from 400 draws throughout only on a run whose first pass raised neither
question.

What more draws buy, on the simulated ensembles of the table above (share failed):

| Re-solves | True SD ratio | Wald coverage | 100 pairs | 200 pairs | 400 pairs |
| --- | --- | --- | --- | --- | --- |
| linear | 1.00 | 95.0% | 0 | 0 | 0 |
| wider, a function of the linear draw | 1.12 | 92.0% | 2% | 4% | 6% |
| | 1.16 | 90.9% | 28% | 62% | 85% |
| | 1.20 | 89.8% | 72% | 97% | 100% |
| wider, independent of the linear draw | 1.22 | 89.2% | 52% | 68% | 92% |

A linear run reads the same at any size, so 400 draws for every run would charge the runs with
nothing to find for the power the others need. On the two-cohort design at n = 1,000 the
analysis took 3.2 times as long with 400 draws as with 100.

The two passes against 400 pairs for every ensemble, 300 ensembles per row whose first 100 pairs
are the first pass:

| Re-solves | True SD ratio | Second pass taken | Failed: two passes | 400 throughout | first pass alone | Warned only: two passes | 400 throughout | Conservative: two passes | 400 throughout |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| linear | 1.00 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| wider, a function of the linear draw | 1.02 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| | 1.05 | 65% | 0 | 0 | 0 | 25% | 30% | 0 | 0 |
| | 1.08 | 99% | 0 | 0 | 0 | 99% | 100% | 0 | 0 |
| | 1.12 | 100% | 6% | 6% | 2% | 94% | 94% | 0 | 0 |
| | 1.16 | 100% | 85% | 85% | 28% | 15% | 15% | 0 | 0 |
| | 1.20 | 100% | 100% | 100% | 72% | 0 | 0 | 0 | 0 |
| | 1.30 | 100% | 100% | 100% | 99% | 0 | 0 | 0 | 0 |
| narrower, a function of the linear draw | 0.95 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| | 0.90 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| | 0.85 | 39% | 0 | 0 | 0 | 0 | 0 | 4% | 4% |
| | 0.80 | 99% | 0 | 0 | 0 | 0 | 0 | 99% | 100% |
| | 0.70 | 100% | 0 | 0 | 0 | 0 | 0 | 100% | 100% |
| wider, independent of the linear draw | 1.04 | 49% | 0 | 0 | 0 | 4% | 5% | 0 | 0 |
| | 1.12 | 93% | 7% | 7% | 5% | 80% | 83% | 0 | 0 |
| | 1.22 | 100% | 92% | 92% | 46% | 8% | 8% | 0 | 0 |
| | 1.41 | 100% | 100% | 100% | 95% | 0 | 0 | 0 | 0 |

- The two passes failed exactly as often as 400 pairs throughout in every row, called
  conservative within a point, and warned within five points, the shortfall being ensembles at
  the warn limit itself.
- No linear ensemble took a second pass, and none with a true ratio from 0.90 to 1.02.
- The estimate is part of the rule for a reason. Taking the second pass only when the first
  reported a finding failed the independent excess of 1.22 on 83% in place of 92%,
  warned on the independent 1.12 on 40% in place of 83%, and called 0.80 conservative on 87% in
  place of 100%: at 100 pairs a real excess often has its estimate past the limit and its
  bound short of it, and that pass reports nothing.

End to end on the two-cohort design, the 200 learned-policy deployments at n = 1,000 were run
three ways with the same seeds:

| Bootstrap | Certified / conservative / not certified / invalid | Second passes | Time |
| --- | --- | --- | --- |
| 100 draws throughout | 189 / 10 / 0 / 1 | | 1 |
| 400 draws throughout | 188 / 12 / 0 / 0 | | 3.2 |
| two passes | 188 / 12 / 0 / 0 | 56 | 1.6 |

- Every deployment's verdict in two passes is the one 400 draws throughout gives. The 56 second
  passes reproduce the 400-draw runs exactly, and the 144 single passes the 100-draw runs. One
  deployment differs in status: its first pass raised no question (a ratio of 1.042) where 400
  draws warn (1.059, lower bound 1.048).
- 27 second passes followed a finding and 29 an estimate past a limit with nothing reported. By
  first and second status: 21 warning and warning, 20 passed and passed, 9 passed then warning,
  5 warning then passed, 1 failed then warning.
- The one INVALID of the single pass (a ratio of 1.17 with a lower bound of 1.119) reads 1.105
  with bounds of 1.075 and 1.133 on the 400 draws that begin with the same 100: CERTIFIED with
  the CAVEAT line.
- Three verdicts moved from CERTIFIED to CONSERVATIVE and one the other way, because more draws
  find an overstated SE more often (next paragraph). All 12 CONSERVATIVE intervals covered, ten
  of them from this gate.
- 20 of the 188 CERTIFIED runs carry the CAVEAT line (18 of those intervals covered), and in
  none is the ratio past the fail limit.
- The tail-coverage gates warned on 4 deployments at 100 draws and on none at 400.

At n = 5,000, 3 of the 100 deployments took a second pass, each for an estimate under the
conservative limit, and one of them became CONSERVATIVE: 93 / 7 / 0 / 0, against 94 / 6 / 0 / 0
in a single pass, in the same time to within 2%.

Across sample sizes, the NumPy implementation was run with 400 pairs whose first 100 are the
first pass: 20,000 deployments at each of the three smaller sizes and 5,000 at n = 5,000. Its
ratios match the package's at both sizes on the 200 rerun deployments, and it models the SE
ratio's gate alone. Share of deployments with each finding, and those intervals' coverage:

| n | Second pass taken | Failed: one pass | two passes | 400 throughout | Warned only: one pass | two passes | 400 throughout | Conservative: one pass | two passes | 400 throughout |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 250 | 42% | 3.4%, cover 94.4% | 5.6%, cover 94.6% | 5.6% | 22.7% | 24.0%, cover 95.1% | 24.4% | 5.7% | 6.8%, cover 98.8% | 6.9% |
| 500 | 44% | 0.9%, cover 93.6% | 1.4%, cover 93.8% | 1.4% | 23.3% | 27.7%, cover 95.0% | 28.2% | 5.6% | 7.0%, cover 98.8% | 7.1% |
| 1,000 | 34% | 9 runs | 8 runs | 8 runs | 10.3% | 16.0%, cover 93.9% | 16.8% | 4.9% | 6.4%, cover 98.7% | 6.6% |
| 5,000 | 4% | 0 | 0 | 0 | 0.12% | 0.16% | 0.16% | 1.2% | 2.1%, cover 96.2% | 2.2% |

- The two passes fail exactly the deployments that 400 pairs throughout fail, at every size,
  and warn and call conservative within a point of it.
- More draws sharpen the limit recorded under "Does a finding track coverage?", they do not
  cure it. At n = 250 and 500 the failing tier fires on 5.6% and 1.4% of deployments in two
  passes, against 3.4% and 0.9% in one, and those intervals cover about as well as the rest
  (94.6% and 93.8%, against 95.4% and 95.3% for all deployments). They are the same kind of
  deployment as before: 82% and 94% have a fitted slope within 0.1 of zero, and the median
  ratio among them is 1.15. The excess is in the re-solves, and the larger sample establishes
  it more often. At n = 1,000 and 5,000 the failing tier is unchanged.
- On this design at n = 250 to 1,000 a third to two fifths of deployments take the second pass,
  since that many sit near a limit. At n = 5,000, 4% do.
- At n = 5,000 the 104 intervals called conservative in two passes cover 96.2%, a sample too
  small to tell 95% from 98%.

The seed study above was repeated with 400 pairs (200 deployments, 20 sets each). No run failed
under either rule. The lower bound was above the long-run ratio on 5.6% of runs and the upper
bound below it on 6.4% (6.5% and 7.2% at 100 pairs). Deployments whose long-run ratio is below
the conservative limit were called on 88% of their sets (63%). Two sets disagreed about a
deployment's outcome 6.0% of the time (8.4%): more draws do not settle a deployment whose
long-run ratio sits at a limit, and 45 of these 200 are between the warn and fail limits.

Failed re-solves alone do not bring a second pass. A first pass whose only complaint is how many
re-solves failed (`indeterminate`, or `failed` with `solver_fragility` its only driver) is
reported as it is, and so is one too thin to read. The first version of the rule continued any
pass that was not `passed`, and one simulated deployment of another design showed what that does:
4 of its 200 re-solves failed at 100 draws (`indeterminate`, NOT CERTIFIED) and 22 of 800 at 400,
where the exact binomial bound clears `bad_direction_probability_target` and the check is
`failed` (INVALID). The converged draws' ratios were 0.976 to 0.991 at the first size and 0.981
to 0.997 at the second, so nothing about their spread was in question. The failure-rate rule was
set at the first pass's size; continuing such runs would move its operating point to a size it
has not been examined at, on the runs whose re-solves cost the most. Both readings say not to
rely on the bootstrap. Applied to the first passes stored with the 300 two-cohort deployments
above, the narrowed rule takes the second pass on exactly the same deployments as the first
version did, so the tables above stand.

Limits of the two passes. A run that takes the second pass re-solves the first pass's draws
again, so it costs both sizes together. Where a high-side finding is not a coverage finding,
the second pass makes more of them (the table by sample size above). Of the readings short of a
finding, only the SE ratio's estimate brings a second pass: a tail-coverage or mean-shift
reading past its level without a finding does not. Whether the failure-rate rule should be
read at the larger size is left open. The exact check has one pass. And the end-to-end
comparison in this section is one design at two sample sizes; the mixed-effects design was
not rerun. The three sections below add a study of the bound, 102 two-cohort designs read by
the NumPy implementation, and five of those and three cells of a second design run through
the package.

**How often the bound misses.** The seed study above put the bound's miss rate at 6.5% and 7.2%
per side on one design. To see what that rate depends on, ensembles were simulated with a known
ratio: linearized draws `N(0, 1)` in antithetic pairs and re-solves built from them in 16 ways,
2,000 ensembles for each at 15, 50, 100 and 400 pairs. In ten of the 16 the re-solve is a
function of the linear draw (wider through `sinh` or a quadratic term, narrower through `asinh`
or a clip), and in six it is the linear draw plus an independent part (normal or `t` with 5
degrees of freedom); the true ratios run from 0.72 to 1.25. A finding rests on one bound: the
lower one for a ratio above 1, the upper one for a ratio below 1. Share of ensembles in which
that bound is on the wrong side of the true ratio, against a nominal 5%:

| Pairs | Re-solve a function of the linear draw (10 shapes) | Re-solve with an independent part (6 shapes) | Mean over the 16 | Worst |
| --- | --- | --- | --- | --- |
| 15 | 0.1% to 2.3% | 5.8% to 8.3% | 3.2% | 8.3% |
| 50 | 0.4% to 2.6% | 4.8% to 7.8% | 3.0% | 7.8% |
| 100 | 0.8% to 2.9% | 4.2% to 6.0% | 3.1% | 6.0% |
| 400 | 1.7% to 4.0% | 4.1% to 6.0% | 3.5% | 6.0% |

- The bound a finding rests on is conservative when the re-solve is a function of the linear
  draw, because the linear draws in the denominator then carry the same sampling error as the
  re-solves in the numerator, and about nominal when the excess is independent of it. The seed
  study's 6.5% and 7.2% are close to the top of the second column. With 15 pairs the worst
  case is 8.3%, so a failure of the exact check at its default size is a weaker statement than
  one of the bootstrap.
- The other bound is poor when the excess comes from rare large draws. With a ratio above 1
  that is a function of the linear draw, the upper bound was below the true ratio in 24% to 29%
  of ensembles of 100 pairs and 15% to 20% of ensembles of 400 (51% to 54% at 15 pairs); with
  an independent part, 5% to 9% at either size. With a ratio below 1 the lower bound was above
  it in 11% to 16% at 100 pairs and 8% to 11% at 400. No finding rests on that bound. Its cost
  is power: the resampled ratios sit low when the sample happens to lack the large draws, so
  such a run is failed less often than its true ratio warrants.
- Five other bounds were computed on the same ensembles: the percentile with 2,000 resamples,
  the reflected percentile, BCa, a jackknife standard error on the log ratio with a `t`
  quantile, and the bootstrap-`t`. None repairs the weak side without a cost elsewhere. At 100
  pairs BCa's weak-side miss rate is 17% to 21% for a ratio above 1 and its finding-side rate
  rises to a mean of 4.9% (worst 6.4%); the bootstrap-`t` reaches 12% to 14% with intervals
  1.47 times as wide (11.9 times at 15 pairs); the jackknife's finding-side rate is 2.7% on
  average (worst 5.1%) with a weak side of 20% to 24%; the reflected percentile's finding-side
  rate is 7.9% on average at 15 pairs. Ten times the resamples changes no rate by more than a
  point. The percentile bound with 200 resamples is kept.

**Across a family of designs.** The validation above is one two-cohort design at several sample
sizes and one mixed-effects design, and the question it leaves is whether the verdicts follow
coverage anywhere else. The NumPy implementation was run on 102 two-cohort designs, 10,000
deployments each at n = 250 and n = 1,000 and 4,000 each at n = 4,000 (816,000 in all), with 400
pairs per deployment whose first 100 are the first pass. Every deployment was read under the
rule of this addendum with its two passes and, on the same first 100 pairs, as 2.1.0 read it
(the ratio as drawn against its simulated range, 0.863 to 1.144). The designs:

- 48 vary the validation's design (treatment effect `1 + x^2`, unit noise variances, clip on the
  slope at 0.40): n of 250, 1,000 and 4,000, a first cohort of 5%, 10%, 25% and 50% of
  subjects, and a true slope of 0, 0.10, 0.25 and 0.35.
- 27 are harder: effect `1 + 3 x^2`, first-cohort noise variance 2, second-cohort noise
  variance 0.5, clip at 0.45, first cohorts of 10%, 25% and 50%, true slopes of 0, 0.25 and 0.40.
- 27 are built to break the interval: effect `1 + 8 x^2`, noise variances 6 and 0.1, clip at
  0.48, the same cohort shares, true slopes of 0.25, 0.35 and 0.45.

The true value is the target at the true slope, `(1/4 + k/12 - b^2/3 - k b^2/5) / (1/4 - b^2/3)`
for an effect `1 + k x^2`. Coverage of the 95% Wald interval ranges from 55.6% to 96.5% over the
designs; 58 cover 94% or more. Share of deployments with each finding, and those intervals'
coverage, with the designs grouped by how well their intervals cover:

| Coverage of the design's intervals | Designs | 2.1.0: above range | 2.1.0: below range | Failed | Warned only | Conservative | No finding | Missed intervals that were failed: 2.1.0 / now |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 94% or more (mean 95.0%) | 58 | 7.7%, cover 94.8% | 8.1%, cover 97.6% | 2.8%, cover 94.5% | 15.0%, cover 94.9% | 4.1%, cover 99.0% | 78.1%, cover 94.9% | 8% / 3% |
| 92% to 94% (mean 93.1%) | 9 | 23.3%, cover 90.5% | 22.8%, cover 98.7% | 20.3%, cover 90.5% | 19.5%, cover 93.0% | 18.5%, cover 99.3% | 41.7%, cover 91.5% | 32% / 28% |
| 88% to 92% (mean 90.0%) | 8 | 34.7%, cover 83.7% | 27.7%, cover 99.7% | 32.3%, cover 83.3% | 16.7%, cover 87.8% | 24.5%, cover 99.8% | 26.5%, cover 90.4% | 57% / 54% |
| 80% to 88% (mean 85.0%) | 10 | 38.0%, cover 75.9% | 32.2%, cover 99.5% | 37.6%, cover 76.3% | 9.8%, cover 74.9% | 28.7%, cover 99.7% | 23.9%, cover 85.4% | 61% / 60% |
| under 80% (mean 70.5%) | 17 | 50.2%, cover 49.8% | 34.3%, cover 99.9% | 49.8%, cover 49.9% | 5.0%, cover 57.6% | 32.0%, cover 100.0% | 13.2%, cover 82.2% | 86% / 85% |

- Where the interval undercovers, the gate fails nearly as many deployments as the range did,
  and the same kind: 20% to 50% of them, holding 28% to 85% of the intervals that miss. At
  n = 1,000 and 4,000 (24 designs covering under 92%) the failed deployments hold 86% of the
  misses and the failed and warned ones together 94%; the 18% of deployments with no finding
  cover 93.1%.
- Where the interval covers, the gate fails 2.8% of deployments and the range failed 7.7%. The
  range's failures there are the 2.5% of linear runs it fails by construction plus the excess
  described next; the gate's are the excess alone. More than 1% of deployments fail in 16 of
  the 58 designs: the 12 with a first cohort of 50 or fewer, two of the harder designs with a
  true slope of 0, and two in which the failed intervals cover 86% and 53%.

| Designs covering 94% or more | Designs | 2.1.0: above range | Failed | Range over the designs | Warned only | Second pass taken |
| --- | --- | --- | --- | --- | --- | --- |
| First cohort of 50 subjects or fewer | 12 | 11.1%, cover 95.0% | 6.9%, cover 94.7% | 2.6% to 10.3% | 22.6%, cover 95.0% | 45% |
| Larger first cohort, true slope 0, effect `1 + 3 x^2` | 5 | 18.7%, cover 95.9% | 11.2%, cover 96.4% | 0 to 53.0% | 28.0%, cover 95.8% | 48% |
| Larger first cohort, true slope 0, effect `1 + x^2` | 9 | 6.4%, cover 94.6% | 30 of 66,000 runs, all covered | 0 to 0.2% | 13.9%, cover 95.0% | 23% |
| Larger first cohort, true slope not 0 | 32 | 4.9%, cover 93.9% | 0.3%, cover 79.7% | 0 to 4.1% | 9.5%, cover 94.4% | 20% |

- In the 32 sound designs of the last row the gate fails 0.3% of deployments, and those
  intervals cover 79.7%: they are the right ones. The range failed 4.9% there, and those
  covered 93.9%.
- The other failures in sound designs are the excess recorded under "Does a finding track
  coverage?", and the family shows what governs it. The target depends on the slope through
  its square. A deployment whose fitted slope is near zero has an adjusted SE with almost no
  first-stage term, and re-solves whose slopes move away from zero by the first cohort's
  sampling error see the second-order term. The ratio is then truly above its limit: the
  median absolute slope among the failed deployments is 0.04 to 0.08 in those designs. Whether
  the interval is wrong depends on where the true slope is, which the data at hand cannot
  say. With a first cohort of 50 and n = 1,000, the failed deployments cover 96.3% when the
  true slope is 0, 94.9% at 0.10, 92.5% at 0.25 and 88.4% at 0.35. In the harder designs with
  a first cohort of 400 and n = 4,000 they cover 97.4% at a true slope of 0, 72.8% at 0.25 and
  57.3% at 0.40.
- So the failing tier's false alarms are deployments whose fitted slope lands where the target
  is flat in the slope while the second-order term is not negligible beside the second
  cohort's noise. That happens in designs whose true slope is there, and in designs whose
  first cohort is so small that the fitted slope is mostly noise wherever the true one is
  (with 12 subjects the failed intervals cover 94.8% to 95.6% at every true slope). They go
  away as the first cohort grows. With the validation's settings the gate fails 9.2%, 6.5%
  and 5.0% of deployments at first cohorts of 12, 25 and 50 subjects, 0.2% at 62, and 36 of
  224,000 at 100 or more. In the harder designs at a true slope of 0 it fails 53.0% at
  n = 4,000 with a first cohort of 400 (coverage 96.5%) and none of 4,000 with one of 1,000.
  That 53% is the largest share failed in any design that covers, and 2.1.0 failed 50.8%
  there.
- The conservative finding holds everywhere: those intervals cover 99.0% to 100% in every
  group, and the finding takes 18% to 32% of deployments in the designs that undercover.
- The warning tier is common in sound designs (15.0% of deployments) and says little about
  them: those intervals cover 94.9%, the same as the deployments with no finding. In the
  designs that undercover the warned intervals cover 58% to 93%, below the deployments with no
  finding in every group but one.
- Two passes fail the deployments that 400 pairs throughout would: the two differ on 20 of the
  816,000. They warn on 0.5% fewer and call 0.1% fewer conservative, where the first pass
  raised no question. A single pass of 100 pairs fails 1.7% in the sound designs and 16.7% to
  46.8% in the others, against 2.8% and 20.3% to 49.8%. The second pass is taken on 29% of
  deployments in the sound designs and on 66% to 91% in the others.

Most of what is lost in this family is lost where the fitted slope is past its clip, and
"no finding" is trustworthy only inside it:

| Coverage of the design's intervals | Fitted slope | Share of deployments | Coverage | Failed | Warned only | Conservative | No finding |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 94% or more | inside the clip | 83% | 95.5% | 3.3%, cover 95.0% | 17.8%, cover 95.0% | 5.0%, cover 99.0% | 74.0%, cover 95.4% |
| | past the clip | 17% | 93.0% | 0.5%, cover 77.2% | 1.8%, cover 89.9% | 0 | 97.7%, cover 93.1% |
| 92% to 94% | inside the clip | 75% | 95.9% | 21.1%, cover 93.3% | 19.7%, cover 94.8% | 24.5%, cover 99.3% | 34.7%, cover 95.8% |
| | past the clip | 25% | 84.2% | 18.0%, cover 80.7% | 18.8%, cover 87.2% | 0 | 63.2%, cover 84.3% |
| 88% to 92% | inside the clip | 62% | 93.4% | 19.8%, cover 77.0% | 15.7%, cover 90.9% | 39.4%, cover 99.8% | 25.1%, cover 97.8% |
| | past the clip | 38% | 84.3% | 52.8%, cover 87.2% | 18.4%, cover 83.3% | 0 | 28.8%, cover 79.7% |
| 80% to 88% | inside the clip | 69% | 93.8% | 26.6%, cover 84.5% | 7.7%, cover 84.3% | 41.3%, cover 99.7% | 24.3%, cover 96.8% |
| | past the clip | 31% | 65.2% | 62.4%, cover 68.3% | 14.7%, cover 63.5% | 0 | 22.9%, cover 57.9% |
| under 80% | inside the clip | 61% | 90.2% | 27.5%, cover 67.7% | 3.7%, cover 85.3% | 52.5%, cover 100.0% | 16.3%, cover 97.7% |
| | past the clip | 39% | 40.0% | 84.6%, cover 40.9% | 7.1%, cover 35.1% | 0 | 8.3%, cover 35.2% |

- With the slope inside its clip, deployments with no finding cover 95.4% to 97.8% in every
  group, including the designs whose intervals cover under 80% overall.
- With the slope past its clip the adjusted SE treats the policy as fixed, and the gate sees
  that only when re-solves come back inside the clip. Where the first cohort is noisy they do,
  and the gate fails 53% to 85% of those deployments in the three worst groups. Where it is
  not, they do not: in the designs covering 92% or more, 63% to 98% of such deployments have no
  finding and cover 84% to 93%. The caveat below on clipped slopes stands, now with its reach.

The limits come from a normal estimate whose standard deviation is the ratio times the reported
SE. Pooled over all 102 designs, deployments with the slope inside its clip cover close to what
that model gives, up to a ratio of about 1.2, and worse than it beyond:

| Estimated ratio | under 0.80 | 0.80 to 0.85 | 0.85 to 0.90 | 0.90 to 0.95 | 0.95 to 1.00 | 1.00 to 1.05 | 1.05 to 1.10 | 1.10 to 1.15 | 1.15 to 1.20 | 1.20 to 1.30 | 1.30 to 1.50 | over 1.50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Share of deployments | 18.2% | 2.1% | 4.0% | 4.6% | 7.8% | 35.3% | 11.3% | 6.1% | 2.8% | 2.9% | 2.7% | 2.2% |
| Coverage | 99.7% | 98.7% | 98.2% | 97.0% | 96.1% | 95.0% | 94.3% | 93.1% | 91.4% | 86.6% | 81.1% | 57.9% |
| Normal model at the group's median ratio | 99.9% | 98.3% | 97.5% | 96.5% | 95.5% | 94.5% | 93.3% | 92.0% | 90.6% | 88.5% | 84.7% | 74.0% |

That agreement is an average over the family and not a property of each design. In the 48
designs with the validation's settings, coverage is 94% to 95% at every ratio from 1.00 to
1.30; in the 27 built to break the interval it is 70% to 77% over the same range. The coverage
a CAVEAT line quotes is the model's, so it is about right across designs like these and can be
off by several points either way in a given one.

A higher fail limit would trade the false alarms for power. Share of deployments failed if the
lower bound had to clear other limits, with the passes as they are:

| Fail limit (Wald coverage it stands for) | Designs covering 94% or more | 92% to 94% | 88% to 92% | under 88% |
| --- | --- | --- | --- | --- |
| 1.08 (93.0%) | 7.6% | 29.2% | 40.9% | 48.6% |
| 1.116, the limit (92.1%) | 2.8% | 20.3% | 32.3% | 45.2% |
| 1.15 (91.2%) | 0.9% | 15.1% | 26.9% | 42.2% |
| 1.20 (89.8%) | 0.1% | 9.8% | 21.1% | 37.4% |
| 1.25 (88.3%) | 0.0% | 6.2% | 16.5% | 33.0% |

The limit is left where the failing floor puts it. Moving it to 1.20 would remove nearly all of
the failures in sound designs and a third of those in the designs covering 88% to 92%, and the
failures it removes in sound designs are the ones whose validity turns on where the true slope
is.

**Through the package.** The family above models one gate. Five of its designs at n = 1,000
were run through the package with the full suite and the two passes, 200 deployments each, to
see whether the verdict behaves as the gate alone does. Verdicts, with the coverage of those
intervals:

| Design | Coverage | CERTIFIED | CONSERVATIVE | NOT CERTIFIED | INVALID | Failed in the family's run | Missed intervals that were INVALID |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Validation's settings, first cohort of 50, true slope 0 | 96.0% | 150, cover 94.7% | 35, all covered | 0 | 15 (7.5%), all covered | 7.0% | 0 of 8 |
| Harder, first cohort of 250, true slope 0 | 97.0% | 159, cover 96.2% | 10, all covered | 0 | 31 (15.5%), all covered | 14.8% | 0 of 6 |
| Harder, first cohort of 250, true slope 0.25 | 91.5% | 133, cover 92.5% | 46, 45 covered | 0 | 21 (10.5%), 15 covered | 11.7% | 6 of 17 |
| Harder, first cohort of 100, true slope 0.25 | 85.0% | 7, 3 covered | 97, 96 covered | 15, 14 covered | 81 (40.5%), cover 70.4% | 44.9% | 24 of 30 |
| Built to break, first cohort of 250, true slope 0.25 | 78.0% | 1, missed | 38, 37 covered | 54, all covered | 107 (53.5%), cover 60.7% | 50.9% | 42 of 44 |

- The package's INVALID share is the family's failed share to within sampling error in all
  five, and every INVALID verdict carries `se_ratio_above`. So what the family says about the
  failing tier is what the verdict does.
- In the two designs that cover, all 46 INVALID verdicts rest on `se_ratio_above` alone and all
  46 intervals covered. These are the false alarms of the previous section, at the rates it
  gives. In the three that undercover, 35 of the 209 INVALID verdicts rest on it alone and the
  rest carry a mean-shift or tail-coverage failure as well. A second failure driver does not
  separate the two kinds, though: in the third design 18 of the 21 INVALID verdicts rest on
  `se_ratio_above` alone, and those 21 intervals cover 71%.
- The rest of the suite adds caution on the low side. The 54 NOT CERTIFIED verdicts of the last
  design have a median ratio of 0.76, each with a tail-location failure, and all of those
  intervals covered; the family's run calls such deployments conservative.
- CERTIFIED means less as the design gets worse: 92.5% of those intervals cover in the third
  design (6 of the 10 that miss have a slope past its clip), and almost nothing is CERTIFIED in
  the last two.

Three cells of a second design were run the same way. In it the policy is re-fit during the
study: each subject has 50 decision times, a pooled least-squares algorithm (an intercept and
the previous reward as state features) is updated every five decision times, action
probabilities come from a logistic function of the estimated treatment effect held between 0.1
and 0.9, and the three targets are the coefficients of a least-squares model of the reward (an
intercept, the previous reward, the action). True values are means over 30 deployments of
10,000 subjects. With 200 to 300 deployments a cell, a coverage figure carries a standard
error of 1.5 to 2 points.

| Cell | Deployments | Coverage of the three targets | CERTIFIED | CONSERVATIVE | NOT CERTIFIED | INVALID | Second pass taken |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 25 subjects | 300 | 90.0%, 93.0%, 92.3% | 278 (92.7%), cover 90.3%, 92.4%, 92.4% | 12 | 3 | 7 | 14 |
| 50 subjects | 200 | 93.0%, 93.0%, 93.5% | 197 (98.5%), cover 92.9%, 92.9%, 93.4% | 2 | 0 | 1 | 0 |
| 50 subjects, logistic function five times as steep | 200 | 91.0%, 95.0%, 91.0% | 89 (44.5%), cover 91.0%, 95.5%, 87.6% | 2 | 18 | 91 (45.5%), cover 91.2%, 93.4%, 93.4% | 130 |

- Undercoverage that comes from the sample's size alone draws no finding. With 25 subjects the
  intervals cover 90% to 93% and 92.7% of deployments are CERTIFIED. The re-solves agree with
  the linearization (median ratio 1.008 to 1.010, 95th percentile under 1.04), and the SE is
  about right on average: the root-mean-square error is 1.06, 1.00 and 1.01 times the
  root-mean-square SE. What costs coverage is the sampling error of the variance estimate
  itself (the SE's standard deviation over deployments is 18% to 25% of its mean), which a
  comparison of re-solves with a linearization around the same fit cannot show. A `t` quantile
  with 24 degrees of freedom would give 91.7%, 94.3% and 94.3%.
- With 50 subjects nothing is in question: 98.5% of deployments are CERTIFIED, the ratios sit
  at 1 (95th percentile 1.013), and no second pass is taken.
- With the steeper policy, INVALID is mostly the failure-rate rule, which this addendum does
  not change. Half the deployments lose more than 1% of their re-solves, 75 of the 91 INVALID
  verdicts carry `solver_fragility` (64 rest on it alone), and the first pass alone failed 84.
  Those 75 deployments' intervals cover 94.7%, as well as the rest. The 22 INVALID verdicts
  that carry `se_ratio_above` are the worse ones: 56 of their 66 intervals cover (84.8%; 77.3%
  and 81.8% for the intercept and the action). The same holds short of failure: the 30
  CERTIFIED deployments whose report carries the ratio's caveat cover 88.9%, and the 59 without
  it 92.7%. So the ratio's findings point at the worse intervals in this cell, and the verdict
  as a whole does not: INVALID intervals cover 92.7% and all intervals 92.3%.

**Caveats.**

- The limits carry the floors' coverage scale, which is a choice of tolerance, not a calibration
  against outcomes; the confidence level and the resample count are defaults.
- The bound is a resampling percentile. The side a finding rests on misses the true ratio on
  0.1% to 4.0% of ensembles when the re-solve is a function of the linear draw and on 4.1% to
  8.3% when its excess is independent of it, the top of that range at 15 pairs ("How often the
  bound misses"; 6.5% and 7.2% in the seed study). Re-solves with a true ratio at the fail
  limit whose excess was independent of the linear draw failed on 6% of ensembles of 100 pairs
  and 9% of ensembles of 15; at the warn limit 6% and 8% were flagged. The other side is poor
  for excess that comes from rare large draws; that costs power and produces no finding.
- A high-side finding reports nonlinearity in the re-solves, and how far that is a coverage
  finding depends on the design ("Across a family of designs"). Where the fitted nuisance
  parameter lands at a point where the target is flat in it, because its true value is there
  or because the cohort that estimates it is very small, the failing tier fires on
  deployments whose intervals cover: 2.6% to 10.3% of them with a first cohort of 50 or fewer,
  and 53% in the worst design found. That family is one kind of design, with one update of
  the policy and one target.
- No finding is not a clearance. The re-solves do not show a policy parameter sitting on a
  clip unless they leave it, and they do not show a variance estimate that is noisy because
  the sample is small ("Through the package").
- The failure-rate rule is not part of this change and was not calibrated here. In the one
  cell where it decided most verdicts, it failed 37.5% of deployments and those intervals
  covered 94.7% ("Through the package").
- The seed study and the eight-set comparison are one design at one sample size.
- The gate sees few of the deployments of the two-cohort design in which the fitted slope is
  past its clip, where the adjusted SE treats the policy as fixed. Those intervals cover 91.1%
  at n = 1,000 (19.5% of deployments) and 81.3% at n = 5,000 (2.5%). At n = 1,000 the gate
  fails 3 of those 3,907 deployments and warns on 31 more: unless the slope is close to the
  clip, the re-solves stay past it as well. Nothing else in the suite separates them: in the
  n = 1,000 rerun 36 of the 37 such runs read CERTIFIED. "Across a family of designs" gives
  the same split for 102 designs.
- The exact check's comparison is now per target. Its joint range covered every linear
  combination of the targets; a distortion that no single reported target shows is no longer
  judged, as it never was by the bootstrap.
- Round 2's reading of the range's flags (below-range flags "track genuine over-inflation",
  above-range ones "small-J band noise") and the verdict counts of the 2026-09-22 addendum were
  measured under the range and are left as recorded. The ADS-142 cells are not re-read here.

**Names.** `failure_drivers` and `warning_drivers` keep `se_ratio_above` and `se_ratio_below`;
`se_ratio_above` now appears in `warning_drivers` at its warning tier, as `mean_shift` does, and
the warning tier's sentence is emitted whatever decided the check's status.
`se_ratio_band_unevaluable_targets` is kept and equals the new `se_ratio_unjudged_targets`.
The exact check's `se_ratios_within_tolerance` now records the per-target gate's outcome. The
summary's key for the `bootstrap` certification basis reads "the bootstrap comparison ran and
nothing in it failed": a warning-tier width finding leaves the verdict CERTIFIED without the
variance having been confirmed (`variance_confirmed` is false), so the key no longer says the
standard errors agreed.
