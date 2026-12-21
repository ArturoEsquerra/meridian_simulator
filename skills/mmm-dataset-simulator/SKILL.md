---
name: mmm-dataset-simulator
description: >-
  Generates synthetic Marketing Mix Model (MMM) datasets with known
  ground-truth ROI using the meridian_simulator package, and delivers a
  runnable Colab notebook containing the simulation, the data, and a
  correctly-specified Google Meridian reference model scored against the truth.
  Use when someone asks to simulate, generate, mock up or create MMM data,
  marketing mix model data, a media mix dataset, synthetic media/spend/sales
  data, an MMM training or test dataset, an MMM case study or challenge, or
  asks for a dataset with known or true ROI per channel, or wants to validate
  or benchmark a Meridian model against a known answer. Don't use for fitting,
  visualizing, or optimizing a Meridian model on an existing real-world
  dataset.
---

# MMM dataset simulator

Turn a plain-language description of a market into a simulated MMM dataset with
known ground truth, plus a Colab notebook that fits a correct Meridian model to
it and scores the recovery.

Most people asking for this are **not Python users**. They describe a market in
a sentence and want a notebook and a CSV back. Do the work for them: do not hand
back code snippets and instructions to assemble, and do not make them choose
parameters they did not mention.

## How this works

Everything is a deterministic function of one **spec JSON** file. Your only
creative job is turning the request into that spec. The scripts handle the rest,
which keeps results reproducible and keeps you from hand-writing simulator code.

```
request -> spec.json -> validate_spec.py -> simulate.py -> make_notebook.py -> deliverables
```

Run the scripts; do not reimplement them inline. They encode calibration logic
that is easy to get subtly wrong.

## Workflow

### Step 1 — Choose an output folder and write the spec

Pick an output directory `OUT_DIR` where generated CSVs and the instructor-only
`*_GROUND_TRUTH.pkl` file belong:

* If the user named a folder, use it.
* If the current working directory is a shared or snapshot-backed monorepo
  checkout (where deleted files stay in snapshot history and top-level folders
  like `calendar/` can shadow Python's standard library), **never** write
  outputs into the repo — use `$HOME/mmm_simulations/<slug>` (or the session's
  private scratch/artifact directory) instead.
* Otherwise, use `./<slug>` in the user's project folder.

Create `$OUT_DIR/spec.json` from the request. Read the
[spec reference](resources/spec.reference.md) for every field, its default, and
what it does. The only **required** fields:

* `date_range.start` / `date_range.end`
* `channels[]` with `name`, `spend_share` and `true_roi` for each

Everything else has a sensible default. In particular **do not invent adstock,
saturation or volume values** — leave them out and the channel's name selects a
funnel-appropriate archetype (Search gets short carryover and a click-based
volume; TV gets long carryover and huge impression volume). Only set them
explicitly if the user asked for a specific carryover or saturation.

Map the request like this:

| User says | Spec |
|---|---|
| "state-level", "by state", "US states" | `geography: {level: "us_states", n_geos: 20}` |
| "Mexico state-level", "Mexican states" | `geography: {level: "mx_states", n_geos: 20}` |
| "UK regions" | `geography: {level: "uk_regions", n_geos: 12}` |
| "national", "one market", "country-level" | `geography: {level: "national"}` |
| named regions | `geography: {level: "custom", geo_names: [...]}` |
| "Jan 2024 to Aug 2026" | `date_range: {start: "2024-01-01", end: "2026-08-31"}` |
| "Search [ROI 2.5x]" | `{name: "google_search", true_roi: 2.5, spend_share: ...}` |
| "YouTube with R&F [ROI 1.8x]" | `{name: "youtube", true_roi: 1.8, spend_share: ..., kind: "rf"}` |
| "organic sales", "organic search/social" | `organic_channels: [{name: "organic_search"}]` |
| "3 control variables" | 3 entries in `controls` — pick realistic ones (see below) |
| "3 collinear distractors" | 3 entries in `collinear_distractors` |
| "variables that look causal but aren't", "decoys", "GQV driven by media but with no real effect" | `endogenous_distractors` |
| "brand", "upper funnel", "brand equity", "full funnel", "two-stage", "does YouTube build the brand?", "branded search as a mediator", "is TV undervalued?" | `brand_mediator` — see **Full funnel** below |
| "realistic geo sizes", "big and small markets", "skewed population" | `geography.heterogeneous_population: true` |
| "media isn't spread evenly across markets", "regional campaigns", "test markets" | per-channel `geo_intensity_cv` (≈0.35) |
| "big cities get more media per head", "urban skew" | `geo_intensity_pop_corr` (≈0.4) |
| "promos", "Black Friday", "Hot Sale" | `promo_events` with `dates` or `weeks` |
| "incrementality test", "geo holdout", "lift study" | `experiments` |
| "noisy data", "messy sales data" | raise `kpi.noise_pct` (0.03 default, 0.10 = noisy) |
| "media should drive X% of sales" | `kpi.media_revenue_share` |
| "hard", "a challenge", "traps" | add distractors + `seasonal_flighting` + noise |

**Resolving the two common ambiguities.** Do not stop and ask about these;
choose and say what you chose in your summary.

* *"organic sales"* — if they name a channel ("organic search", "organic
  social"), add an `organic_channels` entry. If they just say "organic sales"
  generically, that is the **baseline**, which always exists; keep
  `kpi.media_revenue_share` at ~0.30 so ~70% of revenue is non-media, and say so.
* *spend shares that don't sum to 1* — they are renormalised automatically and
  a warning is emitted. Report the renormalisation.

Only ask the user a question when something is genuinely unresolvable — for
example channels named with no ROI given at all, or a date range under a year.

If the user gives **no** spend shares, split evenly and say so. If they give no
control variables but the market obviously needs them, add `gdp_index` and
`consumer_confidence` and say you did.

Sensible control names (the archetype table recognises these and sets a
plausible effect size, persistence and trend): `gdp_index`, `cpi`,
`consumer_confidence`, `unemployment_rate`, `category_price_index`,
`competitor_spend`, `distribution_score`, `gqv_brand`, `gqv_generic`,
`avg_temperature`.

### Step 2 — Validate

Set `SKILL_DIR` to the directory containing this `SKILL.md` file (the agent's
working directory is normally the user's workspace, not the skill directory),
and always invoke `python3` rather than `python` (which is absent on many Linux
and macOS setups):

```bash
SKILL_DIR="<directory-containing-this-SKILL.md>"
OUT_DIR="<chosen-output-directory>"
mkdir -p "$OUT_DIR" && cd "$OUT_DIR"
python3 -P "$SKILL_DIR/scripts/validate_spec.py" "$OUT_DIR/spec.json"
```

Exit 0 means simulatable. Exit 2 prints one actionable error — fix the spec and
re-run. This is fast (no TensorFlow import), so always run it before simulating.

### Step 3 — Ensure the Python environment and simulate

Non-technical users usually do not have `google-meridian` or
`meridian_simulator` pre-installed locally. Reuse an existing Python environment
if it already imports both packages; otherwise bootstrap and cache a dedicated
virtualenv at `~/.cache/mmm-dataset-simulator/venv` (falling back to
`--without-pip` + `get-pip.py` on Debian/Ubuntu machines that lack `ensurepip`)
so the first run requires zero manual setup and every later run starts
immediately:

```bash
SKILL_DIR="<directory-containing-this-SKILL.md>"
OUT_DIR="<chosen-output-directory>"

PY=""
for cand in "${VIRTUAL_ENV:+$VIRTUAL_ENV/bin/python3}" ".venv/bin/python3" "$HOME/.cache/mmm-dataset-simulator/venv/bin/python3" "python3"; do
  [ -n "$cand" ] && command -v "$cand" >/dev/null 2>&1 || continue
  if (cd /tmp && MERIDIAN_BACKEND=tensorflow "$cand" -P -c "import meridian, meridian_simulator" >/dev/null 2>&1); then
    PY="$cand"
    break
  fi
done

if [ -z "$PY" ]; then
  VENV="$HOME/.cache/mmm-dataset-simulator/venv"
  mkdir -p "$(dirname "$VENV")"
  python3 -m venv "$VENV" 2>/dev/null || (
    python3 -m venv --without-pip "$VENV" &&
    curl -sS https://bootstrap.pypa.io/get-pip.py | "$VENV/bin/python3"
  )
  "$VENV/bin/python3" -m pip install -q -U pip
  "$VENV/bin/python3" -m pip install -q --only-binary=:all: "google-meridian<2"
  "$VENV/bin/python3" -m pip install -q git+https://github.com/ArturoEsquerra/meridian_simulator.git
  PY="$VENV/bin/python3"
fi

cd "$OUT_DIR" && "$PY" -P "$SKILL_DIR/scripts/simulate.py" "$OUT_DIR/spec.json" --outdir "$OUT_DIR"
```

Use `--iters 4` (the default) when the spec has an R&F channel; 3 passes is
enough otherwise. Takes a few seconds once the environment is cached (~3–4
minutes on the one-time initial install): it runs the simulation several times
to solve a fixed-point calibration for the spend mix and the media revenue
share. Writes five files into `$OUT_DIR/` (CSV, national CSV, ground-truth
pickle, truth summary JSON, resolved spec).

**Read the printed table and the `WARNINGS` block, and pass both on to the
user.** The warnings are the honest reporting path — they fire when a realised
`TRUE_ROI` drifted from the requested `target_roi`, when a spend share missed,
or when shares were renormalised. Never present a requested number as if it were
achieved.

### Step 4 — Build the notebook

```bash
cd "$OUT_DIR" && "$PY" -P "$SKILL_DIR/scripts/make_notebook.py" "$OUT_DIR/spec.json" --out "$OUT_DIR/<Name>.ipynb"
```

The notebook is self-contained: it re-simulates from the embedded spec rather
than needing the CSV uploaded, so it runs from a cold Colab runtime and
reproduces the same dataset. Add `--no-grader` to drop the optional
`meridian_grader` section, `--draws` / `--chains` to change the sampler.

### Step 5 — Hand it over

Tell the user, in plain language:

1. **What was simulated** — the plan table, with **realised** `TRUE_ROI` next to
   the requested `target_roi`.
2. **The files**, and which one is which. Name the ground-truth file as
   instructor-only.
3. **How to run it** — upload the `.ipynb` to Colab, Runtime > Run all, ~10
   minutes on a T4 GPU. Nothing to install by hand.
4. **Any warnings** from step 3.

## Full funnel (brand mediator)

Reach for `brand_mediator` when the user talks about **brand**, **upper
funnel**, **brand equity**, or asks whether a channel's value is being
undercounted. It builds a brand-equity series (branded search volume, by
convention) that media drives and that in turn drives the KPI, so each
channel's ROI splits into:

```
total ROI = indirect (media -> brand equity -> KPI) + remaining (direct)
```

```json
"brand_mediator": {
  "name": "branded_gqv",
  "indirect_share": {"youtube": 0.55, "tv": 0.45, "meta": 0.2},
  "adstock": 0.85,
  "max_lag": 13,
  "media_share_of_index": 0.35
}
```

**Every brand channel also needs `flighting_cv` of at least 1.0.** This is not
a nicety — it decides whether the mediated path exists in the data at all:

```json
{"name": "youtube", "true_roi": 2.2, "spend_share": 0.25,
 "flighting_cv": 1.2, "flighting_rho": 0.85}
```

Stage 2 always fits geo intercepts and a time spline, and those absorb anything
smooth. With always-on brand media, **geo intercepts alone absorbed 99.4% of
the mediator's true contribution**, leaving 5.6% of its variation — not enough
to tell the real effect from zero. Measured across 5 seeds, the recovered slope
(truth 1.0) runs −1.16 to 6.69 at `flighting_cv = 0` and tightens to 0.62–1.38
only at 1.0. Flighting changes identifiability only, never the causal truth.

Prefer `media_share_of_index` over the older `target_cv`. `target_cv: 0.15` was
previously the documented default here and it produces **unidentified** designs
(free variation 12.9%, clustered t 1.50); the same spec with
`media_share_of_index: 0.35` and flighted brand channels screens as comfortably
identified (free variation 54.6%, clustered t 6.19).

**`true_roi` becomes the channel's TOTAL ROI** when a mediator is present, and
`indirect_share` splits it. A channel left out of `indirect_share` has no brand
pathway, and a correct model must credit it with an indirect ROI of **zero** —
that is the false-positive test, so always leave at least one performance
channel out.

Each mediated channel needs a `true_roi`, since the split is a fraction of it.
`validate_spec.py` prints the resulting decomposition; read it back to the user,
because "`true_roi` is now the total" is the thing they are most likely to
misread.

The generated notebook fits **three** models when a mediator is present: the
usual single-stage one, then Stage 1 (brand media → mediator) and Stage 2 (all
media + mediator as `organic_media`, saturation `"none"`). It then runs
`AnalyzerFullFunnel` and compares the recovered split to the truth, and contrasts
single-stage against full funnel on total ROI. Expect roughly 3x the runtime of
a normal notebook.

`AnalyzerFullFunnel` is vendored at
`resources/vendor/analyzer_full_funnel.py` (Apache-2.0, from Google's demo
notebook) because it is **not part of the installed Meridian library** — the
documentation instructs users to copy it. The notebook generator inlines it. Do
not edit it; re-vendor if Google updates the demo.

Pair a mediator with an `endogenous_distractors` entry when the user wants a
genuinely hard dataset: the two series look nearly identical, but one is a real
causal pathway to decompose and the other is a trap that destroys ROI estimates
when conditioned on. Nothing in model fit distinguishes them.

**Full funnel requires Meridian 2.x** (`AnalyzerFullFunnel` uses `model_context`
and `backend.function`). Single-stage work runs on 1.x or 2.x.

### Always read the identifiability screen

`simulate.py` now runs `screen_mediator_identifiability` automatically whenever
a `brand_mediator` is present and prints the verdict under **IDENTIFIABILITY
SCREENS**. It takes seconds and runs no MCMC.

**If the verdict is not identified, fix the spec before handing anything over.**
Raise `flighting_cv` on the brand channels and re-simulate. Report the verdict
to the user either way — a two-stage model on an unidentified design returns a
confident wrong answer with healthy-looking diagnostics, which is worse than no
answer. Read the geo-clustered t, never the unclustered one: on placebo data the
unclustered version cleared `|t| >= 2` in 2–4 of every 10 draws, the clustered
one in 0–1.

Detectable is not the same as accurate — one always-on design gave clustered
`t = 3.76` with a slope of 2.38, so the verdict also requires the slope to sit
near 1.0.

## Time-varying media effects (Meridian 2.3 changepoints)

Reach for `changepoints` when the user describes a channel whose **efficiency
changed** — a creative relaunch, an algorithm change, a new agency — and wants
to measure whether it really did.

```json
{"name": "tv", "true_roi": 2.0, "spend_share": 0.55,
 "flighting_cv": 0.6, "flighting_rho": 0.85,
 "changepoints": ["2025-01-06"],
 "interval_multipliers": [1.0, 1.6]}
```

`interval_multipliers` must have exactly one more entry than `changepoints`,
and `interval_multipliers[k] / interval_multipliers[0]` is the **coefficient
shift** the model should recover. The coefficient is piecewise constant, shared
across geos, and applied after adstock and Hill. `true_roi` stays the
**whole-window** ROI, matching Meridian's own back-solve.

Working example: `resources/examples/time_varying_changepoint.json`.

**Hard rules for changepoints:**

- **Never put a changepoint on a channel that also appears in
  `indirect_share`.** The channel's jump and the mediator's jump happen at the
  same date and are confounded; measured, the stage-2 shift came back at 0.589
  against a true 1.600 — pointing the wrong way — with clean convergence
  (R-hat 1.017) and no diagnostic flagging it. A changepoint on a channel with
  **no** brand pathway is safe: scored against truth, 6 of 6 ROIs covered.
- **National (single-geo) changepoints are rejected** by `validate_spec.py`.
  Meridian raises a fatal `ModelFittingError` when a changepoint coincides with
  a knot there, and `enable_aks=True` has been observed to *select* a colliding
  knot. Use a geo model.
- **Set `baseline.knots` explicitly** and keep knots off the changepoint.
  Meridian places integer knots at `linspace(0, n_times-1, knots)`.
- **`roi_by_interval` is not the coefficient shift.** A true shift of 1.6 gave a
  realised ROI ratio of 1.4458 on our reference dataset. Score against the shift.
- **The changepoint date is asserted, not estimated.** A wrong date biases the
  estimate without widening the interval; two weeks off already broke coverage.
  Require a real, dated event.

`simulate.py` screens each changepoint channel with
`screen_changepoint_recovery` and warns when the design cannot support the
shift. Recovery is a property of the **design**: on one design MCMC returned
1.112 for a true 1.600 with max R-hat 1.015 and every ROI covered. Read
`beta_main_error_pct` first — if the channel's own coefficient is not
identified, its shift cannot be.

## Geo realism

Both are opt-in and default to the simulator's historical behaviour, so turning
them on is a deliberate choice that changes the data:

* `geography.heterogeneous_population: true` — right-skewed populations.
  Default uniform draws give a max/min of ~9.6; real US states are ~67. Use it
  whenever the user mentions realistic market sizes, or has many geos.
* `geo_intensity_cv` on a channel (≈0.35) — per-capita media varies across
  geos. **Without it, spend is almost a deterministic function of population**
  (measured corr +0.998), so the geo dimension carries little independent
  information about media response. Add it when the user wants a realistic or
  hard geo-level dataset.
* `geo_intensity_pop_corr` (≈0.4) — ties intensity to market size, creating
  genuine population-media confounding.

## Hard rules

* **Always run the scripts.** Do not hand-write `SimulationConfig` code in a
  notebook cell. If a user needs something the spec cannot express, read the
  [API reference](references/api.md) and extend `spec_lib.py` + `simulate.py`
  properly, then re-run — do not fork the logic into a one-off script.
* **Run from `$OUT_DIR` with `python3 -P`, never inside a monorepo tree.**
  Passing `-P` and `cd "$OUT_DIR"` prevents repo directories (such as
  `calendar/`) from shadowing Python's standard library, and writing outside
  shared monorepo checkouts keeps instructor-only `*_GROUND_TRUTH.pkl` files out
  of shared snapshot history.
* **Do not set `MERIDIAN_BACKEND`.** The simulator is backend-agnostic as of
  3.0.0 — it hands Meridian numpy and keeps its own RNG, so 1.x, 2.x+TF and
  2.x+JAX all work and all produce the same dataset for a given seed. Older
  instructions to force the TensorFlow backend are obsolete.
* **Never pass `population_scaled_controls` to Meridian.** Google's demo
  notebooks set it for query-volume controls, which is right for real COUNT
  data. The simulator's controls are INDICES, on the same scale in every geo,
  so dividing by population breaks identification of the control coefficient.
  Measured: max R-hat **4.15** with it, **1.01** without. This is the single
  easiest way to make a model look broken when it is not.
* **Err high on knots, and do not read R-hat as a specification check.**
  Against a true 10-knot baseline, a 5-knot model converged at R-hat 1.011 and
  was **91%** wrong on ROI; 20 knots gave 20.7% error. Baseline variation the
  spline cannot represent is absorbed by the media coefficients. Convergence
  tells you nothing about whether the baseline is flexible enough.
* **Priors must be verified, not assumed.** Any Meridian model you write asserts
  that `ModelSpec(prior=...)` actually attached. This is the most common silent
  bug in Meridian work and it produces a model that looks fine and isn't.
* **Never set a prior from the realised ground truth** and then claim the model
  recovered it. Priors come from funnel knowledge; the truth is the scoring key.
* **The ground-truth pickle is instructor-only.** If the dataset is for someone
  to model blind (a challenge, a training exercise, a candidate test), give them
  the CSV only, and keep promo flags out of their file
  (`include_flag_in_output: false`) so they have to engineer them.
* **Report ROI as the posterior mean**, with the median alongside. ROI
  posteriors are right-skewed and the simulator targets an expected ROI, so the
  mean is the like-for-like comparison.
* **With a mediator, `TRUE_ROI` is the TOTAL.** `roi_m` / `roi_rf` in ground
  truth are the *remaining* (direct) ROIs; `roi_total` is the headline. Scoring
  a mediated channel's direct ROI against its total target reports a huge false
  miss — on a 55%-mediated channel it read "54% off" when the run was exactly
  right.
* **Score against `TRUE_ROI`, never `target_roi`.** `target_roi` sets the
  *expected* ROI; `TRUE_ROI` is what the draw realised. Scoring against the
  target charges the model for the simulator's own sampling noise.

## When something fails

| Symptom | Cause and fix |
|---|---|
| `SPEC ERROR: ...` | The message says exactly what to change. Fix the spec. |
| `python: command not found` or `ensurepip is not available` | Bare `python` or Debian `python3-venv` is missing. Use `python3` and the `--without-pip` + `get-pip.py` fallback in Step 3. |
| `ImportError: cannot import name 'monthrange' from 'calendar'` | Working directory contains a `calendar/` folder shadowing Python's stdlib. Run `cd "$OUT_DIR"` outside the repo and pass `python3 -P`. |
| `Einsum ... double tensor`, or an error naming `EagerTensor` | Meridian 2.x on its JAX backend. Set `MERIDIAN_BACKEND=tensorflow` before importing Meridian; restart the kernel if it was already imported. |
| `Calibration diverged` | `kpi.media_revenue_share` is too high for these ROIs. Lower it. |
| `ModuleNotFoundError: meridian_simulator` in Colab | pip can exit 0 with an empty wheel. The generated notebook already verifies and falls back to a git clone. |
| `KeyError: 'max_rhat'` | `rhat_summary()`'s schema changed across releases. Use the `max_rhat()` helper in the generated notebook, which matches on the substring and falls back to `get_rhat()`. |
| A realised `TRUE_ROI` is far from the target | Expected behaviour on some draws. Change `seed` and re-run, or report the realised value. |
| Model fits well but recovers ROI badly | Usually a categorisation mistake — a distractor left in the controls, or media misclassified. Fit does not detect this. |

## Checking the setup works

`VALIDATION.md` has two copy-pasteable prompts with exact expected output
(deterministic at `seed: 7`) plus a pass/fail checklist and the known-bad
signatures. Use it after installing the skill in a new environment, or when
output looks wrong and you need to tell a wiring problem from an unlucky draw.

## Reference material

Read these when you need them, not upfront:

* [Spec reference](resources/spec.reference.md) — every spec field, its default and its effect. **Read this when writing a spec.**
* Bundled examples in `resources/examples/` — three validated specs to copy from: [national_clean_teaching.json](resources/examples/national_clean_teaching.json) (minimal), [us_retailer_state_level.json](resources/examples/us_retailer_state_level.json) (realistic), and [hard_challenge.json](resources/examples/hard_challenge.json) (R&F, promos, experiments, every trap).
* [API reference](references/api.md) — the `meridian_simulator` config dataclasses and `SimulationResult`/`ground_truth` contents. Read this when the spec cannot express what the user wants.
* [Verified pitfalls](references/pitfalls.md) — verified failure modes: Meridian version/backend matrix, the unwired-prior bug, R-hat schema drift, mean-vs-median ROI, spend-share calibration. Read before debugging anything.
* [Modeling and grading guide](references/modeling.md) — what a correct Meridian model looks like and how to grade it, including the `meridian_grader` rubric. Read when asked for modelling or validation work beyond the generated notebook.
