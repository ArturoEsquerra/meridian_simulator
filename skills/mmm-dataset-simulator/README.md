# mmm-dataset-simulator — an Antigravity & Agent Skills package

Lets anyone describe a market in a sentence and get back a simulated MMM
dataset with known ground-truth ROI, plus a Colab notebook that fits a correct
Meridian model to it and scores the recovery.

## What a user types

> Simulate a retailer in the US with state-level data, from January 2024 to
> August 2026, with Google Search (true ROI 2.5x), YouTube (2.1x), Meta (3x) and
> TV (0.7x), include organic sales, 3 control variables and 3 collinear
> distractors.

## What they get back

| File | What it is |
|---|---|
| `<name>.ipynb` | Colab notebook: simulates the data, writes the CSV, fits the reference Meridian model, scores it against the truth |
| `<name>_geo.csv` | the modelling dataset, geo × week |
| `<name>_national.csv` | the same, aggregated to one geo |
| `<name>_truth_summary.json` | realised true ROIs, spend mix, calibration report |
| `<name>_GROUND_TRUTH.pkl` | all true parameters — **instructor only** |
| `<name>_spec.resolved.json` | the full design, re-runnable |

## Install

### Option 1 — Standard Skills CLI (`npx skills`)

```bash
# Install globally across all projects:
npx skills add ArturoEsquerra/meridian_simulator --skill mmm-dataset-simulator --global

# Or install into the current project only:
npx skills add ArturoEsquerra/meridian_simulator --skill mmm-dataset-simulator
```

### Option 2 — Antigravity IDE & CLI (`agy`)

* **In-repo automatic discovery**: Opening a clone of `meridian_simulator` in
  Antigravity automatically discovers this skill via `.agents/skills.json`.
* **One-line plugin install**:
  ```bash
  agy plugin install https://github.com/ArturoEsquerra/meridian_simulator
  ```

### Option 3 — Manual global install

```bash
mkdir -p ~/.gemini/config/skills
cp -r skills/mmm-dataset-simulator ~/.gemini/config/skills/
```

`~/.gemini/config/skills/` is the global location shared by the Antigravity app,
IDE and CLI. On the CLI, run `/skills reload` or start a new conversation to pick
it up.

Verify it loaded by asking for a dataset in plain language, or invoke it by name
with `/mmm-dataset-simulator`.

## Requirements

Python 3.10+. When invoked conversationally through the skill, the agent
automatically bootstraps and caches a local virtualenv
(`~/.cache/mmm-dataset-simulator/venv`) on first use, so non-technical users do
not need to install anything manually.

To install into your own environment manually:

```bash
python3 -m pip install "google-meridian<2" git+https://github.com/ArturoEsquerra/meridian_simulator.git
```

The generated notebook installs both packages itself, so Colab users need
nothing locally. `meridian_grader` is private and optional — the notebook's
grading section is skipped unless a path to it is supplied.

> **Meridian 2.x** works only on its TensorFlow backend. Every script here sets
> `MERIDIAN_BACKEND=tensorflow` before importing Meridian. See
> `references/pitfalls.md` §1.

## Layout

```
mmm-dataset-simulator/
├── SKILL.md                     the workflow the agent follows
├── README.md                    this file
├── resources/
│   ├── spec.reference.md        every spec field, default and effect
│   └── examples/                ready-to-run example specs
├── references/
│   ├── api.md                   meridian_simulator config + ground_truth contract
│   ├── pitfalls.md              verified failure modes — read before debugging
│   └── modeling.md              correct Meridian fitting and grading
└── scripts/
    ├── spec_lib.py              spec normalisation, defaults, validation
    ├── validate_spec.py         fast pre-flight check
    ├── simulate.py              spec -> calibrated dataset + ground truth
    ├── make_notebook.py         spec -> self-contained Colab notebook
    └── test_skill.py            fast regression suite (<1s, no TensorFlow)
```

## Using the scripts directly

```bash
S=skills/mmm-dataset-simulator/scripts

python3 "$S/validate_spec.py" spec.json                  # fast, no TensorFlow
python3 "$S/simulate.py"      spec.json --outdir out
python3 "$S/make_notebook.py" spec.json --out Market.ipynb
python3 "$S/test_skill.py"                               # regression checks
```

Each takes `--help`. `make_notebook.py` also accepts `--draws`, `--chains` and
`--no-grader`.

## Design notes

**One spec, one source of truth.** Everything is a deterministic function of the
spec JSON, so results are reproducible and the agent never hand-writes simulator
code. `make_notebook.py` inlines `spec_lib.py` and `simulate.py` verbatim at
generation time, so the notebook runs the same code that produced the original
dataset — there is no second implementation to drift.

**Archetypes over interrogation.** A user who names "Google Search" should not
be asked for an adstock coefficient. Channel and control names select
funnel-appropriate defaults; explicit values override them.

**Calibration, not guesswork.** Spend shares and media's share of revenue are
not settable config fields — spend is `units × cost_per_unit`. A fixed-point
loop solves both, and it converges because changing a unit cost only re-solves
that channel's back-solved coefficient, leaving target ROIs intact.

**Honest reporting.** `target_roi` fixes the *expected* ROI; the realised draw
can land 5–20% off. `simulate.py` emits warnings when it does, and the skill
requires the agent to pass them on rather than present the requested number as
achieved.

## Full funnel and geo realism

Three capabilities added in simulator 3.0.0:

- **`brand_mediator`** — simulate brand equity as a real causal pathway, so each
  channel's ROI splits into `indirect` (via brand) and `remaining` (direct),
  both known exactly. The generated notebook fits the two-stage model, runs
  Google's `AnalyzerFullFunnel` (vendored at `resources/vendor/`, since it is
  not part of the Meridian library) and compares the recovered split to the
  truth. Requires Meridian 2.x to fit.
- **`geography.heterogeneous_population`** — right-skewed market sizes, instead
  of a uniform draw whose max/min is ~9.6 against ~67 for real US states.
- **`geo_intensity_cv`** — per-capita media that varies across geos. Without
  it, spend is almost a deterministic function of population (measured corr
  +0.998), so the geo dimension carries little independent information.

All three are opt-in; existing specs reproduce bit-for-bit.

Two rules the skill now enforces, both learned the hard way:

- **Never pass `population_scaled_controls`** to Meridian on simulated data.
  Max R-hat 4.15 with it, 1.01 without.
- **Err high on knots.** A 5-knot model against a true 10-knot baseline
  converged at R-hat 1.011 and was 91% wrong on ROI. R-hat is not a
  specification check.

## Validating the install

See [VALIDATION.md](VALIDATION.md) — two prompts with exact expected output,
a pass/fail checklist, and the failure signatures that indicate a wiring
problem rather than an unlucky random draw.
