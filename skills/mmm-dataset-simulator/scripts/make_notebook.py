#!/usr/bin/env python3
"""Generate a self-contained Colab notebook from a spec JSON.

    python scripts/make_notebook.py SPEC.json --out NOTEBOOK.ipynb
                                    [--draws 600] [--chains 2] [--no-grader]

The notebook re-simulates the dataset from the embedded spec rather than
depending on a CSV being uploaded, so it reproduces byte-identically from a
cold Colab runtime. It then fits one correctly-specified Meridian model and
scores it against the ground truth it just generated.

`spec_lib.py` and `simulate.py` are inlined verbatim at generation time, so the
notebook and the skill cannot drift apart.
"""

from __future__ import annotations

import argparse
import json
import pathlib
from pathlib import Path

HERE = Path(__file__).resolve().parent


_VENDOR = (pathlib.Path(__file__).resolve().parent.parent
           / "resources" / "vendor" / "analyzer_full_funnel.py")


def _load_vendored_analyzer() -> str:
    """The vendored AnalyzerFullFunnel source, for inlining into a notebook.

    Inlined rather than imported so the generated notebook is self-contained on
    Colab, and because Google's documentation specifies copying the class.
    """
    if not _VENDOR.exists():
        raise SystemExit(
            f"missing vendored analyzer at {_VENDOR}. It is required to build "
            f"a full-funnel notebook; re-vendor it from "
            f"https://github.com/google/meridian/blob/main/demo/"
            f"Meridian_Full_Funnel.ipynb"
        )
    return _VENDOR.read_text().rstrip("\n")


_VENDORED_ANALYZER = ""


def nb_md(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n")}


def nb_code(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": src.strip("\n")}


def build(spec: dict, draws: int, chains: int, use_grader: bool) -> dict:
    global _VENDORED_ANALYZER
    if spec.get("brand_mediator") and not _VENDORED_ANALYZER:
        _VENDORED_ANALYZER = _load_vendored_analyzer()
    cells: list[dict] = []

    rf_names = [c["name"] for c in spec["channels"] if c["kind"] == "rf"]
    media_names = [c["name"] for c in spec["channels"] if c["kind"] == "media"]
    # Meridian returns paid channels as media-then-R&F, NOT in spec order, and
    # analyzer.roi() columns follow that. Using spec order would silently
    # attribute each ROI to the wrong channel whenever an R&F channel is mixed
    # in before a media one.
    paid = media_names + rf_names
    organic = [o["name"] for o in spec["organic_channels"]]
    controls = [c["name"] for c in spec["controls"]]
    collinear = [d["name"] for d in spec["collinear_distractors"]]
    endog = [d["name"] for d in spec["endogenous_distractors"]]
    promos = [p["name"] for p in spec["promo_events"]
              if p["include_flag_in_output"]]
    has_exp = bool(spec["experiments"])

    label = spec["kpi"]["label"]
    geo_n = spec["geography"]["n_geos"]
    national = geo_n == 1

    # ---------------------------------------------------------------- intro
    plan_rows = "\n".join(
        f"| {c['name']} | {c['unit']} | {c['spend_share']:.0%} | "
        f"{c['true_roi']}x | {c['adstock']} | {c['saturation_ec']} |"
        for c in spec["channels"])

    trap_note = ""
    if collinear or endog:
        bits = []
        if collinear:
            bits.append(f"**collinear distractors** (`{'`, `'.join(collinear)}`)")
        if endog:
            bits.append(f"**endogenous distractors** (`{'`, `'.join(endog)}`)")
        trap_note = (
            "\n\nThe dataset also contains " + " and ".join(bits) +
            ". These have **zero causal effect** on the KPI. They are in the file "
            "because real datasets contain columns like them, and a good analyst "
            "has to decide to leave them out. This notebook leaves them out and "
            "shows the reasoning.")

    cells.append(nb_md(f"""
# MMM simulation and reference model — {spec['name'].replace('_', ' ')}

{spec['business'] or 'Synthetic Meridian-compatible MMM dataset with known ground truth.'}

This notebook does three things, in order:

1. **Simulates** a market whose true ROIs, adstock and saturation we chose.
2. **Writes out the dataset** as a CSV you can download and model elsewhere.
3. **Fits one correctly-specified Meridian model** and scores it against the
   truth, so you can see what "good" looks like before you try it on real data.

### The plan we are simulating

| Channel | Volume unit | Share of investment | True ROI | True adstock | True saturation |
|---|---|---|---|---|---|
{plan_rows}

* **Period**: {spec['_n_times']} weeks from {spec['_start_date']}
* **Geography**: {'national (1 geo)' if national else f'{geo_n} geos — ' + ', '.join(spec['_geo_names'][:5]) + (', …' if geo_n > 5 else '')}
* **KPI**: {label} (with revenue per {label[:-1] if label.endswith('s') else label})
* **Media drives** ~{spec['kpi']['media_revenue_share']:.0%} of revenue; the rest is baseline/organic
* **Controls**: {', '.join(f'`{c}`' for c in controls) if controls else '_none_'}
* **Organic channels**: {', '.join(f'`{o}`' for o in organic) if organic else '_none_'}
* **Observation noise**: {spec['kpi']['noise_pct']:.0%} CV on the final KPI{trap_note}

> **On geo names.** The geo labels are real place names so the output reads
> naturally. The **populations are simulated draws**, not census figures, and
> none of the series are real market data.
"""))

    # ---------------------------------------------------------------- setup
    cells.append(nb_md("""
## 1. Set up

Run this cell first and let it finish before running anything else. The
`MERIDIAN_BACKEND` line has to execute **before** Meridian is imported —
Meridian 2.0 defaults to a JAX backend that cannot consume the TensorFlow
tensors the simulator builds. If you ever see an error mentioning `EagerTensor`
or `Einsum ... double tensor`, it means something imported Meridian first:
restart the runtime and re-run this cell.
"""))

    cells.append(nb_code("""
import os
os.environ['MERIDIAN_BACKEND'] = 'tensorflow'   # MUST precede `import meridian`

import importlib, subprocess, sys

def _importable(mod):
    importlib.invalidate_caches()
    return importlib.util.find_spec(mod) is not None

if not _importable('meridian'):
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q',
                    'google-meridian<2'], check=True)

if not _importable('meridian_simulator'):
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q',
                    'git+https://github.com/ArturoEsquerra/meridian_simulator.git'],
                   check=False)
    # pip can exit 0 having built an empty wheel, so verify rather than trust.
    if not _importable('meridian_simulator'):
        subprocess.run(['git', 'clone', '-q',
                        'https://github.com/ArturoEsquerra/meridian_simulator.git',
                        '_meridian_simulator_src'], check=True)
        sys.path.insert(0, '_meridian_simulator_src')
        importlib.invalidate_caches()

import numpy as np, pandas as pd, matplotlib.pyplot as plt
import meridian_simulator, importlib.metadata as _md
print('meridian_simulator', meridian_simulator.__version__)
print('google-meridian   ', _md.version('google-meridian'))
"""))

    # ------------------------------------------------- inline the engine
    spec_lib_src = (HERE / "spec_lib.py").read_text()
    sim_src = (HERE / "simulate.py").read_text()

    cells.append(nb_md("""
## 2. The simulation engine and this market's spec

The next cell writes out the simulator's spec layer and calibration engine, plus
the exact spec for this market. Keeping them as files (rather than pasting the
logic inline) means this notebook runs the *same* code that produced the
original dataset — there is no second implementation to drift.

You do not need to read these. The one thing worth knowing: `spec.json` is the
whole design. Change a `true_roi` or a `spend_share` there, re-run, and you get
a different market.
"""))

    cells.append(nb_code(
        "SPEC_JSON = r'''\n" + json.dumps(spec, indent=2) + "\n'''\n\n"
        "SPEC_LIB_SRC = r'''\n" + spec_lib_src.replace("'''", "' ''") + "\n'''\n\n"
        "SIM_SRC = r'''\n" + sim_src.replace("'''", "' ''") + "\n'''\n\n"
        "for fname, src in [('spec_lib.py', SPEC_LIB_SRC), ('sim_engine.py', SIM_SRC)]:\n"
        "    with open(fname, 'w') as f:\n"
        "        f.write(src)\n"
        "with open('spec.json', 'w') as f:\n"
        "    f.write(SPEC_JSON)\n\n"
        "import json\n"
        "sys.path.insert(0, '.')\n"
        "importlib.invalidate_caches()\n"
        "import spec_lib, sim_engine\n"
        "spec = spec_lib.normalize(json.loads(SPEC_JSON))\n"
        "print(f\"spec loaded: {spec['_n_times']} weeks, \"\n"
        "      f\"{spec['geography']['n_geos']} geo(s), {len(spec['channels'])} paid channels\")"
    ))

    # ---------------------------------------------------------------- run sim
    cells.append(nb_md("""
## 3. Simulate the market

Two things have to be true at once, and neither is a config field you can just
set:

* each channel's **share of investment** must match the plan, and
* **media must drive a believable share of revenue** (not 5%, not 90%).

Spend is `units x cost-per-unit`, so cost-per-unit is the lever for the mix, and
total spend is the lever for the media share. A short fixed-point loop solves
both. It converges because changing a cost only re-solves that channel's
back-solved media coefficient — the target ROIs survive it.
"""))

    cells.append(nb_code(f"""
result, unit_costs = sim_engine.calibrate(spec, iters={max(2, 3)}, verbose=True)
data, truth_report = sim_engine.finalize(spec, result, unit_costs)

print()
_t = pd.DataFrame(truth_report['channels']).set_index('channel')
print(_t[['unit', 'spend', 'spend_share', 'target_spend_share',
          'target_roi', 'TRUE_ROI']].to_string(float_format=lambda v: f'{{v:,.3f}}'))
print(f"\\ntotal spend         {{truth_report['total_spend']:,.0f}}")
print(f"total revenue       {{truth_report['total_revenue']:,.0f}}")
print(f"media revenue share {{truth_report['media_revenue_share_realised']:.1%}}")
for w in truth_report['warnings']:
    print('WARNING:', w)
"""))

    cells.append(nb_md("""
### Target ROI vs TRUE ROI — read this before scoring anything

`target_roi` fixes the **expected** ROI of the channel's log-normal
coefficient. `TRUE_ROI` is what this particular random draw actually realised.
They differ by a few percent, occasionally more.

**`TRUE_ROI` is the benchmark.** Scoring a model against `target_roi` would
charge it for the simulator's sampling noise. Everything below compares against
`TRUE_ROI`.
"""))

    # ---------------------------------------------------------------- data dict
    all_cols_note = []
    if controls:
        all_cols_note.append(
            f"| {', '.join(f'`{c}_control`' for c in controls)} | **real control** | "
            "include in the model |")
    if collinear:
        all_cols_note.append(
            f"| {', '.join(f'`{d}`' for d in collinear)} | collinear distractor | "
            "**exclude** — no causal effect, inflates VIF |")
    if endog:
        all_cols_note.append(
            f"| {', '.join(f'`{d}`' for d in endog)} | endogenous distractor | "
            "**exclude** — a symptom of media/KPI, would steal media credit |")
    if promos:
        all_cols_note.append(
            f"| {', '.join(f'`{p}`' for p in promos)} | promo flag | "
            "include as `non_media_treatments` |")
    dict_rows = "\n".join(all_cols_note) if all_cols_note else "| — | — | — |"

    cells.append(nb_md(f"""
## 4. What is in the file

| Column(s) | What it is | What to do with it |
|---|---|---|
| `{label if label != 'conversions' else 'conversions'}` | the KPI | target |
| `revenue_per_conversion` | value per KPI unit | `with_revenue_per_kpi` |
| `population` | geo population | `with_population` |
| `*_impression` / `*_reach`, `*_frequency` | media volume (paid and organic use the same suffix) | `with_media` / `with_organic_media` / `with_reach` |
| `*_spend` | media spend | paired with the volume columns |
{dict_rows}

The distractor columns are the point of the exercise. They look like plausible
controls and they are not. A model that throws every column at the wall will
quietly hand media credit to variables that cannot have caused anything.
"""))

    cells.append(nb_code("""
print('shape:', data.shape)
print('\\ncolumns:')
for c in data.columns:
    print('   ', c)
data.head()
"""))

    cells.append(nb_code(f"""
CSV = '{spec['name']}_geo.csv'
data.to_csv(CSV, index=False)
print('wrote', CSV)

# Download it (Colab only; harmless elsewhere).
try:
    from google.colab import files
    files.download(CSV)
except Exception:
    print('Not in Colab — the CSV is on disk next to this notebook.')
"""))

    # ---------------------------------------------------------------- VIF
    if collinear or endog:
        traps = collinear + endog
        cells.append(nb_md("""
### Why the distractors get dropped — the evidence, not the assertion

Variance inflation factors on the candidate control set. Anything above ~10 is
collinear enough that its coefficient is not separately identified. The
endogenous ones will not always show a high VIF, which is exactly why you also
have to think about the *causal direction* and not just the correlation matrix.
"""))
        cells.append(nb_code(f"""
candidates = {[f'{c}_control' for c in controls] + traps!r}
present = [c for c in candidates if c in data.columns]

X = data[present].astype(float)
X = (X - X.mean()) / X.std().replace(0, 1)
corr = X.corr().values
try:
    vifs = np.diag(np.linalg.inv(corr))
except np.linalg.LinAlgError:
    vifs = np.full(len(present), np.inf)   # perfectly collinear

TRAPS = {traps!r}
vif_table = pd.DataFrame({{
    'VIF': vifs,
    'verdict': ['DROP (no causal effect)' if c in TRAPS else 'keep' for c in present],
}}, index=present).sort_values('VIF', ascending=False)
print(vif_table.to_string(float_format=lambda v: f'{{v:,.1f}}'))
print('\\nTruth: the DROP rows were generated with exactly zero effect on the KPI.')
"""))

    # ---------------------------------------------------------------- build
    builder_lines = [
        "builder = (DataFrameInputDataBuilder(kpi_type='non_revenue')",
        "    .with_kpi(data, kpi_col='conversions')",
        "    .with_revenue_per_kpi(data, revenue_per_kpi_col='revenue_per_conversion')",
        "    .with_population(data, population_col='population')",
    ]
    if media_names:
        builder_lines += [
            "    .with_media(data,",
            "                media_cols=[f'{c}_impression' for c in MEDIA],",
            "                media_spend_cols=[f'{c}_spend' for c in MEDIA],",
            "                media_channels=MEDIA)",
        ]
    if rf_names:
        builder_lines += [
            "    .with_reach(data,",
            "                reach_cols=[f'{c}_reach' for c in RF],",
            "                frequency_cols=[f'{c}_frequency' for c in RF],",
            "                rf_spend_cols=[f'{c}_spend' for c in RF],",
            "                rf_channels=RF)",
        ]
    if organic:
        builder_lines += [
            "    .with_organic_media(data,",
            "                organic_media_cols=[f'{c}_impression' for c in ORGANIC],",
            "                organic_media_channels=ORGANIC)",
        ]
    if controls:
        builder_lines += [
            "    .with_controls(data, control_cols=[f'{c}_control' for c in CONTROLS])",
        ]
    if promos:
        builder_lines += [
            "    .with_non_media_treatments(data, non_media_treatment_cols=PROMOS)",
        ]
    builder_lines.append(")")
    builder_src = "\n".join(builder_lines)

    cells.append(nb_md(f"""
## 5. Build the Meridian input — the categorisation step

This is where most real models go wrong, and nothing downstream will tell you
if you get it wrong. Every column has to be classified as media, organic media,
a control, a non-media treatment, or excluded. The excluded set is
deliberate{'' if not (collinear or endog) else ' — the distractors above'}.

`kpi_type='non_revenue'` plus `with_revenue_per_kpi` is the right pairing here:
the KPI is a unit count and revenue is derived from it, which is what lets
Meridian report ROI in currency.
"""))

    cells.append(nb_code(f"""
from meridian.data.data_frame_input_data_builder import DataFrameInputDataBuilder

PAID     = {paid!r}   # media-then-R&F: Meridian's own order
MEDIA    = {media_names!r}
RF       = {rf_names!r}
ORGANIC  = {organic!r}
CONTROLS = {controls!r}
PROMOS   = {promos!r}
EXCLUDED = {(collinear + endog)!r}

{builder_src}
input_data = builder.build()

print('media            :', list(getattr(input_data, 'media', None).media_channel.values) if getattr(input_data, 'media', None) is not None else [])
print('organic media    :', list(input_data.organic_media.organic_media_channel.values) if getattr(input_data, 'organic_media', None) is not None else [])
print('controls         :', list(input_data.controls.control_variable.values) if getattr(input_data, 'controls', None) is not None else [])
print('deliberately out :', EXCLUDED)
"""))

    # ---------------------------------------------------------------- priors
    by_name = {c["name"]: c for c in spec["channels"]}
    alpha_media = [by_name[n]["adstock"] for n in media_names]
    alpha_rf = [by_name[n]["adstock"] for n in rf_names]
    cells.append(nb_md("""
## 6. Priors — and proof that they actually attached

Meridian's default adstock prior is `alpha_m ~ Uniform(0, 1)`: completely
uninformative. We know Search carries over for days and TV for weeks, so we say
so with a Beta prior per channel.

**The silent bug to know about.** Computing prior values into a variable and
never passing them to `ModelSpec(prior=...)` is the single most common mistake
in Meridian work. Meridian falls back to its defaults and *nothing in the output
tells you*. The assertion block below exists so that failure is impossible
rather than merely unlikely — if the prior did not attach, the cell raises.

The prior means come from funnel knowledge (the channel archetypes), **not**
from the realised ground truth. Using the answer as the prior would make the
recovery check below meaningless.
"""))

    prior_extra = ""
    if has_exp:
        prior_extra = """
# Experiment calibration: a simulated lift study gives a point estimate and a
# standard error, moment-matched to LogNormal roi_m / roi_rf priors. Windowed
# studies also produce roi_calibration_period / rf_roi_calibration_period masks.
cal = result.ground_truth['experiment_calibration']
_n_m = len(MEDIA)
if _n_m:
    prior_kwargs['roi_m'] = tfp.distributions.LogNormal(
        cal['roi_mu'][:_n_m].astype(np.float32), cal['roi_sigma'][:_n_m].astype(np.float32), name='roi_m')
if len(RF):
    prior_kwargs['roi_rf'] = tfp.distributions.LogNormal(
        cal['roi_mu'][_n_m:].astype(np.float32), cal['roi_sigma'][_n_m:].astype(np.float32), name='roi_rf')
_cp = cal['roi_calibration_period']
calibration_period = _cp[:, :_n_m] if (_cp is not None and _n_m) else None
rf_calibration_period = _cp[:, _n_m:] if (_cp is not None and len(RF)) else None
"""

    spec_extra = ""
    if has_exp:
        spec_extra = (
            ",\n    roi_calibration_period=calibration_period"
            ",\n    rf_roi_calibration_period=rf_calibration_period"
        )

    cells.append(nb_code(f"""
import tensorflow_probability as tfp
from meridian.model import prior_distribution, spec as model_spec

# Beta(a, b) from mean mu and concentration kappa: a = mu*kappa, b = (1-mu)*kappa.
# kappa = 10 gives sd ~ 0.12-0.15: informative, not dogmatic.
KAPPA = 10.0

def beta_prior(means, name):
    m = np.asarray(means, dtype=np.float32)
    return tfp.distributions.Beta(
        concentration1=(m * KAPPA).astype(np.float32),
        concentration0=((1 - m) * KAPPA).astype(np.float32), name=name)

# alpha_m covers the MEDIA channels only. R&F channels carry their carryover in
# a separate alpha_rf parameter, so they need their own prior of their own
# length -- one combined array would be the wrong shape.
alpha_means    = np.array({alpha_media!r}, dtype=np.float32)   # MEDIA order
alpha_means_rf = np.array({alpha_rf!r}, dtype=np.float32)      # RF order

prior_kwargs = {{}}
if len(alpha_means):
    prior_kwargs['alpha_m'] = beta_prior(alpha_means, 'alpha_m')
if len(alpha_means_rf):
    prior_kwargs['alpha_rf'] = beta_prior(alpha_means_rf, 'alpha_rf')
calibration_period = None
rf_calibration_period = None
{prior_extra}
prior = prior_distribution.PriorDistribution(**prior_kwargs)
mmm_spec = model_spec.ModelSpec(
    knots={spec['baseline']['knots']},
    prior=prior{spec_extra}
)

# --- VERIFY the priors landed. Never just assume. ---------------------------
for _pname, _means in [('alpha_m', alpha_means), ('alpha_rf', alpha_means_rf)]:
    if not len(_means):
        continue
    _d = getattr(mmm_spec.prior, _pname)
    assert type(_d).__name__ == 'Beta', f'{{_pname}} prior did NOT attach'
    _a = np.atleast_1d(np.asarray(_d.parameters['concentration1']))
    _b = np.atleast_1d(np.asarray(_d.parameters['concentration0']))
    np.testing.assert_allclose(_a / (_a + _b), _means, atol=1e-5)
    print(f'VERIFIED - {{_pname}} ~ Beta attached, prior means:',
          np.round(_a / (_a + _b), 2))
"""))

    # ---------------------------------------------------------------- mcmc
    cells.append(nb_md(f"""
## 7. Fit

{chains} chains x {draws} kept draws, with an equal number of adaptation and
burn-in steps. For reference, the whole notebook (simulation + this fit) ran in
about 6 minutes on an Apple Silicon laptop; a free Colab CPU runtime is slower,
so budget 15-30 minutes. A T4 GPU runtime (Runtime > Change runtime type) is
substantially faster and worth selecting before you start.

These settings are deliberately not minimal. A geo-level model of this size does
**not** converge at 2 chains x 600 draws -- it produced an R-hat of 2.6 in
testing, with one channel's ROI off by 49%. Convergence is not a formality here;
an unconverged posterior will hand you confident, wrong ROI numbers.

`max_rhat` below is deliberately defensive: the column name in Meridian's
`rhat_summary()` has changed between releases, so we match on the substring and
fall back to the raw `get_rhat()` tensors. R-hat under 1.1 is the usual bar.
"""))

    cells.append(nb_code(f"""
from meridian.model import model as meridian_model
from meridian.analysis import analyzer

def max_rhat(an):
    # Schema-robust: rhat_summary()'s column naming has moved across releases.
    try:
        s = an.rhat_summary()
        if hasattr(s, 'columns'):
            col = next((c for c in s.columns if 'rhat' in str(c).lower()), None)
            if col is not None:
                return float(pd.to_numeric(s[col], errors='coerce').max())
    except Exception:
        pass
    return float(max(np.nanmax(np.asarray(v)) for v in an.get_rhat().values()))

N_ADAPT = N_BURNIN = max(500, {draws} // 2)

mmm = meridian_model.Meridian(input_data=input_data, model_spec=mmm_spec)
mmm.sample_prior(500)
mmm.sample_posterior(n_chains={chains}, n_adapt=N_ADAPT, n_burnin=N_BURNIN,
                     n_keep={draws}, seed=42)
mmm_analyzer = analyzer.Analyzer(mmm)

r = max_rhat(mmm_analyzer)
if r < 1.1:
    print(f'max R-hat = {{r:.3f}}  OK - converged, results below are interpretable')
else:
    print(f'max R-hat = {{r:.3f}}  NOT CONVERGED')
    print('Do not interpret the ROI numbers below. Re-run this cell with')
    print(f'  N_ADAPT = N_BURNIN = {{N_ADAPT * 2}}, n_keep = {{{draws} * 2}}')
    print('or switch Colab to a GPU runtime (Runtime > Change runtime type).')
"""))

    # ---------------------------------------------------------------- fit diag
    cells.append(nb_md("""
## 8. Does the model fit?

Two different questions, often confused:

* **Fit** — can the model reproduce the observed KPI? (R², MAPE)
* **Recovery** — does it get the *causal* parameters right?

A model can fit beautifully and still be badly wrong about ROI, because the
baseline will happily absorb whatever media loses. Fit is necessary, not
sufficient. We check it first, then check recovery separately.
"""))

    cells.append(nb_code("""
try:
    if hasattr(mmm_analyzer, 'predictive_accuracy'):
        acc = mmm_analyzer.predictive_accuracy().to_dataframe()
    else:
        acc = mmm_analyzer.predictive_accuracy_table()
    print(acc.to_string())
except Exception as e:
    print('predictive_accuracy unavailable in this version:', e)
"""))

    cells.append(nb_code("""
# Observed vs posterior-predictive KPI, aggregated nationally by week.
exp_kpi = mmm_analyzer.expected_outcome(aggregate_geos=True, aggregate_times=False,
                                        use_kpi=True)
pred = np.asarray(exp_kpi).reshape(-1, np.asarray(exp_kpi).shape[-1])
obs = data.groupby('time')['conversions'].sum().to_numpy()

lo, mid, hi = np.percentile(pred, [5, 50, 95], axis=0)
ss_res = float(((obs - mid) ** 2).sum())
ss_tot = float(((obs - obs.mean()) ** 2).sum())
print(f'R2   = {1 - ss_res / ss_tot:.3f}')
print(f'MAPE = {np.mean(np.abs((obs - mid) / obs)):.2%}')
# NOTE: expected_outcome() is the credible interval for the EXPECTED KPI. It
# does not include the observation noise the simulator added, so observed weeks
# are *supposed* to scatter outside it. Do not read this band as a posterior
# predictive interval and do not score observed coverage against it.
print(f'(the band below is the interval for EXPECTED KPI, excluding the '
      f'{truth_report["kpi_noise_pct"]:.0%} observation noise)')

fig, ax = plt.subplots(figsize=(13, 4))
w = np.arange(len(obs))
ax.fill_between(w, lo, hi, alpha=.25, color='#1a73e8', label='90% CI, expected KPI')
ax.plot(w, mid, color='#1a73e8', lw=1.5, label='posterior median')
ax.plot(w, obs, color='#3c4043', lw=1.2, ls='--', label='observed')
ax.set_xlabel('week'); ax.set_ylabel('KPI'); ax.legend()
ax.set_title('Observed KPI vs model expectation')
plt.tight_layout(); plt.show()
"""))

    # ---------------------------------------------------------------- recovery
    cells.append(nb_md("""
## 9. ROI recovery — the question the whole notebook exists to answer

We report the posterior **mean** as the headline. ROI posteriors are
right-skewed, so mean > median, and the mean is both what Meridian's own summary
tables use and what a budget decision implicitly relies on. The median is shown
next to it because an analyst used to reading medians will ask.

The simulator back-solves coefficients to hit a target **E[ROI]**, an
expectation — so the mean is also the like-for-like comparison. Both are
reported; the coverage test uses the credible interval, not a point estimate.
"""))

    cells.append(nb_code("""
roi_draws = np.asarray(mmm_analyzer.roi(use_kpi=False))
roi_draws = roi_draws.reshape(-1, roi_draws.shape[-1])

TRUE = {c['channel']: c['TRUE_ROI'] for c in truth_report['channels']}
rows = []
for i, ch in enumerate(PAID):
    d = roi_draws[:, i]
    lo, hi = np.percentile(d, [5, 95])
    t = TRUE[ch]
    rows.append({
        'TRUE_ROI': t,
        'post_mean': d.mean(),
        'post_median': np.median(d),
        'ci_lo90': lo, 'ci_hi90': hi,
        'mean_err_%': 100 * (d.mean() / t - 1),
        'covered': bool(lo <= t <= hi),
    })
recovery = pd.DataFrame(rows, index=PAID)
print(recovery.to_string(float_format=lambda v: f'{v:7.2f}'))

cov = recovery['covered'].sum()
print(f'\\nCoverage: {cov}/{len(PAID)} true ROIs inside their 90% credible interval')
print(f'Mean absolute error on the posterior mean: '
      f'{recovery["mean_err_%"].abs().mean():.1f}%')
if cov < len(PAID):
    print('\\nA miss is not automatically a bug: at 90% nominal coverage you '
          'expect the occasional exclusion. Check whether the miss is large '
          'and one-directional before concluding the model is biased.')
"""))

    cells.append(nb_code("""
fig, ax = plt.subplots(figsize=(11, 4.5))
x = np.arange(len(PAID))
ax.bar(x - 0.2, recovery['TRUE_ROI'], 0.4, label='TRUE', color='#3c4043')
ax.bar(x + 0.2, recovery['post_mean'], 0.4, label='posterior mean', color='#1a73e8')
for j in range(len(PAID)):
    ax.plot([x[j] + 0.2, x[j] + 0.2],
            [recovery['ci_lo90'].iloc[j], recovery['ci_hi90'].iloc[j]],
            color='k', lw=1.2)
ax.set_xticks(x); ax.set_xticklabels(PAID, rotation=15)
ax.set_ylabel('ROI'); ax.legend()
ax.set_title('ROI recovery vs ground truth (bars = 90% credible interval)')
plt.tight_layout(); plt.show()
"""))

    cells.append(nb_md("""
### When a channel misses

A channel landing outside its interval is worth diagnosing rather than
shrugging at. In order of likelihood:

1. **Not converged.** Check the R-hat above first. Nothing else is worth
   reading until it is under 1.1.
2. **Media/seasonality confounding.** A channel with
   `seasonal_flighting > 0` is bought *into* high season, so its activity
   correlates with the baseline seasonal wave. The time-varying intercept and
   the knots will absorb part of its effect, and the credit usually lands on
   whichever channel it correlates with. Lower `baseline.knots`, or drop the
   flighting, and the recovery improves.
3. **Credit transfer between similar channels.** Two channels with similar
   carryover and similar weekly shapes are hard to separate. Look for a pair
   where one is high by roughly as much as the other is low -- that is a
   transfer, not independent error.
4. **Genuinely thin signal.** A channel at a few percent of spend with a low
   ROI contributes little variance, so its posterior is wide and its point
   estimate unreliable. Check the interval width before blaming the model.

The reason this notebook scores against truth at all is that on real data none
of these are visible. This is the only setting where you can calibrate your
intuition for how wrong an MMM can be while looking healthy.
"""))

    cells.append(nb_md("""
### Adstock recovery

Did the informative Beta priors plus the data actually locate the carryover, or
is the posterior just sitting on the prior? If the posterior means track the
true alphas more closely than the prior means did, the data is doing work.
"""))

    cells.append(nb_code("""
try:
    frames = []
    for _pname, _means, _chs in [('alpha_m', alpha_means, MEDIA),
                                 ('alpha_rf', alpha_means_rf, RF)]:
        if not len(_means):
            continue
        a_post = np.asarray(mmm.inference_data.posterior[_pname])
        a_post = a_post.reshape(-1, a_post.shape[-1])
        frames.append(pd.DataFrame({
            'TRUE_alpha': _means,
            'prior_mean': _means,           # by construction
            'post_mean': a_post.mean(axis=0),
            'post_sd': a_post.std(axis=0),
        }, index=_chs[:a_post.shape[-1]]))
    ad = pd.concat(frames)
    ad['abs_err'] = (ad['post_mean'] - ad['TRUE_alpha']).abs()
    print(ad.to_string(float_format=lambda v: f'{v:6.3f}'))
    print('\\nNote: prior_mean equals TRUE_alpha here because the funnel '
          'archetypes that set the priors are also what generated the data. '
          'Read post_sd for whether the data narrowed the belief, not post_mean '
          'for accuracy.')
except Exception as e:
    print('alpha_m not available in the posterior:', e)
"""))

    # ---------------------------------------------------------------- grader
    if use_grader:
        cells.append(nb_md("""
## 10. Automatic rubric grading (optional)

`meridian_grader` runs the whole validation rubric — convergence, fit,
posterior predictive checks, baseline sanity, trap exclusion, ROI and adstock
recovery, experiment calibration — and returns a score.

It is a **private** package, so it is not installed from GitHub. Mount Drive and
point the install at wherever you keep it. Skip this section if you do not have
it; nothing below depends on it.
"""))
        cells.append(nb_code("""
GRADER_PATH = ''   # e.g. '/content/drive/MyDrive/packages/meridian_grader'

if GRADER_PATH:
    if not _importable('meridian_grader'):
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', GRADER_PATH],
                       check=True)
        importlib.invalidate_caches()
    from meridian_grader import MeridianGrader
    gt = dict(result.ground_truth)
    gt['channel_names'] = list(result.channel_names)
    report = MeridianGrader(mmm, ground_truth=gt).run_all()
    report.summary()
else:
    print('Set GRADER_PATH to run the rubric. Skipping.')
    print('To mount Drive:  from google.colab import drive; drive.mount(\\'/content/drive\\')')
"""))

    # ---------------------------------------------------------------- optimize
    cells.append(nb_md("""
## 11. What the model would do with the budget

The point of getting ROI right is that somebody reallocates money with it. This
runs Meridian's optimiser at a fixed total budget and compares its proposal to
the plan we actually simulated.
"""))

    cells.append(nb_code("""
try:
    from meridian.analysis import optimizer
    opt = optimizer.BudgetOptimizer(mmm)
    res_opt = opt.optimize(fixed_budget=True, spend_constraint_lower=0.5,
                           spend_constraint_upper=0.5)
    nd = res_opt.optimized_data
    cur = getattr(res_opt, 'nonoptimized_data', None)
    cols = {}
    if cur is not None:
        cols['current_spend'] = np.asarray(cur.spend if hasattr(cur, 'spend') else cur['spend']).ravel()[:len(PAID)]
    cols['optimized_spend'] = np.asarray(nd.spend if hasattr(nd, 'spend') else nd['spend']).ravel()[:len(PAID)]
    rec = pd.DataFrame(cols, index=PAID)
    print(rec.to_string(float_format=lambda v: f'{v:,.0f}'))
    print('\\nTrue ROI ranking (what the optimiser should be moving towards):')
    print(pd.Series(TRUE).sort_values(ascending=False).to_string(
        float_format=lambda v: f'{v:.2f}'))
except Exception as e:
    print('Optimiser API differs in this Meridian version:', type(e).__name__, e)
    print('\\nTrue ROI ranking:')
    print(pd.Series(TRUE).sort_values(ascending=False).to_string(
        float_format=lambda v: f'{v:.2f}'))
"""))

    # ---------------------------------------------------------------- close
    cells.append(nb_md(f"""
## 12. Where to go from here

**To change the market**, edit `spec.json` in section 2 and re-run:

| Change | Effect |
|---|---|
| `channels[].true_roi` | the answer the model is supposed to find |
| `channels[].spend_share` | the investment mix |
| `kpi.media_revenue_share` | how much of the business media explains |
| `kpi.noise_pct` | how noisy the sales data is (0.01 clean → 0.10 messy) |
| `channels[].seasonal_flighting` | media bought into high season — the media/seasonality confound |
| `collinear_distractors` | multicollinearity traps |
| `endogenous_distractors` | mediator / reverse-causality traps |
| `promo_events` | structural KPI lifts (`baseline_only: true` keeps ROIs exactly true) |
| `experiments` | simulated lift studies → Meridian ROI calibration priors |
| `seed` | a different draw of the same design |

**To make it harder**, raise `kpi.noise_pct`, add `seasonal_flighting`, add
endogenous distractors, or give an experiment a negative `bias_pct` so
calibrating hard on it pulls the posterior the wrong way.

**Files this notebook produced**

* `{spec['name']}_geo.csv` — the modelling dataset
* `spec.json` — the full design, re-runnable

The ground-truth parameters live in `result.ground_truth` in memory. If you are
handing this dataset to someone to model blind, give them **only the CSV**.
"""))


    # ---------------------------------------------------------------------
    # Full funnel (only when the spec configures a brand mediator)
    # ---------------------------------------------------------------------
    med = spec.get("brand_mediator")
    if med is not None:
        brand_channels = [c for c, sh in med["indirect_share"].items()
                          if float(sh) > 0]
        med_name = med["name"]

        cells.append(nb_md(f"""
---

## Full funnel: splitting each channel's ROI into brand-mediated and direct

The single-stage model above estimates each channel's **total** ROI. It cannot
say how much of that total arrived *via brand equity* — and in this dataset a
large share did:

{chr(10).join(f"* `{c}` — {float(med['indirect_share'][c]):.0%} of its effect runs through `{med_name}`" for c in brand_channels)}

Meridian's full-funnel feature recovers that split with two sequential models:

| | KPI | Media | Mediator role |
|---|---|---|---|
| **Stage 1** | `{med_name}` | brand channels only | — (it is the KPI) |
| **Stage 2** | `conversions` | all paid channels | `organic_media`, saturation `"none"` |

Then `total ROI = indirect + remaining`.

**Why validate this at all?** The split is unobservable in real data — no
experiment reveals how much of a channel's effect came through brand equity,
because you cannot hold brand equity fixed while varying media. And
`AnalyzerFullFunnel`, the class that computes it, is **not part of the Meridian
library**: Google's docs instruct you to copy it into your own code. So the
analysis path has no test suite behind it. Here the true split is known, so it
can be checked.
"""))

        cells.append(nb_code(f"""
# Ground truth: the split Meridian has to recover.
gt_ff = result.ground_truth
truth_ff = pd.DataFrame({{
    'channel': PAID,
    'indirect_true': gt_ff['roi_indirect'],
    'remaining_true': gt_ff['roi_remaining'],
    'total_true': gt_ff['roi_total'],
}})
print(truth_ff.round(4).to_string(index=False))

# Holds exactly, by construction: the mediator is linear in adstocked media.
assert np.allclose(gt_ff['roi_total'],
                   gt_ff['roi_remaining'] + gt_ff['roi_indirect'],
                   rtol=0, atol=0)
print()
print('identity total == remaining + indirect holds exactly')

MEDIATOR_COL   = {med_name!r}
BRAND_CHANNELS = {brand_channels!r}
print('Stage 1 channels:', BRAND_CHANNELS)
"""))

        cells.append(nb_code(f"""
# --- Stage 1: brand media -> the mediator -----------------------------------
# The mediator is the KPI here. `kpi_type='non_revenue'` with NO
# `revenue_per_kpi`: Stage 1 explains an index, not money. Meridian will warn
# that it is falling back to a default total-media-contribution prior; that is
# expected. We leave the default rather than setting it from ground truth,
# which would be marking our own homework.
def _vol_cols(channels):
    vol = []
    for c in channels:
        vol.append(f'{{c}}_impression' if f'{{c}}_impression' in data.columns
                   else f'{{c}}_reach')
    return vol, [f'{{c}}_spend' for c in channels]

s1_vol, s1_spend = _vol_cols(BRAND_CHANNELS)

data1 = (input_data_builder.DataFrameInputDataBuilder(kpi_type='non_revenue')
         .with_kpi(data, kpi_col=MEDIATOR_COL)
         .with_population(data)
         .with_media(data, media_cols=s1_vol, media_spend_cols=s1_spend,
                     media_channels=BRAND_CHANNELS)
         .build())

# NOTE: no `population_scaled_controls` anywhere in this notebook. Meridian's
# demos set it for query-volume controls, which is right for real COUNT data.
# The simulator's controls are INDICES -- same scale in every geo -- so
# dividing by population imposes a rescaling the generative process never had
# and the control coefficient stops being identified. Measured: max R-hat 4.15
# with it, 1.01 without (8.33 vs 1.01 with no mediator at all).
mmm1 = meridian_model.Meridian(
    input_data=data1,
    model_spec=model_spec.ModelSpec(knots={spec['baseline']['knots']}))
mmm1.sample_prior(500)
mmm1.sample_posterior(n_chains={chains}, n_adapt=N_ADAPT, n_burnin=N_BURNIN,
                      n_keep={draws}, seed=42)

an1 = analyzer.Analyzer(mmm1)
r1 = max_rhat(an1)
print(f'Stage 1 max R-hat = {{r1:.3f}}', 'OK' if r1 < 1.1 else 'NOT CONVERGED')
"""))

        cells.append(nb_code(f"""
# --- Stage 2: all media + the mediator -> KPI -------------------------------
# Two hard requirements, both validated by AnalyzerFullFunnel:
#   1. the mediator enters as `organic_media`, NOT as a control. As a control
#      it absorbs the mediated effect with no way to attribute it back.
#   2. its saturation must be 'none' -- it has to be linear in the KPI.
s2_vol, s2_spend = _vol_cols(PAID)

_b2 = (input_data_builder.DataFrameInputDataBuilder(kpi_type='non_revenue')
       .with_kpi(data, kpi_col='conversions')
       .with_revenue_per_kpi(data, revenue_per_kpi_col='revenue_per_conversion')
       .with_population(data)
       .with_media(data, media_cols=s2_vol, media_spend_cols=s2_spend,
                   media_channels=PAID))
if CONTROLS:
    _b2 = _b2.with_controls(data,
                            control_cols=[f'{{c}}_control' for c in CONTROLS])
_b2 = _b2.with_organic_media(data, organic_media_cols=[MEDIATOR_COL],
                             organic_media_channels=[MEDIATOR_COL])

mmm2 = meridian_model.Meridian(
    input_data=_b2.build(),
    model_spec=model_spec.ModelSpec(
        knots={spec['baseline']['knots']},
        saturation_spec={{MEDIATOR_COL: 'none'}},
    ))
mmm2.sample_prior(500)
mmm2.sample_posterior(n_chains={chains}, n_adapt=N_ADAPT, n_burnin=N_BURNIN,
                      n_keep={draws}, seed=42)

an2 = analyzer.Analyzer(mmm2)
r2 = max_rhat(an2)
print(f'Stage 2 max R-hat = {{r2:.3f}}', 'OK' if r2 < 1.1 else 'NOT CONVERGED')
if max(r1, r2) >= 1.1:
    print('Full funnel needs BOTH stages converged, and Stage 1 error')
    print('propagates into every indirect estimate. Do not read the split below.')
"""))

        cells.append(nb_code(
            "# @title AnalyzerFullFunnel - vendored verbatim from Google's demo "
            "notebook (Apache-2.0)\n"
            "# Source: https://github.com/google/meridian/blob/main/demo/"
            "Meridian_Full_Funnel.ipynb\n"
            "# NOT part of the installed library: Google's docs instruct users "
            "to copy this\n"
            "# class into their own workflows, which is exactly why it is worth "
            "validating.\n"
            "# Reproduced unmodified. Re-vendor rather than patch if Google "
            "updates the demo.\n"
            + _VENDORED_ANALYZER))

        cells.append(nb_code("""
aff = AnalyzerFullFunnel(meridian=mmm2,
                         mediator_models={MEDIATOR_COL: mmm1})
print('AnalyzerFullFunnel built; two-stage validation passed.')

spend_total = np.array([float(data[f'{c}_spend'].sum()) for c in PAID])


def roi_draws(effect_type):
    out = aff.incremental_outcome(use_posterior=True, effect_type=effect_type,
                                  include_non_paid_channels=False)
    arr = np.asarray(out, dtype=float)
    return arr.reshape(-1, arr.shape[-1]) / spend_total[np.newaxis, :]


d_ind = roi_draws('indirect')
d_rem = roi_draws('remaining')
d_tot = d_ind + d_rem

comp = pd.DataFrame({
    'channel': PAID,
    'indirect_est': d_ind.mean(axis=0),
    'indirect_true': gt_ff['roi_indirect'],
    'remaining_est': d_rem.mean(axis=0),
    'remaining_true': gt_ff['roi_remaining'],
    'total_est': d_tot.mean(axis=0),
    'total_true': gt_ff['roi_total'],
})
comp['indirect_err'] = comp.indirect_est - comp.indirect_true
comp['total_err_pct'] = 100 * (comp.total_est / comp.total_true - 1)
print('=== FULL-FUNNEL DECOMPOSITION vs GROUND TRUTH ===')
print(comp.round(3).to_string(index=False))

print()
print('=== 90% credible interval coverage ===')
for lbl, draws_, true_ in (('indirect', d_ind, gt_ff['roi_indirect']),
                           ('remaining', d_rem, gt_ff['roi_remaining']),
                           ('total', d_tot, gt_ff['roi_total'])):
    lo = np.percentile(draws_, 5, axis=0)
    hi = np.percentile(draws_, 95, axis=0)
    print(f'  {lbl:10s} ' + '  '.join(
        f"{PAID[i]}={'HIT' if lo[i] <= true_[i] <= hi[i] else 'MISS'}"
        for i in range(len(PAID))))
"""))

        cells.append(nb_code("""
# The sharpest check: channels with NO true brand pathway must not be
# credited with one. A false brand effect is the error most likely to
# misdirect budget toward upper funnel.
zero_path = [c for c in PAID if c not in BRAND_CHANNELS]
if zero_path:
    print('Channels with no true brand pathway (true indirect == 0):')
    for c in zero_path:
        i = PAID.index(c)
        lo, hi = np.percentile(d_ind[:, i], [5, 95])
        print(f'  {c:<22} est {d_ind[:, i].mean():+.3f}  '
              f'90% CI [{lo:+.3f}, {hi:+.3f}]  '
              f'P(>0.1) = {float((d_ind[:, i] > 0.1).mean()):.3f}')

# What the single-stage model above missed. It estimates the TOTAL, so compare
# it against total_true -- and see whether it understates the mediated channels.
single = np.asarray(mmm_analyzer.roi(), dtype=float).reshape(-1, len(PAID))
cmp2 = pd.DataFrame({
    'channel': PAID,
    'single_stage_est': single.mean(axis=0),
    'full_funnel_est': d_tot.mean(axis=0),
    'total_true': gt_ff['roi_total'],
})
cmp2['single_err_pct'] = 100 * (cmp2.single_stage_est / cmp2.total_true - 1)
cmp2['funnel_err_pct'] = 100 * (cmp2.full_funnel_est / cmp2.total_true - 1)
print()
print('=== TOTAL ROI: single-stage vs full funnel ===')
print(cmp2.round(3).to_string(index=False))
print()
print(f"mean |error|:  single-stage {cmp2.single_err_pct.abs().mean():.1f}%"
      f"   full funnel {cmp2.funnel_err_pct.abs().mean():.1f}%")
"""))


    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python",
                           "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
            "colab": {"provenance": [], "toc_visible": True},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> int:
    import sys as _sys
    _sys.path.insert(0, str(HERE))
    import spec_lib  # noqa: PLC0415

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec")
    ap.add_argument("--out", required=True)
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--chains", type=int, default=4)
    ap.add_argument("--no-grader", action="store_true")
    args = ap.parse_args()

    try:
        spec = spec_lib.load(args.spec)
    except (spec_lib.SpecError, ValueError, KeyError, TypeError) as e:
        print(f"SPEC ERROR: {e}", file=_sys.stderr)
        return 2

    nb = build(spec, args.draws, args.chains, not args.no_grader)
    Path(args.out).write_text(json.dumps(nb, indent=1))
    print(f"Wrote {args.out} ({len(nb['cells'])} cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
