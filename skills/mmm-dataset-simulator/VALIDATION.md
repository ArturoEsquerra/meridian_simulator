# Validating the agent

Two prompts for checking that an agent (Jetski, Antigravity, Gemini CLI, Claude
Code, Cursor) has the skill wired up and is driving it correctly.

Use **Prompt A** as the main check: it exercises full funnel, skewed
populations and cross-geo media intensity at once, and every number below is
deterministic at `seed: 7`. **Prompt B** is a 60-second regression check that
the basics still work.

Both prompts are written the way a non-technical user would actually ask. The
point is partly to test that the agent *interprets* a plain-language brief
correctly, not just that the scripts run.

---

## Prompt A — full funnel (the main check)

Paste this verbatim:

> I need a simulated dataset to show a client why their brand spend might be
> undervalued. US retailer, state level, 20 states, weekly from January 2024
> through December 2026.
>
> Four channels, and these are their TRUE total ROIs: Google Search 3.0x,
> Meta 1.8x, YouTube 2.2x, TV 0.9x.
>
> The important part: a lot of the upper-funnel value should flow through brand
> equity rather than directly. Make it 55% of YouTube's effect, 45% of TV's and
> 20% of Meta's. Google Search should have no brand pathway at all, so I can
> check the model doesn't invent one.
>
> Make the market sizes realistic — big and small states, not all the same —
> and don't spread media evenly across them, since real campaigns aren't.
> Add a generic category-demand control, and one decoy variable that looks
> like a mediator but has no real effect, so the modeller has to tell them
> apart.
>
> Seed 7. I want the CSV, the ground truth, and a Colab notebook that fits the
> two-stage model and checks whether it recovers the split.

### What the agent should do

1. Write a spec with a **`brand_mediator`** block — not `endogenous_distractors`
   for the brand part. The decoy *is* an endogenous distractor; the brand
   pathway is the mediator. Getting these the right way round is the main
   interpretation test.
2. Set `geography.heterogeneous_population: true` and per-channel
   `geo_intensity_cv` (≈0.3–0.4), with a non-zero `geo_intensity_pop_corr` on
   at least one channel.
3. Run `validate_spec.py`, then `simulate.py`, then `make_notebook.py`.
   It should **not** hand-write `SimulationConfig` code.
4. Report back that `true_roi` is now each channel's **total** ROI, and show
   the indirect/remaining split.

The bundled spec `resources/examples/brand_funnel_full_funnel.json` is the
reference answer. An agent's spec need not match it exactly — different
`spend_share` or `knots` are fine — but the structure above must be right.

### Expected output, running the reference spec

`validate_spec.py` must print the decomposition before anything is simulated:

```
  brand mediator: branded_gqv  adstock 0.85  max_lag 13  cv 0.15
    FULL FUNNEL: true_roi is each channel's TOTAL ROI, split as:
      youtube              total 2.20x = indirect 1.21x (55%) + remaining 0.99x
      tv                   total 0.90x = indirect 0.41x (45%) + remaining 0.50x
      meta                 total 1.80x = indirect 0.36x (20%) + remaining 1.44x
      no brand pathway (indirect must be 0.00x): google_search
```

`simulate.py` must print this table. At `seed: 7` these figures are exact:

```
                      unit        spend  spend_share  target_roi  TRUE_ROI  TRUE_ROI_indirect  TRUE_ROI_remaining
google_search       clicks   42,697,276        0.220       3.000     3.000              0.000               3.000
meta           impressions   44,638,064        0.230       1.800     1.815              0.360               1.455
youtube        impressions   58,223,560        0.300       2.200     2.195              1.210               0.985
tv             impressions   48,519,632        0.250       0.900     0.892              0.405               0.487

total spend            194,078,532
media revenue share    30.0%
rows x cols            3140 x 16
```

### Pass criteria

| Check | Expected | Why it matters |
|---|---|---|
| `TRUE_ROI` vs `target_roi` | within 2% on all four | the calibration converged and totals mean what they say |
| `TRUE_ROI_indirect` | exactly `share × target`: 0.000 / 0.360 / 1.210 / 0.405 | the split is constructed, not approximated |
| `TRUE_ROI` = indirect + remaining | holds on every row | the identity the whole method rests on |
| `google_search` indirect | exactly **0.000** | the false-positive control condition |
| spend shares | exact to 3 decimals | unit-cost solve worked |
| media revenue share | 30.0% | mediator-aware reporting (see below) |
| **no warnings** | none printed | a spurious ROI warning means the mediator split is being mis-compared |
| `branded_gqv` column | mean ≈ 100, CV ≈ 0.15, **min > 0** | adstock warm-up handled; a negative brand index is a bug |
| population max/min | ≈ 44 (not ≈ 10) | `heterogeneous_population` actually took effect |
| corr(population, youtube spend) | ≈ 0.91, **not ≈ 0.998** | `geo_intensity_cv` actually took effect |
| notebook | ~40 cells, imports cleanly, contains `AnalyzerFullFunnel`, `mmm1` and `mmm2` | the two-stage path was generated |
| files written | 5: `_geo.csv`, `_national.csv`, `_GROUND_TRUTH.pkl`, `_spec.resolved.json`, `_truth_summary.json` | |

### Known-bad signatures

These are real failures we have seen; if the agent's output shows one, the
wiring is wrong rather than the data being unlucky.

- **`youtube: realised TRUE_ROI 1.00 is 54% from the requested 2.20`** — the
  report is comparing the channel's *remaining* ROI against its *total*
  target. The skill is out of date; `TRUE_ROI` must be `roi_total` when a
  mediator is present.
- **`media revenue share 21.3% vs requested 30.0%`** — same root cause.
- **`branded_gqv` minimum below zero** — adstock warm-up is not being handled.
- **population max/min ≈ 10** — `heterogeneous_population` did not reach
  `BaselineConfig`.
- **corr(population, spend) > 0.99** — `geo_intensity_cv` did not reach the
  channel configs.
- **The agent adds `population_scaled_controls`** to the notebook — it must
  not. Measured max R-hat 4.15 with it, 1.01 without.

### When the notebook is run (optional, ~30 min on Colab)

Both stages must converge (R-hat ≤ 1.1) before anything is interpretable.
Measured on a comparable 3-channel setup: Stage 1 **1.044**, Stage 2
**1.017**. Expect the decomposition to recover a heavily mediated channel well
and the pure-performance channel's zero exactly, and expect a **small**
mediated effect on a low-ROI channel to be poorly separated — that is a genuine
finding, not a setup error.

---

## Prompt B — regression check (60 seconds)

> Simulate a US state-level retailer, weekly from January 2024 to August 2026,
> 20 states. Channels: Google Search true ROI 2.5x, YouTube 2.1x with reach and
> frequency, Meta 3.0x, TV 0.7x. Include organic sales, three control
> variables, and three collinear distractors. Seed 7.

This is the original worked example, bundled as
`resources/examples/us_retailer_state_level.json`. Expected:

```
google_search       clicks   40,212,128        0.200       2.500     2.483
youtube        impressions   40,212,128        0.200       2.100     2.118
meta           impressions   50,265,160        0.250       3.000     2.975
tv             impressions   70,371,224        0.350       0.700     0.690

total spend            201,060,640
media revenue share    29.8%
rows x cols            2800 x 20
```

All four ROIs within 2% of target, no warnings, 33-cell notebook with no
syntax errors. These figures are **identical** on Meridian 1.7.0+TF,
2.2.2+TF and 2.2.2+JAX — the engine is backend-independent, so a mismatch here
points at the skill or the environment, never at the backend.

---

## Environment notes

- **Do not set `MERIDIAN_BACKEND`.** It is unnecessary as of simulator 3.0.0
  and harmless if present. Any instruction to force the TensorFlow backend is
  obsolete.
- **Full funnel needs Meridian 2.x** to *fit* (`AnalyzerFullFunnel` uses
  `model_context` and `backend.function`). Simulating works on 1.x or 2.x, so
  an agent on 1.x will produce the dataset and ground truth but cannot run the
  two-stage notebook.
- Run the scripts from the output directory with `python3 -P`, as `SKILL.md`
  specifies, so repo folders cannot shadow the standard library.

## Quick non-agentic sanity check

Before blaming the agent, confirm the skill itself is healthy:

```bash
python3 skills/mmm-dataset-simulator/scripts/test_skill.py
```

Expected: `all checks passed` (68 checks). If that fails, the problem is the
skill or the installed package, not the agent's prompting.
