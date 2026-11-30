# Industrial Heat Pump Outlook (EU-27, to 2050)

**How fast could industrial heat pumps decarbonise Europe's process heat?** This repository holds a small, transparent machine-learning model trained on open Eurostat data. It projects EU-27 industrial heat-pump output to 2050, and an interactive dashboard lets you test the levers for prices, carbon cost and non-price barriers.

**Live dashboard:** https://kaleb-kass.github.io/industrial-heat-pump-outlook/

![Outlook dashboard](figures/outlook_dashboard.png)

---

## Key results

| Indicator | Value |
|---|---|
| Industrial heat-pump heat delivered, 2024 | **7.9 TWh** (Eurostat; the 2023 value of 7.3 TWh matches EHPA's independent estimate of about 7 TWh) |
| Technical potential (all EU industrial heat below 200 °C) | **722 TWh/yr**, so today's uptake is about 1% |
| Projection for 2050 at today's prices (median, 10–90% range) | **103 TWh** (64–164), **14%** of the potential |
| 2050 under tax reform (electricity-to-gas ratio 2.0) or a carbon price of +€120/t | about 145 TWh |
| 2050 under a full policy push (price reform, carbon price and removal of non-price barriers) | about 520 TWh |
| Price effect on growth (β) | −0.025 per unit of price ratio, **90% CI −0.099 to +0.046** |

**What the results mean**
1. **Prices alone don't explain deployment.** The price effect has the expected sign, but its uncertainty range includes zero. Uptake so far has barely responded to the electricity-to-gas price ratio, so **non-price barriers dominate**: site-specific integration, perceived risk, and a lack of standardised products.
2. **Price reform helps but isn't enough.** Lowering the price ratio or adding a carbon price raises 2050 output by roughly 40%. Combined with the removal of non-price barriers, output becomes about five times higher.
3. **The official data have gaps.** Spain reports about 70% of EU industrial heat-pump heat, while Germany, France and the Netherlands report almost none. That reflects reporting practice, not real deployment. A consistent EU inventory of industrial heat provision is needed.

---

## Model

A logistic (S-curve) diffusion model whose growth rate responds to the industrial electricity-to-gas price ratio:

```
H[t+1] = H[t] + r[t] · H[t] · (1 − H[t] / K)
r[t]   = m · ( r0 + β · (R[t] − R̄) ) + ε[t]
```

| Symbol | Meaning | Value |
|---|---|---|
| `H` | Industrial heat-pump heat output, TWh/yr | Eurostat ambient heat × COP/(COP − 1), with COP = 3 |
| `K` | Market ceiling | 722 TWh (all heat below 200 °C, EHPA 2025) or 178 TWh (bottom-up, 4 sectors, Marina et al. 2021) |
| `R` | Electricity-to-gas price ratio for industry, excl. VAT | Eurostat; R̄ = 3.14 (2014–2023 mean) |
| `r0` | Base growth rate | **9.8%/yr** (90% CI 7.3–12.0%) |
| `β` | Price effect | **−0.025** (90% CI −0.099 to +0.046) |
| `ε` | Year-to-year noise | σ = 4.7 percentage points |
| `m` | Removal of non-price barriers | **Scenario assumption**, not estimated (1 by default) |

**Training:** least squares on the annual growth from 2014 to 2024, the period with a consistent EU series. Uncertainty comes from a pairs bootstrap (400 resamples, seed 42) plus residual noise in each simulated year.

**Validation:** trained on 2014–2019 only and run forward with observed prices, the model predicted the unseen years 2021–2024 with a **14.5% mean absolute percentage error**. It overshoots 2022–2024, when the energy crisis slowed investment.

**Why such a small model?** There are only eleven years of consistent data. A larger machine-learning or deep-learning model would overfit and could not extrapolate to 2050. A small model with explicit uncertainty is the honest choice, and each of its parameters has a physical or economic meaning.

---

## Data (open)

| Dataset | Eurostat code | Used for |
|---|---|---|
| Complete energy balances: ambient heat (heat pumps), industry final consumption | [`nrg_bal_c`](https://ec.europa.eu/eurostat/databrowser/view/nrg_bal_c/default/table) | Heat-pump output, EU-27 and by country |
| Electricity prices, non-household consumers (band ID, excl. VAT) | [`nrg_pc_205`](https://ec.europa.eu/eurostat/databrowser/view/nrg_pc_205/default/table) | Price ratio |
| Gas prices, non-household consumers (band I3, excl. VAT) | [`nrg_pc_203`](https://ec.europa.eu/eurostat/databrowser/view/nrg_pc_203/default/table) | Price ratio |

A snapshot of the raw API responses, retrieved in November 2026, is in `data/raw/`. The processed series is in `data/eu27_industrial_heat_pumps.csv`. Eurostat data are reused under the [Eurostat copyright and licence policy](https://ec.europa.eu/eurostat/about-us/policies/copyright) (CC BY 4.0).

---

## Reproduce

```bash
pip install -r requirements.txt
python model/fit_model.py --offline   # reproduces docs/model.json from the data/raw snapshot
python model/fit_model.py             # or download fresh data from the Eurostat API
```

Then open `docs/index.html` in a browser; the dashboard reads the fitted parameters embedded in the page.

## Repository structure

```
model/fit_model.py                  data download, model fit, hold-out test, bootstrap -> docs/model.json
docs/index.html                     interactive dashboard (served by GitHub Pages)
docs/model.json                     fitted parameters, bootstrap draws and data used by the dashboard
data/raw/                           Eurostat API snapshot (Nov 2026)
data/eu27_industrial_heat_pumps.csv processed annual series
data/scenario_runs.json             scenario projections used for the static figure
figures/outlook_dashboard.png       static summary figure
```

## Limitations

- Heat output is inferred from ambient heat with an average COP of 3; real COPs vary by site and temperature lift.
- The consistent EU series covers only 2014–2024, and national reporting is incomplete (see the data-gap finding above).
- The barrier-removal multiplier `m` is a scenario lever, not a fitted parameter.
- The logistic ceiling is a technical potential, not a forecast of economic uptake.

## Context

This model was developed as part of an application to the **HeatMinds** Marie Skłodowska-Curie Doctoral Network (position DC15, University of Seville): *Impact of regulatory framework and energy policies on the pathway to decarbonise industrial heat*. It is a first prototype of the evidence tools that project targets, such as an EU industrial heat dashboard and AI-based scenarios of regulatory frameworks.

## Author

**Kaleb Kassa Lafebo** · [github.com/Kaleb-kass](https://github.com/Kaleb-kass)

## Licence

Code: MIT (see `LICENSE`). Data: Eurostat, CC BY 4.0.
