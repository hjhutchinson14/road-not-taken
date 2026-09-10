[road-not-taken-README.md](https://github.com/user-attachments/files/32064947/road-not-taken-README.md)
# The Road Not Taken: 2008 Bailout Counterfactual Analysis

**Henry Hutchinson | UMass Amherst MSBA 2027**

A structural macroeconomic model estimating what U.S. housing, inflation, GDP, and unemployment might look like today if the 2008 bank bailouts had never happened. Uses Structural Vector Autoregression (SVAR) with Cholesky identification and multi-scenario simulation on quarterly FRED data (2003–2024).

---

## Research Question

> *If the U.S. government had allowed major financial institutions to fail in 2008 rather than intervening, how much worse would the macroeconomic outcomes have been — and for how long?*

This project applies counterfactual reasoning to one of the most consequential policy decisions in modern U.S. economic history, using the same SVAR framework employed in academic macroeconomic research.

---

## Data

Quarterly U.S. macroeconomic data (2003 Q1 – 2024 Q4) from **FRED (Federal Reserve Bank of St. Louis)**.

| Variable | Description |
|---|---|
| Credit Growth | Domestic credit to private sector (YoY %) |
| House Price Growth | Case-Shiller / FHFA house price index (YoY %) |
| Inflation | CPI all items (YoY %) |
| GDP Growth | Real GDP (QoQ %, SAAR) |
| Unemployment | Civilian unemployment rate (%) |

---

## Methodology

### Structural VAR (SVAR) with Cholesky Identification

Five variables ordered by causal priority:

```
Credit Growth → House Price Growth → Inflation → GDP Growth → Unemployment
```

This ordering reflects the economic prior that credit conditions propagate to asset markets, then to prices, then to real output, and finally to labor markets — consistent with the transmission mechanism documented in the financial crisis literature.

**Pipeline:**
1. Stationarity testing (ADF) — first-differencing applied where required
2. Optimal lag selection via information criteria (AIC/BIC)
3. VAR estimation + Cholesky structural decomposition
4. Impulse response functions (IRFs) — traces shock propagation across variables
5. Structural break analysis at 2008 Q3 (the moment of peak bailout intervention)

### Counterfactual Simulation

Three severity scenarios estimated using multipliers applied to observed crisis outcomes:

| Scenario | GDP Multiplier | Rationale |
|---|---|---|
| Mild | 2.0× | Partial contagion — some institutions survive |
| Moderate | 3.0× | Full cascade — no TARP, no FDIC backstop |
| Severe | 5.0× | Systemic collapse — Depression-level contraction |

The structural break analysis compares pre- and post-bailout correlations between credit growth, housing, and unemployment to test whether policy intervention fundamentally altered macroeconomic dynamics.

---

## Key Results

- IRFs confirm that credit shocks propagate to unemployment with a 3–5 quarter lag
- Post-bailout correlations between credit and housing diverged significantly from pre-crisis patterns, consistent with structural stabilization
- Under the "Moderate" scenario, simulated GDP contraction exceeds 3× the realized trough — approximately equivalent to the 1929–33 Depression decline

---

## Skills Demonstrated

- **SVAR modeling**: Cholesky identification, lag selection, structural decomposition
- **Time-series econometrics**: ADF stationarity testing, impulse response analysis
- **Counterfactual reasoning**: Scenario simulation from structural parameters
- **Python**: `statsmodels`, `pandas`, `matplotlib`
- **FRED API**: Quarterly macro data retrieval and transformation

---

## Project Structure

```
road-not-taken/
├── src/
│   └── svar_model.py       # Full SVAR pipeline + counterfactual simulation
├── outputs/                # IRF charts, structural break plots, scenario tables
└── requirements.txt
```

---

## Background

This project grew out of my interest in public choice economics and the political economy of crisis intervention. The 2008 bailouts represent a natural experiment — one of the rare cases where a policy decision was large enough, fast enough, and well-documented enough to model. Rather than just describing what happened, I wanted to estimate the counterfactual distribution of outcomes under no intervention.

---

## A Note on Tooling

Code scaffolding and boilerplate were built with AI assistance (Claude by Anthropic). The research design, variable selection, identification strategy, and all analytical conclusions are my own.

---

*Data: FRED (Federal Reserve Bank of St. Louis) | Model: SVAR (Cholesky) | Author: Henry Hutchinson*
