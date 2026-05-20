"""
Model 2: Synthetic Control Method
Road Not Taken — 2008 Bailout Counterfactual Analysis

What this model does:
1. Uses Iceland, Ireland, and Latvia as donor countries
   (all had banking crises WITHOUT full bailouts)
2. Finds the optimal weighted combination of these countries
   that best matches US pre-crisis economic trajectory
3. Projects what the US would have looked like post-2008
   following the donor country path
4. Compares synthetic US vs actual US for:
   - GDP growth
   - Unemployment
   - Inflation
   - Housing (proxied from US data with crisis shock applied)
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.optimize import minimize
import warnings
warnings.filterwarnings("ignore")

print("=" * 55)
print("MODEL 2: SYNTHETIC CONTROL")
print("=" * 55)

# ── Load data ──────────────────────────────────────────────────────────────
print("\nLoading country data...")

# Load each country panel
iceland  = pd.read_csv("data/intl_iceland.csv",
                       index_col=0, parse_dates=True)
ireland  = pd.read_csv("data/intl_ireland.csv",
                       index_col=0, parse_dates=True)
latvia   = pd.read_csv("data/intl_latvia.csv",
                       index_col=0, parse_dates=True)
usa      = pd.read_csv("data/intl_united_states.csv",
                       index_col=0, parse_dates=True)

# Focus on 2000-2023 for all countries
start = "2000"
end   = "2023"

iceland = iceland.loc[start:end]
ireland = ireland.loc[start:end]
latvia  = latvia.loc[start:end]
usa     = usa.loc[start:end]

print(f"  Iceland : {len(iceland)} years")
print(f"  Ireland : {len(ireland)} years")
print(f"  Latvia  : {len(latvia)} years")
print(f"  USA     : {len(usa)} years")

# ── Align all countries to common index ───────────────────────────────────
common_index = usa.index
iceland  = iceland.reindex(common_index)
ireland  = ireland.reindex(common_index)
latvia   = latvia.reindex(common_index)

# Forward fill Latvia for early missing years
latvia   = latvia.ffill().bfill()
iceland  = iceland.ffill().bfill()
ireland  = ireland.ffill().bfill()

# ── Pre-crisis and post-crisis periods ────────────────────────────────────
# Pre-crisis: 2000-2007 (before the financial crisis hit)
# Post-crisis: 2008-2023 (what we're trying to predict)
pre_crisis  = common_index[common_index.year <  2008]
post_crisis = common_index[common_index.year >= 2008]

print(f"\nPre-crisis period  : {pre_crisis[0].year}–{pre_crisis[-1].year} "
      f"({len(pre_crisis)} years)")
print(f"Post-crisis period : {post_crisis[0].year}–{post_crisis[-1].year} "
      f"({len(post_crisis)} years)")

# ── Synthetic Control Optimization ────────────────────────────────────────
# Find weights w1, w2, w3 for Iceland, Ireland, Latvia such that:
# w1*Iceland + w2*Ireland + w3*Latvia ≈ USA (pre-crisis)
# Constraints: weights sum to 1, all weights >= 0
print("\n" + "=" * 55)
print("SYNTHETIC CONTROL OPTIMIZATION")
print("=" * 55)

def synthetic_loss(weights, donors, target, years):
    """
    Loss function: sum of squared differences between
    synthetic control and actual USA in pre-crisis period
    """
    w1, w2, w3 = weights
    synthetic   = (w1 * donors[0].loc[years] +
                   w2 * donors[1].loc[years] +
                   w3 * donors[2].loc[years])
    actual      = target.loc[years]
    # Only use rows where all data is available
    mask        = synthetic.notna() & actual.notna()
    if mask.sum() == 0:
        return 999
    diff        = synthetic[mask] - actual[mask]
    return float((diff ** 2).sum())

indicators = ["gdp_growth", "inflation", "unemployment"]
optimal_weights = {}

for indicator in indicators:
    print(f"\nOptimizing weights for {indicator}...")

    donors = [
        iceland[indicator],
        ireland[indicator],
        latvia[indicator],
    ]
    target = usa[indicator]

    # Initial guess: equal weights
    w0 = [1/3, 1/3, 1/3]

    # Constraints: weights sum to 1
    constraints = {"type": "eq", "fun": lambda w: sum(w) - 1}

    # Bounds: each weight between 0 and 1
    bounds = [(0, 1), (0, 1), (0, 1)]

    result = minimize(
        synthetic_loss,
        w0,
        args=(donors, target, pre_crisis),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
    )

    optimal_weights[indicator] = result.x
    w = result.x
    print(f"  Iceland: {w[0]:.3f}  Ireland: {w[1]:.3f}  "
          f"Latvia: {w[2]:.3f}  (loss: {result.fun:.3f})")

# ── Build synthetic USA trajectories ──────────────────────────────────────
print("\n" + "=" * 55)
print("BUILDING SYNTHETIC USA TRAJECTORIES")
print("=" * 55)

synthetic_usa = pd.DataFrame(index=common_index)

for indicator in indicators:
    w          = optimal_weights[indicator]
    synthetic  = (w[0] * iceland[indicator] +
                  w[1] * ireland[indicator] +
                  w[2] * latvia[indicator])
    synthetic_usa[indicator] = synthetic

    # Pre-crisis fit quality
    pre_fit  = synthetic.loc[pre_crisis]
    pre_act  = usa[indicator].loc[pre_crisis]
    mask     = pre_fit.notna() & pre_act.notna()
    rmse     = np.sqrt(((pre_fit[mask] - pre_act[mask]) ** 2).mean())
    print(f"  {indicator:<15}: pre-crisis RMSE = {rmse:.2f}")

# ── Compute the gap: actual vs synthetic ──────────────────────────────────
# Positive gap = actual US did BETTER than synthetic (bailout helped)
# Negative gap = actual US did WORSE than synthetic
print("\n" + "=" * 55)
print("THE COUNTERFACTUAL GAP (Actual USA - Synthetic USA)")
print("=" * 55)
print("Positive = bailout helped, Negative = bailout hurt\n")

for indicator in indicators:
    post_actual    = usa[indicator].loc[post_crisis]
    post_synthetic = synthetic_usa[indicator].loc[post_crisis]
    mask           = post_actual.notna() & post_synthetic.notna()
    gap            = (post_actual[mask] - post_synthetic[mask]).mean()
    direction      = "✅ Bailout helped" if (
        (indicator != "unemployment" and gap > 0) or
        (indicator == "unemployment" and gap < 0)
    ) else "⚠️  Bailout may have worsened"
    print(f"  {indicator:<15}: avg gap = {gap:+.2f}  {direction}")

# ── Save synthetic control results ────────────────────────────────────────
synthetic_usa.to_csv("data/synthetic_usa.csv")
usa.to_csv("data/actual_usa_intl.csv")
print("\n✅ Saved data/synthetic_usa.csv")

# ── Visualize ──────────────────────────────────────────────────────────────
DARK  = "#1C2833"
PANEL = "#2C3E50"
BLUE  = "#2C5F8A"
ORANGE= "#E07B39"
RED   = "#C0392B"
GREEN = "#3A8A5C"
GRAY  = "#95A5A6"
WHITE = "#FFFFFF"

fig = plt.figure(figsize=(16, 14), facecolor=DARK)
gs  = gridspec.GridSpec(3, 2, figure=fig, hspace=0.5, wspace=0.35)

fig.suptitle(
    "Model 2: Synthetic Control\n"
    "What Would the US Look Like Without the 2008 Bailouts?\n"
    "Donor Countries: Iceland, Ireland, Latvia (no-bailout path)",
    fontsize=14, fontweight="bold", color=WHITE, y=0.98
)

def style_ax(ax, title):
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=WHITE, labelsize=8)
    ax.xaxis.label.set_color(WHITE)
    ax.yaxis.label.set_color(WHITE)
    ax.set_title(title, color=WHITE, fontsize=10, fontweight="bold")
    for spine in ax.spines.values():
        spine.set_edgecolor("#4A4A4A")
    ax.grid(axis="y", color="#4A4A4A", linewidth=0.5, linestyle="--")

plot_configs = [
    ("gdp_growth",   "GDP Growth (%)",        "Panel 1: GDP Growth — Actual vs Synthetic USA",        (0, 0)),
    ("inflation",    "Inflation (%)",          "Panel 2: Inflation — Actual vs Synthetic USA",         (0, 1)),
    ("unemployment", "Unemployment (%)",       "Panel 3: Unemployment — Actual vs Synthetic USA",      (1, 0)),
]

for indicator, ylabel, title, (row, col) in plot_configs:
    ax = fig.add_subplot(gs[row, col])
    style_ax(ax, title)

    actual_line    = usa[indicator]
    synthetic_line = synthetic_usa[indicator]

    ax.plot(actual_line.index,    actual_line.values,
            color=ORANGE, linewidth=2.5, label="Actual USA")
    ax.plot(synthetic_line.index, synthetic_line.values,
            color=BLUE,   linewidth=2.5, label="Synthetic USA\n(no-bailout path)",
            linestyle="--")

    # Shade the gap post-crisis
    mask = actual_line.notna() & synthetic_line.notna()
    ax.fill_between(
        actual_line.index[mask],
        actual_line.values[mask],
        synthetic_line.values[mask],
        alpha=0.25, color=GREEN,
        label="Bailout gap"
    )

    # Mark crisis
    ax.axvline(pd.Timestamp("2008-01-01"), color=RED,
               linewidth=1.5, linestyle=":", label="Crisis (2008)")
    ax.set_ylabel(ylabel, color=WHITE)
    ax.legend(facecolor=PANEL, labelcolor=WHITE, fontsize=7)

# Panel 4: Weights chart
ax4 = fig.add_subplot(gs[1, 1])
style_ax(ax4, "Panel 4: Synthetic Control Weights\nby Indicator")

weight_df = pd.DataFrame(optimal_weights,
                         index=["Iceland", "Ireland", "Latvia"]).T
x         = np.arange(len(indicators))
w         = 0.25
colors_bar= [BLUE, ORANGE, GREEN]

for i, country in enumerate(["Iceland", "Ireland", "Latvia"]):
    ax4.bar(x + i*w, weight_df[country],
            w, label=country, color=colors_bar[i], alpha=0.85)

ax4.set_xticks(x + w)
ax4.set_xticklabels(indicators, color=WHITE, fontsize=8)
ax4.set_ylabel("Weight", color=WHITE)
ax4.legend(facecolor=PANEL, labelcolor=WHITE, fontsize=8)

# Panel 5: All donor countries GDP comparison
ax5 = fig.add_subplot(gs[2, :])
style_ax(ax5, "Panel 5: GDP Growth — All Countries 2000–2023\n"
              "The No-Bailout Paths vs Actual USA")

country_data = {
    "USA (Actual)": (usa["gdp_growth"],     ORANGE, "-",  2.5),
    "Iceland":      (iceland["gdp_growth"], BLUE,   "--", 1.5),
    "Ireland":      (ireland["gdp_growth"], GREEN,  "--", 1.5),
    "Latvia":       (latvia["gdp_growth"],  RED,    "--", 1.5),
}

for label, (series, color, ls, lw) in country_data.items():
    ax5.plot(series.index, series.values,
             color=color, linewidth=lw, linestyle=ls, label=label)

ax5.axvline(pd.Timestamp("2008-01-01"), color=GRAY,
            linewidth=1, linestyle=":", label="Crisis (2008)")
ax5.axhline(0, color=GRAY, linewidth=0.5)
ax5.set_ylabel("GDP Growth (%)", color=WHITE)
ax5.legend(facecolor=PANEL, labelcolor=WHITE, fontsize=9,
           loc="upper left")

fig.text(0.5, 0.01,
         "Synthetic control weights optimized to minimize pre-crisis RMSE  |  "
         "Donor countries: Iceland (let banks fail), "
         "Ireland (austerity), Latvia (internal devaluation)",
         ha="center", fontsize=7, color=GRAY)

plt.savefig("outputs/synthetic_control.png", dpi=150,
            bbox_inches="tight", facecolor=DARK)
plt.close()
print("✅ Saved outputs/synthetic_control.png")
print("\n✅ Model 2 complete!")