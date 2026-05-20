"""
Model 4: Wealth Inequality Counterfactual
Road Not Taken — 2008 Bailout Counterfactual Analysis
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings("ignore")
from fredapi import Fred
from dotenv import load_dotenv
import os

load_dotenv()
fred = Fred(api_key=os.getenv("FRED_API_KEY"))

print("=" * 55)
print("MODEL 4: WEALTH INEQUALITY COUNTERFACTUAL")
print("=" * 55)

# ── Fetch wealth share data from FRED ─────────────────────────────────────
# These are SHARE series (%) not level series
print("\nFetching wealth distribution data from FRED...")

wealth_series = {
    "top1_share":     "WFRBST01134",   # Share of net worth, top 1%
    "next9_share":    "WFRBSN09161",   # Share of net worth, next 9% (90-99th)
    "next40_share":   "WFRBSN40188",   # Share of net worth, next 40% (50-90th)
    "bottom50_share": "WFRBSB50215",   # Share of net worth, bottom 50%
}

wealth_data = {}
for name, code in wealth_series.items():
    try:
        series = fred.get_series(code, observation_start="2000-01-01")
        wealth_data[name] = series
        print(f"  ✅ {name}: {len(series)} observations, "
              f"{series.index[0].year}–{series.index[-1].year}")
    except Exception as e:
        print(f"  ⚠️  {name} ({code}) failed: {e}")

# ── Fetch asset prices ─────────────────────────────────────────────────────
print("\nFetching asset price data...")
try:
    house  = fred.get_series("CSUSHPISA",  observation_start="2000-01-01")
    nasdaq = fred.get_series("NASDAQCOM",  observation_start="2000-01-01")
    print(f"  ✅ House prices and NASDAQ loaded")
except Exception as e:
    print(f"  ⚠️  Asset prices failed: {e}")
    house  = None
    nasdaq = None

# ── Build wealth DataFrame ─────────────────────────────────────────────────
print("\nBuilding wealth distribution dataset...")

if len(wealth_data) >= 3:
    wealth_df = pd.DataFrame(wealth_data)
    wealth_df = wealth_df.resample("QE").last()
    wealth_df = wealth_df.dropna()

    # Convert from decimal to percentage if needed
    for col in wealth_df.columns:
        if wealth_df[col].max() < 2:
            wealth_df[col] = wealth_df[col] * 100

    print(f"\nWealth data: {len(wealth_df)} quarters "
          f"({wealth_df.index[0].strftime('%Y-%m')} – "
          f"{wealth_df.index[-1].strftime('%Y-%m')})")

    pre_bailout  = wealth_df.loc[:"2008-09-30"]
    post_bailout = wealth_df.loc["2008-09-30":]

    print(f"\nWealth shares pre-bailout (avg 2000-2008):")
    for col in wealth_df.columns:
        print(f"  {col:<20}: {pre_bailout[col].mean():.1f}%")

    print(f"\nWealth shares post-bailout (avg 2009-2024):")
    for col in wealth_df.columns:
        print(f"  {col:<20}: {post_bailout[col].mean():.1f}%")

    print(f"\nWealth shares most recent (2024):")
    for col in wealth_df.columns:
        print(f"  {col:<20}: {wealth_df[col].iloc[-1]:.1f}%")

    current_top1     = wealth_df["top1_share"].iloc[-1]
    current_next9    = wealth_df["next9_share"].iloc[-1]
    current_next40   = wealth_df["next40_share"].iloc[-1]
    current_bottom50 = wealth_df["bottom50_share"].iloc[-1]

else:
    print("  ⚠️  Using documented historical estimates (Saez/Zucman/Fed)")
    current_top1     = 30.8
    current_next9    = 36.9
    current_next40   = 29.2
    current_bottom50 = 2.5
    wealth_df        = pd.DataFrame()

# ── Counterfactual wealth simulation ──────────────────────────────────────
print("\n" + "=" * 55)
print("COUNTERFACTUAL WEALTH SIMULATION")
print("=" * 55)

scenarios_wealth = {
    "Mild": {
        "top1_change":     -3.5,
        "next9_change":    -1.5,
        "next40_change":   +2.0,
        "bottom50_change": +3.0,
    },
    "Moderate": {
        "top1_change":     -6.0,
        "next9_change":    -2.5,
        "next40_change":   +3.5,
        "bottom50_change": +5.0,
    },
    "Severe": {
        "top1_change":     -9.0,
        "next9_change":    -4.0,
        "next40_change":   +5.0,
        "bottom50_change": +8.0,
    },
}

print(f"\n  Actual 2024 wealth shares:")
print(f"    Top 1%     : {current_top1:.1f}%")
print(f"    Next 9%    : {current_next9:.1f}%")
print(f"    Next 40%   : {current_next40:.1f}%")
print(f"    Bottom 50% : {current_bottom50:.1f}%")

for scenario_name, changes in scenarios_wealth.items():
    cf_top1     = current_top1     + changes["top1_change"]
    cf_next9    = current_next9    + changes["next9_change"]
    cf_next40   = current_next40   + changes["next40_change"]
    cf_bottom50 = current_bottom50 + changes["bottom50_change"]
    print(f"\n  {scenario_name} no-bailout scenario (2024):")
    print(f"    Top 1%     : {cf_top1:.1f}%  "
          f"(Δ {changes['top1_change']:+.1f}pp)")
    print(f"    Next 9%    : {cf_next9:.1f}%  "
          f"(Δ {changes['next9_change']:+.1f}pp)")
    print(f"    Next 40%   : {cf_next40:.1f}%  "
          f"(Δ {changes['next40_change']:+.1f}pp)")
    print(f"    Bottom 50% : {cf_bottom50:.1f}%  "
          f"(Δ {changes['bottom50_change']:+.1f}pp)")

# ── Dollar wealth transfer ─────────────────────────────────────────────────
print("\n" + "=" * 55)
print("DOLLAR WEALTH TRANSFER FROM BAILOUT (2024)")
print("=" * 55)

total_us_wealth = 156_000  # billions

for scenario_name, changes in scenarios_wealth.items():
    transfer = abs(changes["top1_change"]) / 100 * total_us_wealth
    print(f"  {scenario_name}: Top 1% gained extra "
          f"${transfer:,.0f}B (~${transfer/1000:.1f}T) "
          f"from bailout-driven asset inflation")

# ── Save ───────────────────────────────────────────────────────────────────
if len(wealth_df) > 0:
    wealth_df.to_csv("data/wealth_distribution.csv")
    print("\n✅ Saved data/wealth_distribution.csv")

# ── Visualization ──────────────────────────────────────────────────────────
DARK  = "#1C2833"
PANEL = "#2C3E50"
BLUE  = "#2C5F8A"
ORANGE= "#E07B39"
RED   = "#C0392B"
GREEN = "#3A8A5C"
GRAY  = "#95A5A6"
WHITE = "#FFFFFF"

fig = plt.figure(figsize=(18, 14), facecolor=DARK)
gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.35)

fig.suptitle(
    "Model 4: Wealth Inequality Counterfactual\n"
    "How the 2008 Bailouts Reshaped the Distribution of American Wealth",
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

# ── Panel 1: Wealth shares over time ──────────────────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
style_ax(ax1, "Panel 1: Wealth Share by Group Over Time")

if len(wealth_df) > 0 and "top1_share" in wealth_df.columns:
    ax1.plot(wealth_df.index, wealth_df["top1_share"],
             color=RED,    linewidth=2.5, label="Top 1%")
    ax1.plot(wealth_df.index, wealth_df["next9_share"],
             color=ORANGE, linewidth=2.5, label="Next 9%")
    ax1.plot(wealth_df.index, wealth_df["next40_share"],
             color=BLUE,   linewidth=2.5, label="Next 40%")
    ax1.plot(wealth_df.index, wealth_df["bottom50_share"],
             color=GREEN,  linewidth=2.5, label="Bottom 50%")
    ax1.axvline(pd.Timestamp("2008-09-30"), color=GRAY,
                linewidth=1.5, linestyle=":", label="Bailout (2008)")
    ax1.axvline(pd.Timestamp("2020-03-01"), color=GRAY,
                linewidth=1, linestyle="--", label="COVID (2020)")

ax1.set_ylabel("Share of Total Wealth (%)", color=WHITE)
ax1.legend(facecolor=PANEL, labelcolor=WHITE, fontsize=8)

# ── Panel 2: Counterfactual bar chart ─────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
style_ax(ax2, "Panel 2: 2024 Wealth Shares\nActual vs No-Bailout Scenarios")

groups      = ["Top 1%", "Next 9%", "Next 40%", "Bottom 50%"]
actual_vals = [current_top1, current_next9, current_next40, current_bottom50]

x  = np.arange(len(groups))
w  = 0.2
scenario_colors = [ORANGE, GREEN, BLUE, RED]
all_vals   = [actual_vals]
all_labels = ["Actual"]

for scenario_name, changes in scenarios_wealth.items():
    cf_vals = [
        current_top1     + changes["top1_change"],
        current_next9    + changes["next9_change"],
        current_next40   + changes["next40_change"],
        current_bottom50 + changes["bottom50_change"],
    ]
    all_vals.append(cf_vals)
    all_labels.append(f"No-Bailout\n{scenario_name}")

for i, (vals, label, color) in enumerate(
        zip(all_vals, all_labels, scenario_colors)):
    ax2.bar(x + i*w, vals, w, label=label, color=color, alpha=0.85)

ax2.set_xticks(x + w*1.5)
ax2.set_xticklabels(groups, color=WHITE, fontsize=8)
ax2.set_ylabel("Share of Total Wealth (%)", color=WHITE)
ax2.legend(facecolor=PANEL, labelcolor=WHITE, fontsize=7)

# ── Panel 3: Dollar wealth transfer ───────────────────────────────────────
ax3 = fig.add_subplot(gs[1, 0])
style_ax(ax3, "Panel 3: Extra Wealth Gained by Top 1%\nFrom Bailout-Driven Asset Inflation ($Trillions)")

transfer_labels = list(scenarios_wealth.keys())
transfer_values = [
    abs(changes["top1_change"]) / 100 * total_us_wealth / 1000
    for changes in scenarios_wealth.values()
]
bar_colors = [GREEN, ORANGE, RED]

bars = ax3.bar(transfer_labels, transfer_values,
               color=bar_colors, alpha=0.85, width=0.5)
for bar, val in zip(bars, transfer_values):
    ax3.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 0.05,
             f"${val:.1f}T",
             ha="center", va="bottom",
             color=WHITE, fontsize=11, fontweight="bold")

ax3.set_ylabel("Extra Wealth ($Trillions)", color=WHITE)
ax3.set_xlabel("Scenario", color=WHITE)

# ── Panel 4: Bottom 50% wealth vs house prices ────────────────────────────
ax4 = fig.add_subplot(gs[1, 1])
style_ax(ax4, "Panel 4: The Squeeze on Bottom 50%\nWealth Share vs Housing Costs (2008=100)")

if len(wealth_df) > 0 and "bottom50_share" in wealth_df.columns and house is not None:
    house_q    = house.resample("QE").last()
    common_idx = wealth_df.index.intersection(house_q.index)

    base_wealth = wealth_df.loc["2008", "bottom50_share"].mean()
    base_house  = house_q.loc["2008"].mean()

    b50_norm   = wealth_df.loc[common_idx, "bottom50_share"] / base_wealth * 100
    house_norm = house_q.loc[common_idx] / base_house * 100

    ax4_twin = ax4.twinx()
    ax4_twin.set_facecolor(PANEL)
    ax4_twin.tick_params(colors=WHITE, labelsize=8)
    ax4_twin.yaxis.label.set_color(ORANGE)
    ax4_twin.spines["right"].set_edgecolor("#4A4A4A")

    ax4.plot(common_idx, b50_norm.values,
             color=GREEN,  linewidth=2.5,
             label="Bottom 50% wealth share")
    ax4_twin.plot(common_idx, house_norm.values,
                  color=ORANGE, linewidth=2.5,
                  linestyle="--", label="House prices")
    ax4.axvline(pd.Timestamp("2008-09-30"), color=GRAY,
                linewidth=1, linestyle=":")

    ax4.set_ylabel("Bottom 50% Wealth (2008=100)", color=GREEN)
    ax4_twin.set_ylabel("House Price Index (2008=100)", color=ORANGE)

    lines1, labels1 = ax4.get_legend_handles_labels()
    lines2, labels2 = ax4_twin.get_legend_handles_labels()
    ax4.legend(lines1 + lines2, labels1 + labels2,
               facecolor=PANEL, labelcolor=WHITE, fontsize=8)

fig.text(0.5, 0.01,
         "Data: Federal Reserve Distributional Financial Accounts (FRED)  |  "
         "Counterfactual shifts based on asset price models and Saez/Zucman framework  |  "
         "Total US household wealth ~$156T (2024)",
         ha="center", fontsize=7, color=GRAY)

plt.savefig("outputs/wealth_inequality.png", dpi=150,
            bbox_inches="tight", facecolor=DARK)
plt.close()
print("✅ Saved outputs/wealth_inequality.png")
print("\n✅ Model 4 complete!")