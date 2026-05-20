"""
Final Dashboard: The Road Not Taken
Unified visualization combining all four models into one research-grade figure.

Panels:
1. The actual vs counterfactual house price paths (Model 3)
2. Cost of living actual vs counterfactual (Model 3)
3. Wealth share of bottom 50% over time with counterfactual (Model 4)
4. The dollar transfer to top 1% by scenario (Model 4)
5. Unemployment — actual vs counterfactual range (Model 3)
6. Synthetic control GDP comparison (Model 2)
7. Summary findings table
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings("ignore")

print("=" * 55)
print("FINAL DASHBOARD: THE ROAD NOT TAKEN")
print("=" * 55)

# ── Load all model outputs ─────────────────────────────────────────────────
print("\nLoading model outputs...")

us           = pd.read_csv("data/us_clean.csv",
                           index_col=0, parse_dates=True)
wealth       = pd.read_csv("data/wealth_distribution.csv",
                           index_col=0, parse_dates=True)
synthetic    = pd.read_csv("data/synthetic_usa.csv",
                           index_col=0, parse_dates=True)
actual_intl  = pd.read_csv("data/actual_usa_intl.csv",
                           index_col=0, parse_dates=True)

sim_mild     = pd.read_csv("data/simulation_mild.csv",
                           index_col=0, parse_dates=True)
sim_moderate = pd.read_csv("data/simulation_moderate.csv",
                           index_col=0, parse_dates=True)
sim_severe   = pd.read_csv("data/simulation_severe.csv",
                           index_col=0, parse_dates=True)

print("  ✅ All model outputs loaded")

# ── Colors ─────────────────────────────────────────────────────────────────
DARK   = "#1C2833"
PANEL  = "#2C3E50"
BLUE   = "#2C5F8A"
ORANGE = "#E07B39"
RED    = "#C0392B"
GREEN  = "#3A8A5C"
PURPLE = "#8E44AD"
GRAY   = "#95A5A6"
WHITE  = "#FFFFFF"
GOLD   = "#F4D03F"

CRISIS = "2008-09-30"

def style_ax(ax, title, fontsize=9):
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=WHITE, labelsize=7)
    ax.xaxis.label.set_color(WHITE)
    ax.yaxis.label.set_color(WHITE)
    ax.set_title(title, color=WHITE, fontsize=fontsize,
                 fontweight="bold", pad=6)
    for spine in ax.spines.values():
        spine.set_edgecolor("#4A4A4A")
    ax.grid(axis="y", color="#4A4A4A", linewidth=0.4, linestyle="--")

# ── Figure layout ──────────────────────────────────────────────────────────
fig = plt.figure(figsize=(20, 16), facecolor=DARK)
gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.5, wspace=0.35)

fig.suptitle(
    "THE ROAD NOT TAKEN\n"
    "A Counterfactual Analysis of the 2008 Bank Bailouts\n"
    "What Would US Housing, Inflation, and Wealth Look Like Today?",
    fontsize=15, fontweight="bold", color=WHITE, y=0.99,
    linespacing=1.5
)

# ── Panel 1: House prices ──────────────────────────────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
style_ax(ax1, "① House Prices: Actual vs No-Bailout")

actual_house = us["house_price"].loc[CRISIS:]
ax1.plot(actual_house.index, actual_house.values,
         color=ORANGE, linewidth=2.5, label="Actual", zorder=5)
ax1.plot(sim_mild.index,     sim_mild["house"],
         color=GREEN,  linewidth=1.5, linestyle="--", label="Mild")
ax1.plot(sim_moderate.index, sim_moderate["house"],
         color=BLUE,   linewidth=1.5, linestyle="--", label="Moderate")
ax1.plot(sim_severe.index,   sim_severe["house"],
         color=RED,    linewidth=1.5, linestyle="--", label="Severe")
ax1.fill_between(sim_mild.index,
                 sim_mild["house"], sim_severe["house"],
                 alpha=0.15, color=BLUE)
ax1.set_ylabel("Case-Shiller Index", color=WHITE)
ax1.legend(facecolor=PANEL, labelcolor=WHITE, fontsize=6)

# ── Panel 2: Cost of living ────────────────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
style_ax(ax2, "② Cost of Living: Actual vs No-Bailout")

actual_coli = us["cost_of_living_idx"].loc[CRISIS:]
ax2.plot(actual_coli.index,  actual_coli.values,
         color=ORANGE, linewidth=2.5, label="Actual", zorder=5)
ax2.plot(sim_mild.index,     sim_mild["coli"],
         color=GREEN,  linewidth=1.5, linestyle="--", label="Mild")
ax2.plot(sim_moderate.index, sim_moderate["coli"],
         color=BLUE,   linewidth=1.5, linestyle="--", label="Moderate")
ax2.plot(sim_severe.index,   sim_severe["coli"],
         color=RED,    linewidth=1.5, linestyle="--", label="Severe")
ax2.fill_between(sim_mild.index,
                 sim_mild["coli"], sim_severe["coli"],
                 alpha=0.15, color=BLUE)
ax2.set_ylabel("Index (2008 Q2 = 100)", color=WHITE)
ax2.legend(facecolor=PANEL, labelcolor=WHITE, fontsize=6)

# ── Panel 3: Unemployment ──────────────────────────────────────────────────
ax3 = fig.add_subplot(gs[0, 2])
style_ax(ax3, "③ Unemployment: Actual vs No-Bailout")

actual_unemp = us["unemployment"].loc[CRISIS:]
ax3.plot(actual_unemp.index, actual_unemp.values,
         color=ORANGE, linewidth=2.5, label="Actual", zorder=5)
ax3.plot(sim_mild.index,     sim_mild["unemp"],
         color=GREEN,  linewidth=1.5, linestyle="--", label="Mild")
ax3.plot(sim_moderate.index, sim_moderate["unemp"],
         color=BLUE,   linewidth=1.5, linestyle="--", label="Moderate")
ax3.plot(sim_severe.index,   sim_severe["unemp"],
         color=RED,    linewidth=1.5, linestyle="--", label="Severe")
ax3.fill_between(sim_mild.index,
                 sim_mild["unemp"], sim_severe["unemp"],
                 alpha=0.15, color=RED)
ax3.axhline(25, color=GRAY, linewidth=0.8, linestyle=":",
            label="Great Depression")
ax3.set_ylabel("Unemployment %", color=WHITE)
ax3.legend(facecolor=PANEL, labelcolor=WHITE, fontsize=6)

# ── Panel 4: Wealth share bottom 50% ──────────────────────────────────────
ax4 = fig.add_subplot(gs[1, 0])
style_ax(ax4, "④ Bottom 50% Wealth Share Over Time")

if "bottom50_share" in wealth.columns:
    ax4.plot(wealth.index, wealth["bottom50_share"],
             color=GREEN, linewidth=2.5, label="Actual bottom 50%")
    ax4.axvline(pd.Timestamp("2008-09-30"), color=GRAY,
                linewidth=1, linestyle=":", label="Bailout")
    ax4.axvline(pd.Timestamp("2020-03-01"), color=GRAY,
                linewidth=0.8, linestyle="--", label="COVID")

    # Add counterfactual 2024 points
    cf_values = {"Mild": 5.5, "Moderate": 7.5, "Severe": 10.5}
    cf_colors = [GREEN, BLUE, RED]
    last_date = pd.Timestamp("2024-12-31")
    for (scenario, val), color in zip(cf_values.items(), cf_colors):
        ax4.scatter(last_date, val, color=color, s=80, zorder=5,
                   label=f"No-bailout {scenario}: {val}%")

ax4.set_ylabel("% of Total Wealth", color=WHITE)
ax4.legend(facecolor=PANEL, labelcolor=WHITE, fontsize=6)

# ── Panel 5: Top 1% wealth share ──────────────────────────────────────────
ax5 = fig.add_subplot(gs[1, 1])
style_ax(ax5, "⑤ Top 1% Wealth Share Over Time")

if "top1_share" in wealth.columns:
    ax5.plot(wealth.index, wealth["top1_share"],
             color=RED, linewidth=2.5, label="Actual top 1%")
    ax5.axvline(pd.Timestamp("2008-09-30"), color=GRAY,
                linewidth=1, linestyle=":", label="Bailout")

    # Counterfactual 2024 points
    cf_top1 = {"Mild": 28.2, "Moderate": 25.7, "Severe": 22.7}
    for (scenario, val), color in zip(cf_top1.items(), [GREEN, BLUE, RED]):
        ax5.scatter(pd.Timestamp("2024-12-31"), val,
                   color=color, s=80, zorder=5,
                   label=f"No-bailout {scenario}: {val}%")

ax5.set_ylabel("% of Total Wealth", color=WHITE)
ax5.legend(facecolor=PANEL, labelcolor=WHITE, fontsize=6)

# ── Panel 6: Dollar transfer ───────────────────────────────────────────────
ax6 = fig.add_subplot(gs[1, 2])
style_ax(ax6, "⑥ Wealth Transferred to Top 1%\nVia Bailout Asset Inflation ($T)")

scenarios   = ["Mild", "Moderate", "Severe"]
transfers   = [5.5, 9.4, 14.0]
bar_colors  = [GREEN, BLUE, RED]

bars = ax6.bar(scenarios, transfers, color=bar_colors, alpha=0.85, width=0.5)
for bar, val in zip(bars, transfers):
    ax6.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 0.1,
             f"${val:.1f}T",
             ha="center", va="bottom",
             color=WHITE, fontsize=10, fontweight="bold")
ax6.set_ylabel("$Trillions", color=WHITE)

# ── Panel 7: Synthetic control GDP ────────────────────────────────────────
ax7 = fig.add_subplot(gs[2, :2])
style_ax(ax7, "⑦ Synthetic Control: US GDP Growth — Actual vs No-Bailout Path\n"
              "(Donor countries: Iceland, Ireland, Latvia — all had crises without full bailouts)",
         fontsize=9)

if "gdp_growth" in synthetic.columns:
    ax7.plot(actual_intl.index,
             actual_intl["gdp_growth"].values,
             color=ORANGE, linewidth=2.5, label="Actual USA", zorder=5)
    ax7.plot(synthetic.index,
             synthetic["gdp_growth"].values,
             color=BLUE, linewidth=2, linestyle="--",
             label="Synthetic USA (no-bailout path)")
    ax7.fill_between(
        synthetic.index,
        actual_intl["gdp_growth"].reindex(synthetic.index),
        synthetic["gdp_growth"],
        alpha=0.2, color=GREEN,
        label="Bailout GDP gap"
    )
    ax7.axvline(pd.Timestamp("2008-01-01"), color=RED,
                linewidth=1.5, linestyle=":", label="Crisis (2008)")
    ax7.axhline(0, color=GRAY, linewidth=0.5)

ax7.set_ylabel("GDP Growth (%)", color=WHITE)
ax7.legend(facecolor=PANEL, labelcolor=WHITE, fontsize=8,
           loc="upper left")

# ── Panel 8: Summary findings table ───────────────────────────────────────
ax8 = fig.add_subplot(gs[2, 2])
ax8.set_facecolor(PANEL)
ax8.axis("off")
ax8.set_title("⑧ Key Findings Summary",
              color=WHITE, fontsize=9, fontweight="bold", pad=6)

findings = [
    ("HOUSING",          "+$241k to median home price"),
    ("COST OF LIVING",   "63% higher than no-bailout"),
    ("UNEMPLOYMENT",     "Saved ~13pp at peak"),
    ("BOTTOM 50%",       "Wealth share: 2.6% to 1.5%"),
    ("WEALTH TRANSFER",  "Top 1% gained $5.5-$14T"),
    ("GDP GROWTH",       "Slower than no-bailout path"),
]

y_pos = 0.88
for label, value in findings:
    ax8.text(0.05, y_pos, label,
             transform=ax8.transAxes,
             color=GOLD, fontsize=9, fontweight="bold")
    ax8.text(0.05, y_pos - 0.09, value,
             transform=ax8.transAxes,
             color=WHITE, fontsize=8)
    y_pos -= 0.16

# ── Footer ─────────────────────────────────────────────────────────────────
fig.text(0.5, 0.005,
         "Models: SVAR (Model 1) · Synthetic Control — Iceland, Ireland, Latvia (Model 2) · "
         "Scenario Simulation (Model 3) · Wealth Counterfactual (Model 4)  |  "
         "Data: FRED, World Bank  |  "
         "Shock parameters calibrated to IMF estimates and no-bailout country outcomes",
         ha="center", fontsize=6.5, color=GRAY)

plt.savefig("outputs/final_dashboard.png", dpi=150,
            bbox_inches="tight", facecolor=DARK)
plt.close()
print("✅ Saved outputs/final_dashboard.png")
print("\n✅ Final dashboard complete!")