"""
Build clean datasets for the Road Not Taken counterfactual analysis.
"""
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

print("=" * 55)
print("BUILDING CLEAN DATASETS")
print("=" * 55)

# ── Load US FRED data ──────────────────────────────────────────────────────
print("\nLoading US FRED data...")

us_files = {
    "gdp_growth":   "data/us_gdp_growth.csv",
    "house_price":  "data/us_house_price.csv",
    "cpi":          "data/us_cpi.csv",
    "unemployment": "data/us_unemployment.csv",
    "bank_credit":  "data/us_bank_credit.csv",
    "fed_balance":  "data/us_fed_balance.csv",
    "treasury_10y": "data/us_treasury_10y.csv",
    "wage_growth":  "data/us_wage_growth.csv",
}

us_raw = {}
for name, path in us_files.items():
    us_raw[name] = pd.read_csv(path, index_col=0, parse_dates=True).squeeze()
    print(f"  Loaded {name}: {len(us_raw[name])} observations")

# ── Resample everything to quarterly ──────────────────────────────────────
print("\nResampling to quarterly frequency...")

us_q = pd.DataFrame({
    "gdp_growth":   us_raw["gdp_growth"].resample("QE").mean(),
    "house_price":  us_raw["house_price"].resample("QE").last(),
    "cpi":          us_raw["cpi"].resample("QE").mean(),
    "unemployment": us_raw["unemployment"].resample("QE").mean(),
    "bank_credit":  us_raw["bank_credit"].resample("QE").last(),
    "fed_balance":  us_raw["fed_balance"].resample("QE").last(),
    "treasury_10y": us_raw["treasury_10y"].resample("QE").mean(),
    "wage_growth":  us_raw["wage_growth"].resample("QE").mean(),
})

# ── Construct derived variables ────────────────────────────────────────────
print("Constructing derived variables...")

us_q["inflation_rate"]     = us_q["cpi"].pct_change(4) * 100
us_q["house_price_growth"] = us_q["house_price"].pct_change(4) * 100
us_q["credit_growth"]      = us_q["bank_credit"].pct_change(4) * 100
us_q["fed_balance_growth"] = us_q["fed_balance"].pct_change(4) * 100
us_q["real_wage_growth"]   = (
    us_q["wage_growth"].pct_change(4) * 100
) - us_q["inflation_rate"]

base = us_q.loc["2008", "cpi"].iloc[-1]
us_q["cost_of_living_idx"] = us_q["cpi"] / base * 100

us_q = us_q.dropna()

print(f"\nUS quarterly dataset: {len(us_q)} quarters "
      f"({us_q.index[0].strftime('%Y-%m')} – "
      f"{us_q.index[-1].strftime('%Y-%m')})")

# ── Sanity checks ──────────────────────────────────────────────────────────
print("\nSanity checks:")
crisis   = us_q.loc["2008":"2009"]
recovery = us_q.loc["2010":"2019"]
covid    = us_q.loc["2020":"2024"]

print(f"  GDP growth 2008-2009 (crisis)    : {crisis['gdp_growth'].mean():.1f}%")
print(f"  GDP growth 2010-2019 (recovery)  : {recovery['gdp_growth'].mean():.1f}%")
print(f"  House price growth 2008-2009     : {crisis['house_price_growth'].mean():.1f}%")
print(f"  House price growth 2010-2019     : {recovery['house_price_growth'].mean():.1f}%")
print(f"  Credit growth 2008-2009          : {crisis['credit_growth'].mean():.1f}%")
print(f"  Unemployment peak 2008-2009      : {crisis['unemployment'].max():.1f}%")
print(f"  Inflation 2020-2024              : {covid['inflation_rate'].mean():.1f}%")

# ── Load World Bank data ───────────────────────────────────────────────────
# Data is in long format with integer year column
# We pivot to wide format: index=year, columns=country
print("\nLoading and reshaping World Bank data...")

wb_files = {
    "gdp_growth":   "data/wb_gdp_growth.csv",
    "inflation":    "data/wb_inflation.csv",
    "unemployment": "data/wb_unemployment.csv",
    "bank_npls":    "data/wb_bank_npls.csv",
}

wb_wide = {}
for name, path in wb_files.items():
    df = pd.read_csv(path)
    df.columns = ["country", "year", name]

    # year is an integer — convert to proper datetime
    df["year"] = pd.to_datetime(df["year"], format="%Y")

    # Pivot to wide format
    pivoted = df.pivot(index="year", columns="country", values=name)
    pivoted.index.name = "date"
    pivoted = pivoted.sort_index()
    wb_wide[name] = pivoted

    print(f"  {name}: {pivoted.shape} — "
          f"years: {pivoted.index[0].year}–{pivoted.index[-1].year} — "
          f"countries: {list(pivoted.columns)}")

# ── Build per-country panel ────────────────────────────────────────────────
print("\nBuilding per-country panels...")

countries = list(list(wb_wide.values())[0].columns)
panels    = {}

for country in countries:
    country_df = pd.DataFrame()
    for indicator, df in wb_wide.items():
        if country in df.columns:
            country_df[indicator] = df[country]
    panels[country] = country_df
    valid = country_df.dropna(how="all")
    if len(valid) > 0:
        print(f"  {country:<20}: {len(valid)} years, "
              f"{valid.index[0].year}–{valid.index[-1].year}")

# ── Crisis severity ────────────────────────────────────────────────────────
print("\nCrisis severity by country (worst GDP year 2008-2012):")
for country, df in panels.items():
    if "gdp_growth" in df.columns:
        crisis_window = df["gdp_growth"].loc["2008":"2012"].dropna()
        if len(crisis_window) > 0:
            worst_year = crisis_window.idxmin()
            worst_gdp  = crisis_window.min()
            print(f"  {country:<20}: worst GDP = {worst_gdp:.1f}% "
                  f"({worst_year.year})")

# ── Save ───────────────────────────────────────────────────────────────────
print("\nSaving clean datasets...")

us_q.to_csv("data/us_clean.csv")
print("  ✅ Saved data/us_clean.csv")

for country, df in panels.items():
    fname = f"data/intl_{country.lower().replace(' ', '_')}.csv"
    df.to_csv(fname)
    print(f"  ✅ Saved {fname}")

print("\n✅ Dataset build complete!")