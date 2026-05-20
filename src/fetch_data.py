"""
Fetch all data for the Road Not Taken counterfactual analysis.

FRED Data (US):
- GDP growth
- Housing prices (Case-Shiller)
- CPI inflation
- Unemployment
- Bank credit (total loans and leases)
- Fed balance sheet
- 10-year treasury yield (credit conditions proxy)

World Bank Data (Comparison countries):
- Iceland, Ireland, Latvia — countries that had banking crises WITHOUT bailouts
- We need GDP, housing, inflation, unemployment for each
"""
import os
import pandas as pd
import numpy as np
from fredapi import Fred
from dotenv import load_dotenv
import wbdata
import datetime
import warnings
warnings.filterwarnings("ignore")

load_dotenv()
fred = Fred(api_key=os.getenv("FRED_API_KEY"))

# ── FRED: US Data ──────────────────────────────────────────────────────────
print("Fetching US data from FRED...")

us_series = {
    "gdp_growth":     "A191RL1Q225SBEA",  # Real GDP growth rate, quarterly
    "house_price":    "CSUSHPISA",         # Case-Shiller national home price index
    "cpi":            "CPIAUCSL",          # Consumer price index
    "unemployment":   "UNRATE",            # Unemployment rate
    "bank_credit":    "TOTLL",             # Total bank loans and leases
    "fed_balance":    "WALCL",             # Fed balance sheet total assets
    "treasury_10y":   "GS10",              # 10-year treasury yield
    "credit_spread":  "BAMLH0A0HYM2",     # High yield credit spread (risk proxy)
    "sp500":          "SP500",             # S&P 500
    "wage_growth":    "AHETPI",            # Average hourly earnings
}

us_data = {}
for name, code in us_series.items():
    print(f"  Fetching {name} ({code})...")
    try:
        us_data[name] = fred.get_series(code, observation_start="2000-01-01")
        print(f"    ✅ {len(us_data[name])} observations, "
              f"{us_data[name].index[0].year}–{us_data[name].index[-1].year}")
    except Exception as e:
        print(f"    ⚠️  Failed: {e}")

# ── World Bank: Comparison Countries ──────────────────────────────────────
print("\nFetching comparison country data from World Bank...")

# Countries that had banking crises without full bailouts
countries = {
    "ISL": "Iceland",   # Let banks fail, IMF bailout of country not banks
    "IRL": "Ireland",   # Partial bailout but severe austerity
    "LVA": "Latvia",    # Internal devaluation, no bailout
    "USA": "United States",  # For comparison
}

# World Bank indicators
wb_indicators = {
    "NY.GDP.MKTP.KD.ZG": "gdp_growth",      # GDP growth annual %
    "FP.CPI.TOTL.ZG":    "inflation",        # Inflation annual %
    "SL.UEM.TOTL.ZS":    "unemployment",     # Unemployment % of labor force
    "FB.AST.NPER.ZS":    "bank_npls",        # Bank non-performing loans %
}

wb_data = {}
date_range = (datetime.datetime(2000, 1, 1), datetime.datetime(2024, 1, 1))

for indicator, label in wb_indicators.items():
    print(f"  Fetching {label}...")
    try:
        raw = wbdata.get_dataframe(
            {indicator: label},
            country=list(countries.keys()),
        )
        wb_data[label] = raw
        print(f"    ✅ Retrieved for {list(countries.values())}")
    except Exception as e:
        print(f"    ⚠️  Failed: {e}")

# ── Save raw data ──────────────────────────────────────────────────────────
print("\nSaving raw data...")

# Save US FRED data
for name, series in us_data.items():
    series.to_csv(f"data/us_{name}.csv", header=[name])

# Save World Bank data
for label, df in wb_data.items():
    df.to_csv(f"data/wb_{label}.csv")

print("\n✅ All data saved to data/")
print("\nSummary:")
print(f"  US series fetched    : {len(us_data)}")
print(f"  World Bank indicators: {len(wb_data)}")