"""
Transform M5 Kaggle data to demand-forecast-ml format.
Simplified version: last 71 days, all stores sampled.
"""
import pandas as pd
import numpy as np
from pathlib import Path

print("Loading M5 data...")
sales = pd.read_csv("m5-forecasting-accuracy/sales_train_validation.csv")
calendar = pd.read_csv("m5-forecasting-accuracy/calendar.csv")
prices = pd.read_csv("m5-forecasting-accuracy/sell_prices.csv")

print(f"Sales shape: {sales.shape} ({len(sales)} items)")
print(f"Calendar: {len(calendar)} days")

# ── Keep only last 71 days of sales data ────────────────────────────────────

d_cols = [col for col in sales.columns if col.startswith("d_")]
# Sort numerically (not lexicographically)
d_cols = sorted(d_cols, key=lambda x: int(x.split("_")[1]))
last_71 = d_cols[-71:]  # About 16 months

print(f"\nUsing {len(last_71)} days: {last_71[0]} to {last_71[-1]}")

# ── Create date mapping ────────────────────────────────────────────────────

calendar_clean = calendar[["d", "date"]].copy()
# calendar.d is already "d_1", "d_2", etc — no need to add prefix
calendar_clean["date"] = pd.to_datetime(calendar_clean["date"])

date_map = dict(zip(calendar_clean["d"], calendar_clean["date"]))

# ── Melt sales to long format ────────────────────────────────────────────

print("Melting sales to long format...")  
id_vars = ["item_id", "store_id", "dept_id", "cat_id"]
print(f"Cols to melt: {len(last_71)}")
print(f"last_71[0] = {last_71[0]}, last_71[-1] = {last_71[-1]}")

sales_long = sales[id_vars + last_71].melt(
    id_vars=id_vars,
    value_vars=last_71,
    var_name="d",
    value_name="demand"
)

print(f"Long format shape: {sales_long.shape}, rows: {len(sales_long)}")

# Map dates
print("Mapping dates...")
sales_long["date"] = sales_long["d"].map(date_map)
sales_long = sales_long.dropna(subset=["date"])
sales_long["date"] = pd.to_datetime(sales_long["date"])

print(f"After date mapping: {len(sales_long):,} rows")

# ── Aggregate to weekly ────────────────────────────────────────────────────

print("Aggregating to weekly...")
sales_long["sku"] = sales_long["item_id"] + "_" + sales_long["store_id"]
sales_long["week"] = sales_long["date"].dt.to_period("W-MON")

sales_weekly = sales_long.groupby(["week", "sku"])["demand"].sum().reset_index()
sales_weekly["date"] = sales_weekly["week"].dt.to_timestamp()
sales_weekly = sales_weekly[["date", "sku", "demand"]].sort_values("date").reset_index(drop=True)

print(f"Weekly sales: {len(sales_weekly):,} rows, {sales_weekly['sku'].nunique()} SKUs")
if len(sales_weekly) == 0:
    print("ERROR: No weekly sales generated!")
    exit(1)

# ── Create promotions from price variance ──────────────────────────────────

print("\nCreating promotions...")

# Add SKU column to prices
prices["sku"] = prices["item_id"] + "_" + prices["store_id"]

# Calculate baseline price per SKU (25th percentile)
sku_base_price = prices.groupby("sku")["sell_price"].quantile(0.25).reset_index()
sku_base_price.columns = ["sku", "base_price"]

prices = prices.merge(sku_base_price, on="sku")
prices["discount_pct"] = ((prices["base_price"] - prices["sell_price"]) / prices["base_price"] * 100).clip(0, 100)
prices["is_promotion"] = (prices["discount_pct"] > 2).astype(int)

# Map wm_yr_wk to dates using calendar
cal_weekly = calendar[["wm_yr_wk", "date"]].drop_duplicates().copy()
cal_weekly["date"] = pd.to_datetime(cal_weekly["date"])

prices = prices.merge(cal_weekly, on="wm_yr_wk", how="left")
prices["date"] = pd.to_datetime(prices["date"])
prices["week"] = prices["date"].dt.to_period("W-MON")

promo_weekly = prices.groupby(["week", "sku"]).agg({
    "is_promotion": "max",
    "discount_pct": "mean"
}).reset_index()
promo_weekly["date"] = promo_weekly["week"].dt.to_timestamp()
promo_weekly = promo_weekly[["date", "sku", "is_promotion", "discount_pct"]].sort_values("date").reset_index(drop=True)

print(f"Promotions: {len(promo_weekly):,} rows")

# ── Merge and save ─────────────────────────────────────────────────────────

print("\nMerging sales + promos...")
final = sales_weekly.merge(promo_weekly, on=["date", "sku"], how="left")
final["is_promotion"] = final["is_promotion"].fillna(0).astype(int)
final["discount_pct"] = final["discount_pct"].fillna(0.0)
final = final.sort_values("date").reset_index(drop=True)

Path("data/raw").mkdir(parents=True, exist_ok=True)

# Save
final[["date", "sku", "demand"]].to_csv("data/raw/sales.csv", index=False)
final[["date", "sku", "is_promotion", "discount_pct"]].to_csv("data/raw/promotions.csv", index=False)

print("\n" + "="*60)
print("✓ M5 DATA READY")
print("="*60)
print(f"Date range: {final['date'].min().date()} to {final['date'].max().date()}")
print(f"Total weeks: {final['date'].nunique()}")
print(f"Unique SKUs: {final['sku'].nunique()}")
print(f"Rows: {len(final):,}")
print(f"Promotion rate: {final['is_promotion'].mean():.1%}")
print(f"\n✓ data/raw/sales.csv")
print(f"✓ data/raw/promotions.csv")
print(f"\nReady to train with: python scripts/run_pipeline.py")
