# %% [markdown]
# # E-Commerce Sales Data Analysis
# **Mini Project — Data Analytics using Python**
#
# **Goal:** Analyse two years (2024–2025) of online orders from an Indian e-commerce store to find
# what drives revenue — which months, categories, regions, payment modes and customers matter most —
# and turn those findings into business recommendations.
#
# **Steps:** 1) Load data → 2) Clean data → 3) Feature engineering → 4) Exploratory Data Analysis (EDA)
# → 5) Customer segmentation (RFM) → 6) Insights & recommendations

# %% [markdown]
# ## 1. Import libraries and load the data

# %%
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

# One consistent, colour-blind-safe chart style for the whole project
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "text.color": INK, "legend.frameon": False,
})
CHART_DIR = Path("charts"); CHART_DIR.mkdir(exist_ok=True)

def rupees(x, _=None):
    """Format numbers as Indian-style short rupee labels."""
    if abs(x) >= 1e7: return f"₹{x/1e7:.1f} Cr"
    if abs(x) >= 1e5: return f"₹{x/1e5:.1f} L"
    if abs(x) >= 1e3: return f"₹{x/1e3:.0f}K"
    return f"₹{x:.0f}"

def save(fig, name):
    fig.savefig(CHART_DIR / name)
    plt.show()

df = pd.read_csv("data/ecommerce_sales_raw.csv")
print("Shape:", df.shape)
df.head()

# %%
df.info()

# %% [markdown]
# ## 2. Data cleaning
# Check for duplicates, missing values and inconsistent text before analysing anything.

# %%
print("Duplicate rows:", df.duplicated().sum())
print("\nMissing values per column:\n", df.isna().sum()[df.isna().sum() > 0])
print("\nCategory labels before cleaning:", sorted(df["Category"].unique()))
print("\nPayment labels before cleaning:", sorted(df["Payment_Mode"].dropna().unique()))

# %%
raw_rows = len(df)
duplicates_removed = int(df.duplicated().sum())

# 1) Remove exact duplicate rows
df = df.drop_duplicates().copy()

# 2) Fix inconsistent text: trim spaces and use Title Case consistently
df["Category"] = df["Category"].str.strip().str.title().replace({"Home & Kitchen": "Home & Kitchen"})
df["Payment_Mode"] = df["Payment_Mode"].str.strip().str.title()
df["Payment_Mode"] = df["Payment_Mode"].replace({"Upi": "UPI", "Cash On Delivery": "Cash on Delivery"})

# 3) Missing values
#    Age          -> fill with the median (robust to outliers)
#    Payment_Mode -> fill with the most frequent value (mode)
#    City         -> fill using the customer's own city from their other orders, else "Unknown"
#    Rating       -> left blank on purpose: only delivered orders get rated
missing_before = df[["Age", "Payment_Mode", "City"]].isna().sum().to_dict()
df["Age"] = df["Age"].fillna(df["Age"].median()).astype(int)
df["Payment_Mode"] = df["Payment_Mode"].fillna(df["Payment_Mode"].mode()[0])
city_lookup = df.dropna(subset=["City"]).groupby("Customer_ID")["City"].agg(lambda s: s.mode()[0])
df["City"] = df["City"].fillna(df["Customer_ID"].map(city_lookup)).fillna("Unknown")

# 4) Correct data types
df["Order_Date"] = pd.to_datetime(df["Order_Date"])

print("Rows: ", raw_rows, "->", len(df))
print("Category labels after cleaning:", sorted(df["Category"].unique()))
print("Payment labels after cleaning:", sorted(df["Payment_Mode"].unique()))
print("Remaining missing values (excluding Rating):", int(df.drop(columns="Rating").isna().sum().sum()))

# %% [markdown]
# ## 3. Feature engineering
# Create the columns the analysis needs. **Revenue is counted only for delivered orders**
# (cancelled and returned orders bring in no money).

# %%
df["Gross_Amount"] = df["Unit_Price"] * df["Quantity"]
df["Net_Amount"] = (df["Gross_Amount"] * (1 - df["Discount_Pct"] / 100)).round(2)
df["Year"] = df["Order_Date"].dt.year
df["Month"] = df["Order_Date"].dt.month
df["Month_Name"] = df["Order_Date"].dt.strftime("%b")
df["Weekday"] = df["Order_Date"].dt.day_name()
df["Age_Group"] = pd.cut(df["Age"], bins=[17, 24, 34, 44, 65], labels=["18–24", "25–34", "35–44", "45+"])

sales = df[df["Order_Status"] == "Delivered"].copy()   # revenue-generating orders
df.to_csv("data/ecommerce_sales_clean.csv", index=False)
print("Clean data saved. Delivered orders:", len(sales))

# %% [markdown]
# ## 4. Exploratory Data Analysis
# ### 4.1 Key performance indicators (KPIs)

# %%
rev_2024 = sales.loc[sales["Year"] == 2024, "Net_Amount"].sum()
rev_2025 = sales.loc[sales["Year"] == 2025, "Net_Amount"].sum()
kpi = {
    "total_orders": int(len(df)),
    "delivered_orders": int(len(sales)),
    "total_revenue": float(sales["Net_Amount"].sum()),
    "avg_order_value": float(sales["Net_Amount"].mean()),
    "unique_customers": int(df["Customer_ID"].nunique()),
    "avg_rating": float(sales["Rating"].mean()),
    "cancel_rate_pct": float((df["Order_Status"] == "Cancelled").mean() * 100),
    "return_rate_pct": float((df["Order_Status"] == "Returned").mean() * 100),
    "revenue_2024": float(rev_2024),
    "revenue_2025": float(rev_2025),
    "yoy_growth_pct": float((rev_2025 / rev_2024 - 1) * 100),
}
for k, v in kpi.items():
    print(f"{k:>18}: {rupees(v) if 'revenue' in k or 'value' in k else round(v, 2)}")

# %% [markdown]
# ### 4.2 Monthly revenue trend — is there seasonality?

# %%
monthly = sales.pivot_table(index="Month", columns="Year", values="Net_Amount", aggfunc="sum")
months = pd.date_range("2024-01-01", periods=12, freq="MS").strftime("%b")

fig, ax = plt.subplots(figsize=(9, 4.5))
for yr, color in [(2024, ORANGE), (2025, BLUE)]:
    ax.plot(months, monthly[yr], color=color, linewidth=2, marker="o", markersize=5, label=str(yr))
    ax.annotate(str(yr), (11, monthly[yr].iloc[-1]), xytext=(8, 0), textcoords="offset points",
                color=INK, va="center", fontweight="bold")
peak_m = int(monthly[2025].idxmax())
ax.annotate(f"Festive peak\n{rupees(monthly[2025].max())}", (peak_m - 1, monthly[2025].max()),
            xytext=(-70, -8), textcoords="offset points", color=INK2, fontsize=9,
            arrowprops=dict(arrowstyle="-", color=AXIS))
ax.yaxis.set_major_formatter(mtick.FuncFormatter(rupees))
ax.set_ylim(0)
ax.set_title("Monthly revenue, 2024 vs 2025")
save(fig, "01_monthly_revenue_trend.png")

# %% [markdown]
# ### 4.3 Which product categories earn the most?

# %%
cat = sales.groupby("Category").agg(Revenue=("Net_Amount", "sum"), Orders=("Order_ID", "count"),
                                     Avg_Rating=("Rating", "mean")).sort_values("Revenue")
cat["Share_pct"] = cat["Revenue"] / cat["Revenue"].sum() * 100

fig, ax = plt.subplots(figsize=(8, 4.2))
bars = ax.barh(cat.index, cat["Revenue"], color=BLUE, height=0.62)
for b, s in zip(bars, cat["Share_pct"]):
    ax.text(b.get_width(), b.get_y() + b.get_height() / 2, f"  {rupees(b.get_width())}  ({s:.0f}%)",
            va="center", color=INK, fontsize=9)
ax.xaxis.set_major_formatter(mtick.FuncFormatter(rupees))
ax.grid(axis="y", visible=False)
ax.set_xlim(0, cat["Revenue"].max() * 1.3)
ax.set_title("Revenue by category (delivered orders)")
save(fig, "02_revenue_by_category.png")
cat.round(2)

# %% [markdown]
# ### 4.4 Top 10 products by revenue

# %%
top_products = sales.groupby(["Product", "Category"])["Net_Amount"].sum().nlargest(10).reset_index()[::-1]
fig, ax = plt.subplots(figsize=(8, 4.8))
ax.barh(top_products["Product"] + "  (" + top_products["Category"] + ")", top_products["Net_Amount"],
        color=BLUE, height=0.62)
ax.xaxis.set_major_formatter(mtick.FuncFormatter(rupees))
ax.grid(axis="y", visible=False)
ax.set_title("Top 10 products by revenue")
save(fig, "03_top_10_products.png")

# %% [markdown]
# ### 4.5 Regional performance

# %%
region = sales.groupby("Region").agg(Revenue=("Net_Amount", "sum"), Orders=("Order_ID", "count"),
                                     AOV=("Net_Amount", "mean")).sort_values("Revenue", ascending=False)
fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(region.index, region["Revenue"], color=BLUE, width=0.6)
ax.bar_label(bars, labels=[rupees(v) for v in region["Revenue"]], padding=3, color=INK, fontsize=9)
ax.yaxis.set_major_formatter(mtick.FuncFormatter(rupees))
ax.grid(axis="x", visible=False)
ax.set_title("Revenue by region")
save(fig, "04_revenue_by_region.png")

city = sales.groupby("City")["Net_Amount"].sum().nlargest(5)
print("Top 5 cities:\n", city.map(rupees))
region.round(0)

# %% [markdown]
# ### 4.6 How do customers pay?

# %%
pay = df["Payment_Mode"].value_counts(normalize=True).sort_values() * 100
fig, ax = plt.subplots(figsize=(7, 3.6))
bars = ax.barh(pay.index, pay.values, color=BLUE, height=0.6)
ax.bar_label(bars, labels=[f"{v:.1f}%" for v in pay.values], padding=3, color=INK, fontsize=9)
ax.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
ax.grid(axis="y", visible=False)
ax.set_xlim(0, pay.max() * 1.18)
ax.set_title("Share of orders by payment mode")
save(fig, "05_payment_modes.png")

# Do Cash-on-Delivery orders get cancelled/returned more?
status_by_pay = pd.crosstab(df["Payment_Mode"], df["Order_Status"], normalize="index") * 100
status_by_pay.round(1)

# %% [markdown]
# ### 4.7 Customer demographics — which age group spends the most?

# %%
age = sales.groupby("Age_Group", observed=True).agg(Revenue=("Net_Amount", "sum"),
                                                     Customers=("Customer_ID", "nunique"))
fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(age.index.astype(str), age["Revenue"], color=BLUE, width=0.6)
ax.bar_label(bars, labels=[rupees(v) for v in age["Revenue"]], padding=3, color=INK, fontsize=9)
ax.yaxis.set_major_formatter(mtick.FuncFormatter(rupees))
ax.grid(axis="x", visible=False)
ax.set_xlabel("Age group")
ax.set_title("Revenue by customer age group")
save(fig, "06_revenue_by_age_group.png")
gender = sales.groupby("Gender")["Net_Amount"].sum()
print((gender / gender.sum() * 100).round(1))

# %% [markdown]
# ### 4.8 Does a bigger discount mean happier customers?

# %%
disc = sales.groupby("Discount_Pct").agg(Orders=("Order_ID", "count"), Avg_Rating=("Rating", "mean"),
                                         Avg_Order_Value=("Net_Amount", "mean")).round(2)
corr_disc_rating = sales["Discount_Pct"].corr(sales["Rating"])
print(f"Correlation between discount and rating: {corr_disc_rating:.3f}")
disc

# %% [markdown]
# ## 5. Customer segmentation using RFM analysis
# **RFM** scores each customer on
# - **Recency** – days since their last purchase (lower is better)
# - **Frequency** – number of orders
# - **Monetary** – total money spent
#
# Each is scored 1–4 using quartiles, then customers are grouped into segments.

# %%
snapshot = sales["Order_Date"].max() + pd.Timedelta(days=1)
rfm = sales.groupby("Customer_ID").agg(
    Recency=("Order_Date", lambda d: (snapshot - d.max()).days),
    Frequency=("Order_ID", "count"),
    Monetary=("Net_Amount", "sum"),
)
rfm["R"] = pd.qcut(rfm["Recency"], 4, labels=[4, 3, 2, 1]).astype(int)
rfm["F"] = pd.qcut(rfm["Frequency"].rank(method="first"), 4, labels=[1, 2, 3, 4]).astype(int)
rfm["M"] = pd.qcut(rfm["Monetary"], 4, labels=[1, 2, 3, 4]).astype(int)
rfm["RFM_Score"] = rfm[["R", "F", "M"]].sum(axis=1)

def segment(row):
    if row["RFM_Score"] >= 10: return "Champions"
    if row["RFM_Score"] >= 8:  return "Loyal"
    if row["R"] >= 3:          return "Promising"
    if row["RFM_Score"] >= 5:  return "Needs Attention"
    return "At Risk"

rfm["Segment"] = rfm.apply(segment, axis=1)
order = ["Champions", "Loyal", "Promising", "Needs Attention", "At Risk"]
seg = rfm.groupby("Segment").agg(Customers=("Monetary", "size"), Revenue=("Monetary", "sum"),
                                 Avg_Spend=("Monetary", "mean")).reindex(order)
seg["Customer_pct"] = seg["Customers"] / seg["Customers"].sum() * 100
seg["Revenue_pct"] = seg["Revenue"] / seg["Revenue"].sum() * 100

fig, ax = plt.subplots(figsize=(8.5, 4.2))
x = np.arange(len(order)); w = 0.38
b1 = ax.bar(x - w/2 - 0.01, seg["Customer_pct"], w, color=AXIS, label="% of customers")
b2 = ax.bar(x + w/2 + 0.01, seg["Revenue_pct"], w, color=BLUE, label="% of revenue")
ax.bar_label(b1, labels=[f"{v:.0f}%" for v in seg["Customer_pct"]], padding=2, fontsize=8, color=INK2)
ax.bar_label(b2, labels=[f"{v:.0f}%" for v in seg["Revenue_pct"]], padding=2, fontsize=8, color=INK)
ax.set_xticks(x, order)
ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
ax.grid(axis="x", visible=False)
ax.legend(loc="upper right")
ax.set_title("RFM segments: share of customers vs share of revenue")
save(fig, "07_rfm_segments.png")
rfm.to_csv("data/rfm_customer_segments.csv")
seg.round(1)

# %% [markdown]
# ## 6. Save key results

# %%
results = {
    "kpi": kpi,
    "cleaning": {"raw_rows": raw_rows, "duplicates_removed": duplicates_removed,
                 "clean_rows": int(len(df)), "missing_filled": {k: int(v) for k, v in missing_before.items()}},
    "monthly_peak_2025": {"month": months[peak_m - 1], "revenue": float(monthly[2025].max())},
    "oct_nov_share_pct": float(sales[sales["Month"].isin([10, 11])]["Net_Amount"].sum() / kpi["total_revenue"] * 100),
    "category": cat[["Revenue", "Share_pct", "Orders", "Avg_Rating"]].sort_values("Revenue", ascending=False).round(2).to_dict("index"),
    "top_products": top_products[::-1][["Product", "Net_Amount"]].round(0).values.tolist(),
    "region": region.round(0).to_dict("index"),
    "top_cities": city.round(0).to_dict(),
    "payment_share_pct": pay.sort_values(ascending=False).round(1).to_dict(),
    "status_by_payment_pct": status_by_pay.round(1).to_dict("index"),
    "age_group_revenue": {str(k): float(v) for k, v in age["Revenue"].items()},
    "gender_share_pct": (gender / gender.sum() * 100).round(1).to_dict(),
    "discount_rating_corr": float(corr_disc_rating),
    "rfm_segments": seg.round(1).to_dict("index"),
}
Path("results.json").write_text(json.dumps(results, indent=2, default=float))
print("Saved results.json")

# %% [markdown]
# ## 7. Insights & recommendations
# See the project report for the full write-up. In short:
# 1. **Plan for the festive season** — October is the peak month and Oct–Nov bring ~21% of yearly revenue; stock up and start campaigns in September.
# 2. **Electronics drives revenue** (~44%) even though Fashion gets more orders — protect electronics inventory, especially smartphones.
# 3. **Champions + Loyal customers** are about half the customer base but ~87% of revenue — reward them with a loyalty programme.
# 4. **Win back "At Risk" customers** with targeted coupons and reminder emails.
# 5. **UPI is the top payment mode (~46%)** and COD has the highest cancellation rate — nudge COD users towards prepaid options.
# 6. **Discounts don't raise ratings** (correlation ≈ 0) — use targeted offers instead of blanket discounts.
# 7. **East region lags** — the biggest growth opportunity; test regional offers and faster delivery there.
