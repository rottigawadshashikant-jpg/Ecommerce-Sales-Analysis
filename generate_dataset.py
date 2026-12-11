"""
generate_dataset.py
Creates a realistic (synthetic) Indian e-commerce sales dataset for the project.
Some messiness (missing values, duplicates, inconsistent text) is added on purpose
so the Data Cleaning step has real work to do.

Run:  python generate_dataset.py   ->  data/ecommerce_sales_raw.csv
"""
import numpy as np
import pandas as pd
from pathlib import Path

rng = np.random.default_rng(42)
N_ORDERS = 6000
N_CUSTOMERS = 1500

# Each product has its own realistic price range (₹ min, ₹ max)
categories = {
    "Electronics":    {"Smartphone": (7999, 34999), "Earbuds": (799, 3999), "Smartwatch": (1499, 7999),
                       "Power Bank": (699, 2499), "Bluetooth Speaker": (999, 5999)},
    "Fashion":        {"T-Shirt": (299, 999), "Jeans": (799, 2999), "Kurta": (499, 2499),
                       "Sneakers": (1299, 5999), "Saree": (999, 7999)},
    "Home & Kitchen": {"Mixer Grinder": (1999, 6999), "Pressure Cooker": (999, 3499), "Bedsheet": (399, 1999),
                       "Water Bottle": (199, 899), "Dinner Set": (999, 4999)},
    "Books":          {"Novel": (149, 599), "Exam Guide": (299, 899), "Self-Help Book": (199, 699),
                       "Comics": (99, 499), "Programming Book": (399, 1499)},
    "Beauty":         {"Face Wash": (99, 399), "Perfume": (499, 2999), "Lipstick": (199, 999),
                       "Hair Oil": (99, 449), "Sunscreen": (199, 799)},
    "Sports":         {"Cricket Bat": (799, 5999), "Yoga Mat": (399, 1499), "Football": (399, 1999),
                       "Dumbbells": (699, 3499), "Cycle": (5999, 18999)},
}
# Cheaper items sell more often than expensive ones
product_weights = {"Smartphone": 0.12, "Earbuds": 0.32, "Smartwatch": 0.18, "Power Bank": 0.22,
                   "Bluetooth Speaker": 0.16, "Cycle": 0.08, "Cricket Bat": 0.24, "Yoga Mat": 0.26,
                   "Football": 0.22, "Dumbbells": 0.20}
cat_weights = [0.24, 0.26, 0.18, 0.10, 0.12, 0.10]

regions = {
    "North": ["Delhi", "Lucknow", "Jaipur", "Chandigarh"],
    "South": ["Bengaluru", "Chennai", "Hyderabad", "Kochi"],
    "East":  ["Kolkata", "Bhubaneswar", "Patna", "Guwahati"],
    "West":  ["Mumbai", "Pune", "Ahmedabad", "Surat"],
}
region_weights = [0.26, 0.30, 0.16, 0.28]
payments = ["UPI", "Credit Card", "Debit Card", "Cash on Delivery", "Net Banking"]
pay_weights = [0.46, 0.17, 0.12, 0.19, 0.06]

# Customers
cust_ids = [f"C{10000 + i}" for i in range(N_CUSTOMERS)]
cust_region = rng.choice(list(regions), size=N_CUSTOMERS, p=region_weights)
cust_city = [rng.choice(regions[r]) for r in cust_region]
cust_gender = rng.choice(["Male", "Female"], size=N_CUSTOMERS, p=[0.55, 0.45])
cust_age = np.clip(rng.normal(30, 8, N_CUSTOMERS).round(), 18, 65).astype(int)
# Some customers buy far more often than others (realistic skew)
cust_activity = rng.pareto(1.5, N_CUSTOMERS) + 1
cust_p = cust_activity / cust_activity.sum()

# Dates: Jan 2024 - Dec 2025, with festive-season (Oct-Nov) and sale-month boosts
days = pd.date_range("2024-01-01", "2025-12-31", freq="D")
month_boost = {1: 0.9, 2: 0.85, 3: 0.95, 4: 0.9, 5: 0.95, 6: 1.0,
               7: 1.1, 8: 1.05, 9: 1.15, 10: 1.6, 11: 1.45, 12: 1.2}
day_w = np.array([month_boost[d.month] * (1.15 if d.year == 2025 else 1.0) for d in days])
day_w /= day_w.sum()

rows = []
for i in range(N_ORDERS):
    c = rng.choice(N_CUSTOMERS, p=cust_p)
    cat = rng.choice(list(categories), p=cat_weights)
    products = list(categories[cat])
    w = np.array([product_weights.get(p, 1 / len(products)) for p in products])
    product = rng.choice(products, p=w / w.sum())
    lo, hi = categories[cat][product]
    # log-uniform price inside the product's range
    price = float(np.exp(rng.uniform(np.log(lo), np.log(hi))).round(0))
    qty = int(rng.choice([1, 1, 1, 1, 2, 2, 3, 4]))
    discount = float(rng.choice([0, 0, 5, 10, 10, 15, 20, 25, 30]))
    date = days[rng.choice(len(days), p=day_w)]
    if date.month in (10, 11):            # festive sale = deeper discounts
        discount = min(discount + 10, 50)
    pay = rng.choice(payments, p=pay_weights)
    status = rng.choice(["Delivered", "Cancelled", "Returned"], p=[0.86, 0.08, 0.06])
    rating = int(rng.choice([1, 2, 3, 4, 5], p=[0.05, 0.07, 0.18, 0.38, 0.32])) if status == "Delivered" else np.nan
    rows.append({
        "Order_ID": f"ORD{100000 + i}",
        "Order_Date": date.strftime("%Y-%m-%d"),
        "Customer_ID": cust_ids[c],
        "Gender": cust_gender[c],
        "Age": int(cust_age[c]),
        "City": cust_city[c],
        "Region": cust_region[c],
        "Category": cat,
        "Product": product,
        "Unit_Price": price,
        "Quantity": qty,
        "Discount_Pct": discount,
        "Payment_Mode": pay,
        "Order_Status": status,
        "Rating": rating,
    })

df = pd.DataFrame(rows)

# ---- Intentional messiness for the cleaning step ----
# 1) Missing values
for col, frac in [("Age", 0.02), ("Payment_Mode", 0.015), ("City", 0.01)]:
    idx = rng.choice(df.index, size=int(len(df) * frac), replace=False)
    df.loc[idx, col] = np.nan
# 2) Inconsistent text (case / spaces)
idx = rng.choice(df.index, size=120, replace=False)
df.loc[idx, "Category"] = df.loc[idx, "Category"].str.upper()
idx = rng.choice(df.index, size=80, replace=False)
df.loc[idx, "Payment_Mode"] = df.loc[idx, "Payment_Mode"].astype("string").str.lower() + " "
# 3) Duplicate rows
dups = df.sample(45, random_state=1)
df = pd.concat([df, dups]).sample(frac=1, random_state=7).reset_index(drop=True)

Path("data").mkdir(exist_ok=True)
df.to_csv("data/ecommerce_sales_raw.csv", index=False)
print("Saved data/ecommerce_sales_raw.csv with", len(df), "rows and", df.shape[1], "columns")
