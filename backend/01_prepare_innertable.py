"""
01 - Build the inner-joined table.

  1. Load the raw Olist tables.
  2. Keep delivered orders, one payment row per order.
  3. Join into one row per product in an order.
  4. Translate categories to English.
  5. Drop unused columns.
  6. Remove nulls, duplicates and impossible values.

Input:   data/raw/
Output:  data/processed/orders_clean.csv
"""

# %% setup
from pathlib import Path
import pandas as pd

import style

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "backend" / "results" / "01_prepare_innertable"
TABLES = ROOT / "data" / "final" / "tables"
PROCESSED.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)

MISSING_THRESHOLD = 5.0  # under this %, we drop the rows instead of imputing

pd.set_option("display.max_rows", 60)

# %% load the five raw tables
orders = pd.read_csv(RAW / "olist_orders_dataset.csv")
items = pd.read_csv(RAW / "olist_order_items_dataset.csv")
products = pd.read_csv(RAW / "olist_products_dataset.csv")
customers = pd.read_csv(RAW / "olist_customers_dataset.csv")
payments = pd.read_csv(RAW / "olist_order_payments_dataset.csv")
translation = pd.read_csv(RAW / "product_category_name_translation.csv",
                          encoding="utf-8-sig")

print("orders      ", orders.shape)
print("order_items ", items.shape)
print("products    ", products.shape)
print("customers   ", customers.shape)
print("payments    ", payments.shape)
print("translation ", translation.shape)

# %% keep only delivered orders
# other statuses have incomplete delivery dates
print(orders.order_status.value_counts())
orders = orders[orders.order_status == "delivered"]
print("\ndelivered orders:", len(orders))

# conclusion: we keep only delivered orders.

# %% collapse payments to one row per order
# one row per payment method would duplicate rows in the join
print("max payment rows for one order:", payments.groupby("order_id").size().max())

payments_by_order = payments.groupby("order_id").agg(
    payment_value=("payment_value", "sum"),
    payment_installments=("payment_installments", "max"),
    payment_type=("payment_type", lambda s: s.mode().iat[0]),
    n_payments=("payment_sequential", "count"),
).reset_index()

print("payments collapsed:", payments.shape, "->", payments_by_order.shape)

# conclusion: one order had up to 29 payment rows, now collapsed to one.

# %% inner joins
# one row per product in a delivered order
df = orders.merge(items, on="order_id", how="inner")
print("+ order_items ", df.shape)

df = df.merge(products, on="product_id", how="inner")
print("+ products    ", df.shape)

df = df.merge(customers, on="customer_id", how="inner")
print("+ customers   ", df.shape)

df = df.merge(payments_by_order, on="order_id", how="inner")
print("+ payments    ", df.shape)

# %% translate the product categories
# add the two missing translations by hand
extra = pd.DataFrame([
    ("pc_gamer", "pc_gamer"),
    ("portateis_cozinha_e_preparadores_de_alimentos", "kitchen_food_preparers"),
], columns=translation.columns)
translation = pd.concat([translation, extra], ignore_index=True)

df = df.merge(translation, on="product_category_name", how="left")
print("untranslated:", df.product_category_name_english.isna().sum())

# conclusion: every category now has an English name.

df["product_category_name"] = df.product_category_name_english
df = df.drop(columns="product_category_name_english")

# %% shape and data types
print("merged table:", df.shape)
print(df.dtypes)

# %% variable types
id_cols = ["order_id", "order_item_id", "product_id", "seller_id",
           "customer_id", "customer_unique_id"]

date_cols = ["order_purchase_timestamp", "order_approved_at",
             "order_delivered_carrier_date", "order_delivered_customer_date",
             "order_estimated_delivery_date", "shipping_limit_date"]

numeric_cols = ["price", "freight_value", "payment_value", "payment_installments",
                "n_payments", "product_weight_g", "product_length_cm",
                "product_height_cm", "product_width_cm", "product_photos_qty",
                "product_name_lenght", "product_description_lenght",
                "customer_zip_code_prefix"]


categorical_cols = ["order_status", "product_category_name",
                    "customer_city", "customer_state", "payment_type"]

print("ids         ", len(id_cols), id_cols)
print("dates       ", len(date_cols), date_cols)
print("numeric     ", len(numeric_cols), numeric_cols)
print("categorical ", len(categorical_cols), categorical_cols)

df[date_cols] = df[date_cols].apply(pd.to_datetime)

# %% drop the columns we will not use
# customer_id is a copy of order_id, order_status has one value,
# and the rest are not used in the study
print("customer_id unique:", df.customer_id.nunique())
print("order_id unique:   ", df.order_id.nunique())
print("order_status:      ", df.order_status.unique())

drop_cols = ["customer_id", "order_status", "seller_id",
             "customer_zip_code_prefix", "customer_city", "product_photos_qty",
             "n_payments", "product_name_lenght"]

df = df.drop(columns=drop_cols)
id_cols = [c for c in id_cols if c not in drop_cols]
numeric_cols = [c for c in numeric_cols if c not in drop_cols]
categorical_cols = [c for c in categorical_cols if c not in drop_cols]

print("\ndropped", len(drop_cols), "columns ->", df.shape)

# conclusion: customer_id is new on every order, so the real customer key
# is customer_unique_id.

# %% cleaning log
steps = [("after the four joins", len(df))]

# %% missing values
# counted after the joins
missing = pd.DataFrame({
    "n_missing": df.isna().sum(),
    "pct_missing": df.isna().sum() / len(df) * 100,
})
missing = missing[missing.n_missing > 0].sort_values("pct_missing", ascending=False)
print(missing)

print("\nworst column:", round(missing.pct_missing.max(), 2),
      "% vs threshold", MISSING_THRESHOLD, "%")

# conclusion: every column is far below 5% missing, so we drop those rows.

df = df.dropna()
steps.append(("rows with any null dropped", len(df)))
print("after dropna:", df.shape)

# %% duplicates and range checks
print("duplicate rows:", df.duplicated().sum())
df = df.drop_duplicates()
steps.append(("duplicate rows removed", len(df)))

# 0 instalments means a single payment
print("payment_installments == 0:", (df.payment_installments == 0).sum())
df.loc[df.payment_installments == 0, "payment_installments"] = 1

print("price <= 0:           ", (df.price <= 0).sum())
print("freight_value < 0:    ", (df.freight_value < 0).sum())
print("product_weight_g <= 0:", (df.product_weight_g <= 0).sum())

# remove impossible values (data-entry errors)
df = df[(df.price > 0) & (df.freight_value >= 0) & (df.product_weight_g > 0)]
df = df.reset_index(drop=True)
steps.append(("impossible values removed", len(df)))
print("after range checks:", df.shape)

# %% save
df.to_csv(PROCESSED / "orders_clean.csv", index=False, float_format="%.2f")
missing.to_csv(RESULTS / "missing_report.csv")

cleaning = pd.DataFrame(steps, columns=["step", "n_rows"])
cleaning["n_removed"] = -cleaning.n_rows.diff().fillna(0).astype(int)
cleaning["pct_removed"] = cleaning.n_removed / cleaning.n_rows.iloc[0] * 100
print(cleaning)
cleaning.to_csv(RESULTS / "cleaning_log.csv", index=False)

# conclusion: 110,194 rows after the joins, 1,561 lost to nulls (1.42%)
# and 8 to impossible values, leaving 108,625.

# %% tables for the dashboard
cleaning.to_csv(TABLES / "cleaning.csv", index=False, float_format="%.4f")
missing.rename_axis("column").reset_index().to_csv(
    TABLES / "missing.csv", index=False, float_format="%.4f")

# %% the initial dataset we start working with
print(df)
print()
print(df.columns)
print()
print(df.shape)
print()
print(df.describe().T)
