"""
03 - Feature engineering: the label and the two views.

What this notebook does:
  1. Builds high_value, the class the LDA and the KNN separate.
  2. Writes the order view, one row per product inside a delivered order.
  3. Aggregates it into the customer view, one row per unique customer.
  4. Checks that the two views reconcile.
  5. Writes the column dictionary of both.

Input:   data/processed/orders_clean.csv
Output:  data/final/orders.csv and data/final/customers.csv
Tables:  backend/results/03_feature_engineering/ and data/final/tables/

"""

# %% setup
from pathlib import Path

import numpy as np
import pandas as pd

import style  # settings

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
FINAL = ROOT / "data" / "final"
RESULTS = ROOT / "backend" / "results" / "03_feature_engineering"
TABLES = FINAL / "tables"
FINAL.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)

DATES = ["order_purchase_timestamp", "order_approved_at",
         "order_delivered_carrier_date", "order_delivered_customer_date",
         "order_estimated_delivery_date", "shipping_limit_date"]

# %% load
df = pd.read_csv(PROCESSED / "orders_clean.csv", parse_dates=DATES)
print(df.shape)

# %% 1.1 the classification label
median_payment = df.payment_value.median()
df["high_value"] = (df.payment_value > median_payment).astype(int)

print("median payment_value:", round(median_payment, 2))
print("\nat product-line level:")
print(df.high_value.value_counts(normalize=True).mul(100).round(2))

by_order_label = df.groupby("order_id").high_value.first()
print("\nat order level:")
print(by_order_label.value_counts(normalize=True).mul(100).round(2))

# conclusion: the median is 114.26 and splits the product lines exactly 50/50.
# At order level, which is the unit the label really describes, it is
# 54.15 / 45.85. That second number is the base rate a classifier has to beat.

# %% 1.2 the order view
orders = df.copy()
orders.to_csv(FINAL / "orders.csv", index=False, float_format="%.2f")
print(orders.shape)
print(orders.columns.tolist())

# conclusion: 108,625 rows and 23 columns. One row is one product inside a
# delivered order, so payment_value is the order total repeated on each line.

# %% 2.1 the two delivery variables
df["delivery_days"] = (df.order_delivered_customer_date
                       - df.order_purchase_timestamp).dt.total_seconds() / 86400
df["delay_days"] = (df.order_delivered_customer_date
                    - df.order_estimated_delivery_date).dt.total_seconds() / 86400

print(df[["delivery_days", "delay_days"]].describe().T)

# %% 2.2 one row per order, for what the order has and the product does not
# payment, instalments and the two delivery variables describe the whole order,
# so they are taken once per order before being averaged per customer.
by_order = df.groupby("order_id").agg(
    customer_unique_id=("customer_unique_id", "first"),
    payment=("payment_value", "first"),
    installments=("payment_installments", "first"),
    delivery_days=("delivery_days", "first"),
    delay_days=("delay_days", "first"),
).reset_index()

print(by_order.shape)
print(by_order[["delivery_days", "delay_days"]].describe().T)

# conclusion: 95,116 delivered orders. Olist takes 12.09 days on average and
# arrives 11.17 days before the date it promised, so delay_days is almost
# always negative. The estimate is deliberately conservative.

# %% 2.3 the customer view
LAST_DAY = df.order_purchase_timestamp.max()
print("last day in the dataset:", LAST_DAY.date())

g = df.groupby("customer_unique_id")          # product lines
o = by_order.groupby("customer_unique_id")    # whole orders
orders_per_customer = g.order_id.nunique()

customers = pd.DataFrame({
    "Recency": (LAST_DAY - g.order_purchase_timestamp.max()).dt.days,
    "Frequency": orders_per_customer,
    "Monetary": o.payment.sum(),
    "AvgItems": g.size() / orders_per_customer,
    "AvgPrice": g.price.mean(),
    "AvgFreight": g.freight_value.mean(),
    "AvgWeight": g.product_weight_g.mean(),
    "AvgInstallments": o.installments.mean(),
    "UniqueCategories": g.product_category_name.nunique(),
    "AvgDeliveryDays": o.delivery_days.mean(),
    "AvgDelayDays": o.delay_days.mean(),
}).rename_axis("customer_unique_id").reset_index()

customers.to_csv(FINAL / "customers.csv", index=False, float_format="%.2f")
print(customers.shape)
print(customers.describe().T[["mean", "50%", "std", "min", "max"]])

# conclusion: 92,069 unique customers. Recency is counted from the last day in
# the data, 2018-08-29, and not from today: the data ends in 2018, so counting
# from the current date would add the same offset to everyone.

# %% 2.4 the two views reconcile
print("total by orders   :", round(by_order.payment.sum(), 2))
print("total by customers:", round(customers.Monetary.sum(), 2))

# conclusion: both give 15,223,941.89 reais, so the aggregation does not double
# count. Summing payment_value over the order view instead would inflate it by
# about 10%, the share of orders with more than one product.

# %% 2.5 the variables that barely vary
for col in ["Frequency", "AvgItems", "UniqueCategories"]:
    share = (customers[col] == 1).mean() * 100
    print(f"{col:17s} equal to 1: {share:5.2f}%")

print("\nRecency against the rest:")
print(customers.corr(numeric_only=True).Recency.drop("Recency").round(2))

# conclusion: 97.02% of customers bought once, 89.85% bought a single item and
# 97.65% a single category, so those three carry almost no information. Recency
# does vary but correlates at most 0.14 with anything, so it is independent of
# the rest. Both groups stay out of the PCA, for different reasons.

# %% 3.1 the column dictionary
MEANING = {
    "order_id": "identifier of the order",
    "order_purchase_timestamp": "when the customer placed the order",
    "order_approved_at": "when the payment was approved",
    "order_delivered_carrier_date": "when the seller handed it to the carrier",
    "order_delivered_customer_date": "when the customer received it",
    "order_estimated_delivery_date": "the delivery date Olist promised",
    "order_item_id": "line number of this product within the order",
    "product_id": "identifier of the product",
    "shipping_limit_date": "the seller's deadline to hand the parcel over",
    "price": "price of this product, in reais",
    "freight_value": "shipping paid for this product, in reais",
    "product_category_name": "product category, translated to English",
    "product_description_lenght": "characters in the product description",
    "product_weight_g": "product weight, in grams",
    "product_length_cm": "product length, in cm",
    "product_height_cm": "product height, in cm",
    "product_width_cm": "product width, in cm",
    "customer_unique_id": "identifier of the customer across orders",
    "customer_state": "Brazilian state of the customer",
    "payment_value": "total paid for the WHOLE order, repeated on every line",
    "payment_installments": "instalments the payment was split into",
    "payment_type": "payment method",
    "high_value": "1 if the order went over the 114.26 median",
    "Recency": "days since the last purchase, from 2018-08-29",
    "Frequency": "distinct orders placed",
    "Monetary": "total spent, in reais",
    "AvgItems": "average products per order",
    "AvgPrice": "average price of the products bought",
    "AvgFreight": "average shipping paid per product",
    "AvgWeight": "average product weight, in grams",
    "AvgInstallments": "average number of instalments",
    "UniqueCategories": "distinct product categories bought",
    "AvgDeliveryDays": "average days from purchase to delivery",
    "AvgDelayDays": "days against the promised date; NEGATIVE is early",
}

CATEGORICAL = {"product_category_name", "customer_state", "payment_type", "high_value"}
IDENTIFIER = {"order_id", "order_item_id", "product_id", "customer_unique_id"}


def role_of(column, dtype):
    if column in IDENTIFIER:
        return "identifier"
    if column in CATEGORICAL:
        return "categorical"
    if column in DATES:
        return "date"
    return "numeric"


rows = []
for name, table in [("orders", orders), ("customers", customers)]:
    for column in table.columns:
        rows.append({"table": name, "column": column,
                     "dtype": str(table[column].dtype),
                     "role": role_of(column, table[column].dtype),
                     "description": MEANING[column]})

columns = pd.DataFrame(rows)
print(columns.role.value_counts())

# conclusion: 35 columns across the two views. The brief asks for this
# dictionary rather than a five-row preview of the data.

# %% tables for the dashboard
columns.to_csv(TABLES / "columns.csv", index=False)

final_tables = pd.DataFrame([
    {"file": "orders.csv", "one row is": "one product within a delivered order",
     "n_rows": len(orders), "n_cols": orders.shape[1]},
    {"file": "customers.csv", "one row is": "one unique customer",
     "n_rows": len(customers), "n_cols": customers.shape[1]},
])
final_tables.to_csv(RESULTS / "final_tables.csv", index=False)
print(final_tables)
