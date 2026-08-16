"""
Prepares the Olist dataset for repeat-purchase prediction.

IMPORTANT FRAMING NOTE (read this first): Olist is a marketplace, not a
subscription service, and 96.9% of customers in this dataset placed
exactly one order. A naive "predict churn" label would be almost
meaningless here -- a model could predict "everyone churns" and look
~97% accurate while learning nothing real. So instead of traditional
churn, this predicts: given a customer's FIRST-order experience, will
they come back for a second order? This is the honest, well-posed
version of "churn" that this data actually supports.

Feature leakage discipline: every feature comes from the customer's
FIRST order only. We deliberately do NOT use anything from a 2nd+
order, since that would leak the very thing we're trying to predict.
"""

import pandas as pd
import numpy as np


def load_and_merge(data_dir="data"):
    orders = pd.read_csv(f"{data_dir}/olist_orders_dataset.csv", parse_dates=[
        "order_purchase_timestamp", "order_approved_at",
        "order_delivered_carrier_date", "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ])
    customers = pd.read_csv(f"{data_dir}/olist_customers_dataset.csv")
    items = pd.read_csv(f"{data_dir}/olist_order_items_dataset.csv")
    payments = pd.read_csv(f"{data_dir}/olist_order_payments_dataset.csv")
    reviews = pd.read_csv(f"{data_dir}/olist_order_reviews_dataset.csv")
    products = pd.read_csv(f"{data_dir}/olist_products_dataset.csv")
    category_translation = pd.read_csv(f"{data_dir}/product_category_name_translation.csv")

    return orders, customers, items, payments, reviews, products, category_translation


def build_repeat_purchase_dataset(data_dir="data"):
    orders, customers, items, payments, reviews, products, category_translation = load_and_merge(data_dir)

    # Only look at delivered orders -- an order that was cancelled or is
    # still in transit doesn't represent a completed customer experience
    # we can fairly judge.
    orders = orders[orders["order_status"] == "delivered"].copy()

    orders = orders.merge(customers[["customer_id", "customer_unique_id", "customer_state"]], on="customer_id")

    # Identify each customer's FIRST order by purchase timestamp.
    orders = orders.sort_values("order_purchase_timestamp")
    orders["order_rank"] = orders.groupby("customer_unique_id").cumcount() + 1
    first_orders = orders[orders["order_rank"] == 1].copy()

    # The label: did this customer place a 2nd+ order at ANY point after
    # their first? (Using ALL orders, including non-delivered ones, for
    # the label itself is fine since we just need to know if they tried
    # to order again -- the leakage concern is about FEATURES, not the label.)
    all_orders_raw = pd.read_csv(f"{data_dir}/olist_orders_dataset.csv")
    all_orders_raw = all_orders_raw.merge(customers[["customer_id", "customer_unique_id"]], on="customer_id")
    order_counts = all_orders_raw.groupby("customer_unique_id").size()
    first_orders["is_repeat_customer"] = first_orders["customer_unique_id"].map(
        lambda cid: 1 if order_counts.get(cid, 0) >= 2 else 0
    )

    # --- Features, all derived from the first order only ---

    # Delivery experience
    first_orders["delivery_days"] = (
        first_orders["order_delivered_customer_date"] - first_orders["order_purchase_timestamp"]
    ).dt.days
    first_orders["delivery_delay_vs_estimate"] = (
        first_orders["order_delivered_customer_date"] - first_orders["order_estimated_delivery_date"]
    ).dt.days  # positive = delivered late, negative = delivered early

    # Order value + item count (from order_items)
    item_agg = items.groupby("order_id").agg(
        item_count=("order_item_id", "count"),
        total_price=("price", "sum"),
        total_freight=("freight_value", "sum"),
    ).reset_index()
    first_orders = first_orders.merge(item_agg, on="order_id", how="left")

    # Payment info
    payment_agg = payments.groupby("order_id").agg(
        payment_installments=("payment_installments", "max"),
        payment_value=("payment_value", "sum"),
    ).reset_index()
    # Most common payment type per order
    payment_type_mode = payments.groupby("order_id")["payment_type"].agg(
        lambda x: x.mode().iloc[0] if not x.mode().empty else "unknown"
    ).reset_index().rename(columns={"payment_type": "payment_type"})
    first_orders = first_orders.merge(payment_agg, on="order_id", how="left")
    first_orders = first_orders.merge(payment_type_mode, on="order_id", how="left")

    # Review score -- a customer's stated satisfaction with their first
    # order is one of the strongest plausible predictors of return
    # likelihood.
    review_agg = reviews.groupby("order_id")["review_score"].mean().reset_index()
    first_orders = first_orders.merge(review_agg, on="order_id", how="left")

    # Product category of the first item in the order (a proxy for what
    # kind of shopper this is -- e.g. electronics vs household goods).
    item_with_product = items.merge(products[["product_id", "product_category_name"]], on="product_id", how="left")
    item_with_product = item_with_product.merge(category_translation, on="product_category_name", how="left")
    first_category = item_with_product.sort_values("order_item_id").groupby("order_id")[
        "product_category_name_english"
    ].first().reset_index()
    first_orders = first_orders.merge(first_category, on="order_id", how="left")

    feature_cols = [
        "customer_unique_id", "customer_state", "delivery_days", "delivery_delay_vs_estimate",
        "item_count", "total_price", "total_freight", "payment_installments", "payment_value",
        "payment_type", "review_score", "product_category_name_english", "is_repeat_customer",
    ]
    dataset = first_orders[feature_cols].copy()

    # Basic cleanup: a small number of rows will have missing review
    # scores or categories -- fill with reasonable defaults rather than
    # dropping rows we don't have to.
    dataset["review_score"] = dataset["review_score"].fillna(dataset["review_score"].median())
    dataset["product_category_name_english"] = dataset["product_category_name_english"].fillna("unknown")
    dataset["payment_type"] = dataset["payment_type"].fillna("unknown")
    # A handful of orders (verified: 1 row) are missing payment info,
    # likely a data quality gap in the source rather than something
    # meaningful -- drop rather than impute financial figures.
    dataset = dataset.dropna(subset=["delivery_days", "total_price", "payment_installments", "payment_value"])

    return dataset


if __name__ == "__main__":
    dataset = build_repeat_purchase_dataset()
    print(f"Dataset shape: {dataset.shape}")
    print(f"Repeat customer rate: {dataset['is_repeat_customer'].mean():.2%}")
    print()
    print(dataset.head())
    print()
    print(dataset.describe())

    dataset.to_csv("data/repeat_purchase_dataset.csv", index=False)
    print("\nSaved -> data/repeat_purchase_dataset.csv")
