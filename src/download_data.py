"""
Downloads the raw Olist dataset CSVs needed by prepare_data.py.

The raw CSVs (~70MB total) aren't committed to this repo to keep it
lean -- run this once after cloning to fetch them.

Source: a public mirror of the real Kaggle Olist dataset
(https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), verified
in development to match the real dataset's row counts (99,441 orders).
"""

import urllib.request
from pathlib import Path

BASE_URL = "https://raw.githubusercontent.com/Ganesh7699/Brazilian-E-Commerce-OList/main"
FILES = [
    "olist_customers_dataset.csv",
    "olist_orders_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_order_payments_dataset.csv",
    "olist_order_reviews_dataset.csv",
    "olist_products_dataset.csv",
    "product_category_name_translation.csv",
]

if __name__ == "__main__":
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)

    for filename in FILES:
        dest = data_dir / filename
        if dest.exists():
            print(f"Already have {filename}, skipping.")
            continue
        print(f"Downloading {filename}...")
        urllib.request.urlretrieve(f"{BASE_URL}/{filename}", dest)
        print(f"  -> {dest.stat().st_size:,} bytes")

    print("\nDone. Now run: python src/prepare_data.py")
