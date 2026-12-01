
import numpy as np


NEW_FEATURES = [
    "previous_return_ratio",
    "effective_price",
    "is_new_customer",
    "delivery_delay",
    "is_fit_sensitive",
]


def engineer_features(df):
    df = df.copy()

    df["previous_return_ratio"] = np.where(
        df["num_previous_orders"] > 0,
        df["num_previous_returns"]
        / df["num_previous_orders"].clip(lower=1),
        0,
    )

    df["effective_price"] = (
        df["price_inr"]
        * (1 - df["discount_pct"] / 100)
    )

    df["is_new_customer"] = (
        df["customer_tenure_days"] < 30
    ).astype(int)

    df["delivery_delay"] = (
        df["delivery_days"] - 4.5
    ).clip(lower=0)

    df["is_fit_sensitive"] = (
        df["product_category"]
        .isin(["Apparel", "Footwear"])
        .astype(int)
    )

    return df
