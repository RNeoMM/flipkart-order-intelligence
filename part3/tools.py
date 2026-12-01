
from pathlib import Path
from functools import lru_cache
import json
import math

import joblib
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

RISK_MODEL_PATH = (
    ROOT / "part1/models/return_risk_model.pkl"
)

RISK_METADATA_PATH = (
    ROOT / "part1/models/return_risk_metadata.json"
)

ECOMMERCE_MODEL_PATH = (
    ROOT / "part2/ecommerce/models/ecommerce_classifier.pt"
)

FASHION_MODEL_PATH = (
    ROOT / "part2/models/product_classifier.pt"
)

REQUIRED_FEATURES = [
    "price_inr",
    "discount_pct",
    "customer_tenure_days",
    "num_previous_orders",
    "num_previous_returns",
    "delivery_distance_km",
    "delivery_days",
    "is_weekend_order",
    "product_category",
    "payment_method",
]

NUMERIC_FEATURES = [
    "price_inr",
    "discount_pct",
    "customer_tenure_days",
    "num_previous_orders",
    "num_previous_returns",
    "delivery_distance_km",
    "delivery_days",
    "is_weekend_order",
]

VALID_CATEGORIES = {
    "Apparel",
    "Electronics",
    "Home",
    "Footwear",
    "Beauty",
}

VALID_PAYMENT_METHODS = {
    "COD",
    "Prepaid_Card",
    "Prepaid_UPI",
    "Wallet",
}


@lru_cache(maxsize=1)
def load_risk_model(path, modified_time):
    return joblib.load(path)


def validate_order_features(order_features):

    if not isinstance(order_features, dict):
        raise ValueError(
            "Order features must be a dictionary."
        )

    missing = [
        feature
        for feature in REQUIRED_FEATURES
        if feature not in order_features
        or order_features[feature] is None
    ]

    if missing:
        raise ValueError(
            "Missing order features: "
            + ", ".join(missing)
        )

    features = {
        key: order_features[key]
        for key in REQUIRED_FEATURES
    }

    for feature in NUMERIC_FEATURES:

        try:
            value = float(features[feature])
        except (ValueError, TypeError):
            raise ValueError(
                f"{feature} must be numeric."
            )

        if not math.isfinite(value) or value < 0:
            raise ValueError(
                f"{feature} must be finite and non-negative."
            )

        features[feature] = value

    if features["price_inr"] <= 0:
        raise ValueError(
            "Product price must be greater than zero."
        )

    if not 0 <= features["discount_pct"] <= 100:
        raise ValueError(
            "Discount must be between 0 and 100."
        )

    for key in [
        "num_previous_orders",
        "num_previous_returns",
    ]:
        if not features[key].is_integer():
            raise ValueError(
                f"{key} must be a whole number."
            )

        features[key] = int(features[key])

    if (
        features["num_previous_returns"]
        > features["num_previous_orders"]
    ):
        raise ValueError(
            "Previous returns cannot exceed previous orders."
        )

    if features["is_weekend_order"] not in (0, 1):
        raise ValueError(
            "Weekend order must be 0 or 1."
        )

    if features["product_category"] not in VALID_CATEGORIES:
        raise ValueError(
            "Unsupported return-risk product category."
        )

    if features["payment_method"] not in VALID_PAYMENT_METHODS:
        raise ValueError(
            "Unsupported payment method."
        )

    rating = order_features.get("rating_given")

    if rating is None:
        features["rating_given"] = float("nan")

    else:
        try:
            rating = float(rating)
        except (ValueError, TypeError):
            raise ValueError(
                "Rating must be numeric."
            )

        if math.isnan(rating) or rating == 0:
            features["rating_given"] = float("nan")

        elif not 1 <= rating <= 5:
            raise ValueError(
                "Rating must be between 1 and 5."
            )

        else:
            features["rating_given"] = rating

    return features


def check_return_risk(order_features: dict) -> dict:

    features = validate_order_features(
        order_features
    )

    model = load_risk_model(
        str(RISK_MODEL_PATH),
        RISK_MODEL_PATH.stat().st_mtime_ns,
    )

    metadata = json.loads(
        RISK_METADATA_PATH.read_text()
    )

    threshold = float(metadata["t_star_rf"])
    high_cut = threshold + 0.15

    data = pd.DataFrame([features])

    probability = float(
        model.predict_proba(data)[0, 1]
    )

    if probability < threshold:
        bucket = "Low"

    elif probability >= high_cut:
        bucket = "High"

    else:
        bucket = "Medium"

    return {
        "return_probability": probability,
        "risk_bucket": bucket,
        "t_star_rf": threshold,
        "medium_cut": threshold,
        "high_cut": high_cut,
        "model": "Random Forest",
    }


def validate_image_path(image_path):

    if not image_path:
        raise ValueError(
            "Please upload a product image."
        )

    path = Path(image_path)

    if not path.is_file():
        raise FileNotFoundError(
            "Product image not found."
        )

    return str(path.resolve())


def classify_product_image(image_path: str) -> dict:

    from part2.ecommerce.inference import (
        classify_product_image as predict
    )

    path = validate_image_path(image_path)

    result = predict(
        path,
        str(ECOMMERCE_MODEL_PATH),
    )

    result["model"] = "E-commerce ResNet-18"

    return result


def classify_fashion_image(image_path: str) -> dict:

    from part2.inference import (
        classify_product_image as predict
    )

    path = validate_image_path(image_path)

    result = predict(
        path,
        str(FASHION_MODEL_PATH),
    )

    result["model"] = "Fashion ResNet-18"

    return result