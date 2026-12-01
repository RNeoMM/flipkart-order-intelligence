
from pathlib import Path
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
import shap


ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    ROOT / "part1" / "models" / "return_risk_model.pkl"
)


FEATURE_LABELS = {
    "price_inr": "Product price",
    "discount_pct": "Discount",
    "customer_tenure_days": "Customer tenure",
    "num_previous_orders": "Previous orders",
    "num_previous_returns": "Previous returns",
    "delivery_distance_km": "Delivery distance",
    "delivery_days": "Delivery duration",
    "is_weekend_order": "Weekend order",
    "rating_given": "Customer rating",
    "previous_return_ratio": "Previous return ratio",
    "effective_price": "Effective price",
    "is_new_customer": "New customer",
    "delivery_delay": "Delivery delay",
    "is_fit_sensitive": "Fit-sensitive product",
    "payment_method": "Payment method",
    "product_category": "Product category",
}


@lru_cache(maxsize=1)
def load_explainer(model_path, modified_time):

    pipeline = joblib.load(model_path)

    model = pipeline.named_steps["model"]

    explainer = shap.TreeExplainer(
        model,
        feature_perturbation="tree_path_dependent",
    )

    return pipeline, explainer


def get_direction(value):

    if value > 0:
        return "raises_risk"

    if value < 0:
        return "lowers_risk"

    return "neutral"


def group_feature(feature):

    name = feature.split("__", 1)[-1]

    if name.startswith("payment_method_"):
        return "payment_method"

    if name.startswith("product_category_"):
        return "product_category"

    return name


def group_contributions(features, order):

    groups = {}

    for item in features:

        key = group_feature(item["feature"])

        if key not in groups:

            groups[key] = {
                "feature": key,
                "label": FEATURE_LABELS.get(
                    key,
                    key.replace("_", " ").title(),
                ),
                "shap_value": 0.0,
                "members": [],
            }

        groups[key]["shap_value"] += item["shap_value"]

        groups[key]["members"].append(
            item["feature"]
        )

    results = []

    for key, group in groups.items():

        value = float(group["shap_value"])

        group["absolute_impact"] = abs(value)

        group["percentage_points"] = value * 100

        group["direction"] = get_direction(value)

        if key in (
            "payment_method",
            "product_category",
        ):
            group["selected_value"] = order.get(key)

        results.append(group)

    return sorted(
        results,
        key=lambda item: item["absolute_impact"],
        reverse=True,
    )


def explain_return_risk(order_features):

    from part3.tools import validate_order_features

    order = dict(order_features)

    validated = validate_order_features(order)

    if validated is not None:
        order = dict(validated)

    if order.get("rating_given") in (None, 0):
        order["rating_given"] = np.nan

    if not MODEL_PATH.is_file():

        raise FileNotFoundError(
            "Return-risk model file not found."
        )

    pipeline, explainer = load_explainer(
        str(MODEL_PATH),
        MODEL_PATH.stat().st_mtime_ns,
    )

    frame = pd.DataFrame([order])

    feature_engineer = pipeline.named_steps["features"]

    preprocessor = pipeline.named_steps["prep"]

    model = pipeline.named_steps["model"]

    engineered = feature_engineer.transform(frame)

    transformed = preprocessor.transform(engineered)

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    transformed = np.asarray(
        transformed,
        dtype=float,
    )

    feature_names = (
        preprocessor.get_feature_names_out()
    )

    if len(feature_names) != transformed.shape[1]:

        raise ValueError(
            "Feature names and model inputs do not match."
        )

    class_index = list(model.classes_).index(1)

    probability = float(
        pipeline.predict_proba(frame)[0, class_index]
    )

    shap_values = explainer.shap_values(
        transformed
    )

    if isinstance(shap_values, list):

        contributions = np.asarray(
            shap_values[class_index][0]
        )

    else:

        contributions = np.asarray(
            shap_values
        )[0, :, class_index]

    baseline = float(
        np.asarray(
            explainer.expected_value
        )[class_index]
    )

    total_contribution = float(
        contributions.sum()
    )

    reconstructed = (
        baseline + total_contribution
    )

    difference = abs(
        probability - reconstructed
    )

    if not np.isclose(
        probability,
        reconstructed,
        atol=1e-5,
        rtol=0,
    ):

        raise RuntimeError(
            "SHAP additivity verification failed."
        )

    transformed_features = []

    for name, contribution in zip(
        feature_names,
        contributions,
    ):

        value = float(contribution)

        transformed_features.append({
            "feature": str(name),
            "shap_value": value,
            "percentage_points": value * 100,
            "absolute_impact": abs(value),
            "direction": get_direction(value),
        })

    transformed_features.sort(
        key=lambda item: item["absolute_impact"],
        reverse=True,
    )

    grouped_features = group_contributions(
        transformed_features,
        order,
    )

    return {
        "method": "SHAP TreeExplainer",
        "model": "Random Forest",
        "explained_class": 1,
        "model_score": probability,
        "baseline_score": baseline,
        "total_contribution": total_contribution,
        "reconstructed_score": reconstructed,
        "additivity_error": difference,
        "additivity_passed": True,
        "transformed_feature_count": len(
            feature_names
        ),
        "grouped_feature_count": len(
            grouped_features
        ),
        "top_factors": grouped_features[:3],
        "grouped_features": grouped_features,
        "transformed_features": transformed_features,
        "disclaimer": (
            "SHAP explains model predictions, not causal "
            "relationships. This model was trained on "
            "synthetic order data."
        ),
    }
