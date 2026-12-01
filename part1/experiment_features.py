
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from part1.train_return_risk import NUMERIC, CATEGORICAL, FEATURES


ROOT = Path(__file__).resolve().parent
RANDOM_STATE = 42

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


def make_preprocessor(numeric_features):
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
            ),
        ),
    ])

    return ColumnTransformer([
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, CATEGORICAL),
    ], remainder="drop")


def make_models():
    return {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=RANDOM_STATE,
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=6,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def evaluate(
    X_train, X_val, y_train, y_val,
    numeric_features, feature_set
):
    results = []

    for name, model in make_models().items():

        pipeline = Pipeline([
            ("prep", make_preprocessor(numeric_features)),
            ("model", model),
        ])

        print(f"Training {name} - {feature_set}...")

        pipeline.fit(X_train, y_train)

        probabilities = pipeline.predict_proba(X_val)[:, 1]

        results.append({
            "Model": name,
            "Features": feature_set,
            "ROC-AUC": roc_auc_score(
                y_val, probabilities
            ),
            "Average Precision": average_precision_score(
                y_val, probabilities
            ),
        })

    return results


def main():
    df = pd.read_csv(ROOT / "orders_dataset.csv")

    X = df[FEATURES]
    y = df["returned"]

    X_train_full, X_test, y_train_full, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.20,
            stratify=y,
            random_state=RANDOM_STATE,
        )
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=0.25,
        stratify=y_train_full,
        random_state=RANDOM_STATE,
    )

    results = evaluate(
        X_train,
        X_val,
        y_train,
        y_val,
        NUMERIC,
        "Original",
    )

    X_train_engineered = engineer_features(X_train)
    X_val_engineered = engineer_features(X_val)

    results += evaluate(
        X_train_engineered,
        X_val_engineered,
        y_train,
        y_val,
        NUMERIC + NEW_FEATURES,
        "Engineered",
    )

    comparison = pd.DataFrame(results)

    print("\nFeature Engineering Comparison:")
    print(comparison.round(4).to_string(index=False))

    report_dir = ROOT.parent / "reports"
    report_dir.mkdir(exist_ok=True)

    comparison.to_csv(
        report_dir / "feature_engineering_experiment.csv",
        index=False,
    )

    print("\nExperiment completed successfully.")
    print("Existing trained models remain unchanged.")


if __name__ == "__main__":
    main()
