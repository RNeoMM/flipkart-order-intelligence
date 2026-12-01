
from pathlib import Path
import json

import numpy as np
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler,
)

from part1.features import NEW_FEATURES, engineer_features


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT.parent / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42

NUMERIC = [
    "price_inr",
    "discount_pct",
    "customer_tenure_days",
    "num_previous_orders",
    "num_previous_returns",
    "delivery_distance_km",
    "delivery_days",
    "is_weekend_order",
    "rating_given",
]

CATEGORICAL = [
    "product_category",
    "payment_method",
]

FEATURES = NUMERIC + CATEGORICAL


def make_preprocessor():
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

    return ColumnTransformer(
        [
            (
                "num",
                numeric_pipeline,
                NUMERIC + NEW_FEATURES,
            ),
            (
                "cat",
                categorical_pipeline,
                CATEGORICAL,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_pipeline(model):
    return Pipeline([
        (
            "features",
            FunctionTransformer(
                engineer_features,
                validate=False,
            ),
        ),
        ("prep", make_preprocessor()),
        ("model", model),
    ])


def metrics_at_threshold(y, p, threshold):
    pred = (p >= threshold).astype(int)

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "recall": float(
            recall_score(y, pred, zero_division=0)
        ),
        "precision": float(
            precision_score(y, pred, zero_division=0)
        ),
    }


def threshold_table(y, p):
    thresholds = np.round(
        np.arange(0.10, 0.901, 0.01), 2
    )

    return pd.DataFrame([
        metrics_at_threshold(y, p, threshold)
        for threshold in thresholds
    ])


def subgroup_metrics(df_test, pred):
    results = []

    predictions = pd.Series(
        pred,
        index=df_test.index,
    )

    for col in CATEGORICAL:
        for value, idx in df_test.groupby(col).groups.items():
            yy = df_test.loc[idx, "returned"]
            pp = predictions.loc[idx]

            results.append({
                "dimension": col,
                "group": value,
                "n": int(len(idx)),
                "recall": float(
                    recall_score(yy, pp, zero_division=0)
                ),
                "precision": float(
                    precision_score(yy, pp, zero_division=0)
                ),
            })

    return pd.DataFrame(results)


def main():
    print("Loading dataset...")

    df = pd.read_csv(ROOT / "orders_dataset.csv")

    X = df[FEATURES]
    y = df["returned"]

    print("Total records:", len(df))
    print("Original features:", len(FEATURES))
    print("Engineered features:", len(NEW_FEATURES))
    print(f"Return rate: {y.mean():.2%}")

    X_full, X_test, y_full, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_full,
        y_full,
        test_size=0.25,
        stratify=y_full,
        random_state=RANDOM_STATE,
    )

    assert set(X_train.index).isdisjoint(X_val.index)
    assert set(X_train.index).isdisjoint(X_test.index)
    assert set(X_val.index).isdisjoint(X_test.index)

    print("\nTraining samples:", len(X_train))
    print("Validation samples:", len(X_val))
    print("Testing samples:", len(X_test))

    missing_cod = df.loc[
        df.payment_method.eq("COD"),
        "rating_given",
    ].isna().mean()

    missing_non = df.loc[
        ~df.payment_method.eq("COD"),
        "rating_given",
    ].isna().mean()

    print("\nTraining Dummy Classifier...")

    dummy = make_pipeline(
        DummyClassifier(
            strategy="most_frequent",
            random_state=RANDOM_STATE,
        )
    )

    dummy.fit(X_train, y_train)

    dummy_pred = dummy.predict(X_test)

    dummy_accuracy = float(
        accuracy_score(y_test, dummy_pred)
    )

    dummy_f1 = float(
        f1_score(y_test, dummy_pred, zero_division=0)
    )

    print(f"Dummy Accuracy: {dummy_accuracy:.4f}")

    print("\nTraining Logistic Regression...")

    logreg = make_pipeline(
        LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=RANDOM_STATE,
        )
    )

    logreg.fit(X_train, y_train)

    lr_val_prob = logreg.predict_proba(X_val)[:, 1]

    lr_sweep = threshold_table(
        y_val, lr_val_prob
    )

    lr_validation_best = lr_sweep.loc[
        lr_sweep.f1.idxmax()
    ].to_dict()

    lr_threshold = float(
        lr_validation_best["threshold"]
    )

    lr_prob = logreg.predict_proba(X_test)[:, 1]

    lr_best = metrics_at_threshold(
        y_test,
        lr_prob,
        lr_threshold,
    )

    lr_default = metrics_at_threshold(
        y_test,
        lr_prob,
        0.50,
    )

    lr_test_auc = float(
        roc_auc_score(y_test, lr_prob)
    )

    lr_test_ap = float(
        average_precision_score(y_test, lr_prob)
    )

    lr_default["roc_auc"] = lr_test_auc

    print(f"LR Threshold: {lr_threshold:.2f}")
    print(f"LR ROC-AUC: {lr_test_auc:.4f}")
    print(f"LR Average Precision: {lr_test_ap:.4f}")
    print(f"LR F1: {lr_best['f1']:.4f}")

    print("\nTraining Random Forest...")

    rf_base = make_pipeline(
        RandomForestClassifier(
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=1,
        )
    )

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    param_grid = {
        "model__n_estimators": [100, 200],
        "model__max_depth": [6, 10, None],
    }

    grid = GridSearchCV(
        estimator=rf_base,
        param_grid=param_grid,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        refit=True,
        verbose=1,
    )

    grid.fit(X_train, y_train)

    rf = grid.best_estimator_

    print("Best parameters:", grid.best_params_)
    print(f"CV ROC-AUC: {grid.best_score_:.4f}")

    print("\nOptimizing classification threshold...")

    rf_val_prob = rf.predict_proba(X_val)[:, 1]

    rf_sweep = threshold_table(
        y_val,
        rf_val_prob,
    )

    rf_validation_best = rf_sweep.loc[
        rf_sweep.f1.idxmax()
    ].to_dict()

    rf_threshold = float(
        rf_validation_best["threshold"]
    )

    rf_prob = rf.predict_proba(X_test)[:, 1]

    rf_best = metrics_at_threshold(
        y_test,
        rf_prob,
        rf_threshold,
    )

    rf_pred = (
        rf_prob >= rf_threshold
    ).astype(int)

    rf_test_auc = float(
        roc_auc_score(y_test, rf_prob)
    )

    rf_test_ap = float(
        average_precision_score(y_test, rf_prob)
    )

    rf_confusion_matrix = confusion_matrix(
        y_test,
        rf_pred,
        labels=[0, 1],
    ).tolist()

    print(f"RF Threshold: {rf_threshold:.2f}")
    print(f"RF ROC-AUC: {rf_test_auc:.4f}")
    print(f"RF Average Precision: {rf_test_ap:.4f}")
    print(f"RF F1: {rf_best['f1']:.4f}")
    print(f"RF Accuracy: {rf_best['accuracy']:.4f}")

    print("\nCalculating feature importance...")

    prep = rf.named_steps["prep"]
    model = rf.named_steps["model"]

    feature_names = prep.get_feature_names_out()

    importances = pd.DataFrame({
        "feature": feature_names,
        "impurity_importance": model.feature_importances_,
    }).sort_values(
        "impurity_importance",
        ascending=False,
    )

    top5 = importances.head(5).copy()

    perm = permutation_importance(
        rf,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=15,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    perm_df = pd.DataFrame({
        "feature": X_test.columns,
        "permutation_mean": perm.importances_mean,
        "permutation_std": perm.importances_std,
    }).sort_values(
        "permutation_mean",
        ascending=False,
    ).reset_index(drop=True)

    perm_df["rank"] = np.arange(
        1, len(perm_df) + 1
    )

    original_features = [
        "price_inr",
        "customer_tenure_days",
        "discount_pct",
        "num_previous_returns",
        "payment_method",
    ]

    top_originals = perm_df.loc[
        perm_df["feature"].isin(original_features)
    ].copy()

    top5_permutation = perm_df.head(5).copy()

    sub = subgroup_metrics(
        df.loc[X_test.index].copy(),
        rf_pred,
    )

    overall_recall = rf_best["recall"]
    overall_precision = rf_best["precision"]

    weak = sub.loc[
        (sub.recall < overall_recall - 0.10)
        |
        (sub.precision < overall_precision - 0.10)
    ].sort_values(
        ["recall", "precision"]
    ).head(1)

    print("\nSaving model and reports...")

    metadata = {
        "model_type": "RandomForestClassifier",
        "model_version": "3.0",
        "t_star_rf": rf_threshold,
        "risk_medium_cut": rf_threshold,
        "risk_high_cut": rf_threshold + 0.15,
        "best_params": grid.best_params_,
        "threshold_selection_split": "validation",
        "features": FEATURES,
        "engineered_features": NEW_FEATURES,
        "training_rows": len(X_train),
        "validation_rows": len(X_val),
        "test_rows": len(X_test),
        "random_state": RANDOM_STATE,
    }

    metrics = {
        "model_version": "3.0",
        "rows": len(df),
        "columns": len(df.columns),
        "return_rate": float(y.mean()),
        "raw_features": FEATURES,
        "engineered_features": NEW_FEATURES,

        "training_rows": len(X_train),
        "validation_rows": len(X_val),
        "test_rows": len(X_test),

        "threshold_selection_split": "validation",
        "evaluation_split": "test",

        "rating_missing_pct": float(
            df.rating_given.isna().mean() * 100
        ),

        "rating_missing_COD_pct": float(
            missing_cod * 100
        ),

        "rating_missing_non_COD_pct": float(
            missing_non * 100
        ),

        "missingness": "MAR",

        "missingness_justification": (
            "Missingness is generated conditionally "
            "from observed payment_method."
        ),

        "dummy": {
            "accuracy": dummy_accuracy,
            "f1_class_1": dummy_f1,
        },

        "logistic_default": lr_default,

        "logistic_validation_metrics": lr_validation_best,

        "logistic_validation_roc_auc": float(
            roc_auc_score(y_val, lr_val_prob)
        ),

        "logistic_validation_average_precision": float(
            average_precision_score(y_val, lr_val_prob)
        ),

        "logistic_test_average_precision": lr_test_ap,

        "logistic_best": lr_best,

        "rf_best_params": grid.best_params_,

        "rf_cv_roc_auc": float(grid.best_score_),

        "rf_validation_roc_auc": float(
            roc_auc_score(y_val, rf_val_prob)
        ),

        "rf_validation_average_precision": float(
            average_precision_score(y_val, rf_val_prob)
        ),

        "rf_test_roc_auc": rf_test_auc,

        "rf_test_average_precision": rf_test_ap,

        "rf_test_accuracy": rf_best["accuracy"],

        "t_star_rf": rf_threshold,

        "rf_validation_metrics": rf_validation_best,

        "rf_threshold_metrics": rf_best,

        "rf_confusion_matrix": rf_confusion_matrix,

        "top5_impurity": top5.to_dict("records"),

        "top5_permutation_original": (
            top_originals.to_dict("records")
        ),

        "top5_permutation": (
            top5_permutation.to_dict("records")
        ),

        "overall_rf_recall_at_t_star": overall_recall,

        "overall_rf_precision_at_t_star": overall_precision,

        "weak_subgroup": weak.to_dict("records"),
    }

    joblib.dump(
        rf,
        MODEL_DIR / "return_risk_model.pkl",
    )

    with open(
        MODEL_DIR / "return_risk_metadata.json",
        "w",
    ) as f:
        json.dump(metadata, f, indent=2)

    with open(
        REPORT_DIR / "part1_metrics.json",
        "w",
    ) as f:
        json.dump(metrics, f, indent=2)

    reports = {
        "logistic_threshold_sweep.csv": lr_sweep,
        "rf_threshold_sweep.csv": rf_sweep,
        "subgroup_metrics.csv": sub,
        "feature_importances.csv": importances,
        "permutation_importance.csv": perm_df,
        "rf_cross_validation_results.csv": pd.DataFrame(
            grid.cv_results_
        ),
    }

    for filename, table in reports.items():
        table.to_csv(
            REPORT_DIR / filename,
            index=False,
        )

    comparison = pd.DataFrame([
        {
            "Model": "Dummy Classifier",
            "Accuracy": dummy_accuracy,
            "F1": dummy_f1,
            "ROC-AUC": np.nan,
            "Average Precision": np.nan,
        },
        {
            "Model": "Logistic Regression",
            "Accuracy": lr_best["accuracy"],
            "F1": lr_best["f1"],
            "ROC-AUC": lr_test_auc,
            "Average Precision": lr_test_ap,
        },
        {
            "Model": "Random Forest",
            "Accuracy": rf_best["accuracy"],
            "F1": rf_best["f1"],
            "ROC-AUC": rf_test_auc,
            "Average Precision": rf_test_ap,
        },
    ])

    print("\nTraining completed successfully.")
    print("Model version: 3.0")

    print("\nTest Model Comparison:")
    print(comparison.round(4).to_string(index=False))

    print("\nRandom Forest Confusion Matrix:")
    print(np.array(rf_confusion_matrix))

    print("\nSelected RF Threshold:", rf_threshold)

    print(
        "RF Validation ROC-AUC:",
        round(metrics["rf_validation_roc_auc"], 4),
    )

    print(
        "RF Validation Average Precision:",
        round(metrics["rf_validation_average_precision"], 4),
    )

    print("\nModel saved at:")
    print(MODEL_DIR / "return_risk_model.pkl")

    print("\nReports saved at:")
    print(REPORT_DIR)


if __name__ == "__main__":
    main()
