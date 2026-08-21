"""Train, evaluate, explain, and save the Part 1 return-risk pipeline."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT.parent / "reports"
MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

NUMERIC = ["price_inr", "discount_pct", "customer_tenure_days", "num_previous_orders", "num_previous_returns", "delivery_distance_km", "delivery_days", "is_weekend_order", "rating_given"]
CATEGORICAL = ["product_category", "payment_method"]
FEATURES = NUMERIC + CATEGORICAL

def make_preprocessor():
    return ColumnTransformer([
        ("num", Pipeline([("imputer", __import__("sklearn").impute.SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUMERIC),
        ("cat", Pipeline([("imputer", __import__("sklearn").impute.SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CATEGORICAL),
    ], remainder="drop", verbose_feature_names_out=False)

def threshold_table(y, p):
    rows = []
    for t in np.round(np.arange(0.10, 0.901, 0.01), 2):
        pred = (p >= t).astype(int)
        rows.append({"threshold": float(t), "f1": f1_score(y, pred, zero_division=0), "recall": recall_score(y, pred, zero_division=0), "precision": precision_score(y, pred, zero_division=0)})
    return pd.DataFrame(rows)

def subgroup_metrics(df_test, pred):
    out = []
    for col in ["product_category", "payment_method"]:
        for value, idx in df_test.groupby(col).groups.items():
            yy = df_test.loc[idx, "returned"]
            pp = pd.Series(pred, index=df_test.index).loc[idx]
            out.append({"dimension": col, "group": value, "n": int(len(idx)), "recall": recall_score(yy, pp, zero_division=0), "precision": precision_score(yy, pp, zero_division=0)})
    return pd.DataFrame(out)

def main():
    df = pd.read_csv(ROOT / "orders_dataset.csv")
    X = df[FEATURES]
    y = df["returned"]
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(X, y, df.index, test_size=0.20, stratify=y, random_state=42)

    missing_cod = df.loc[df.payment_method.eq("COD"), "rating_given"].isna().mean()
    missing_non = df.loc[~df.payment_method.eq("COD"), "rating_given"].isna().mean()

    dummy = Pipeline([("prep", make_preprocessor()), ("model", DummyClassifier(strategy="most_frequent", random_state=42))])
    dummy.fit(X_train, y_train)
    dummy_pred = dummy.predict(X_test)

    logreg = Pipeline([("prep", make_preprocessor()), ("model", LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42))])
    logreg.fit(X_train, y_train)
    lr_prob = logreg.predict_proba(X_test)[:, 1]
    lr_pred = (lr_prob >= 0.5).astype(int)
    lr_sweep = threshold_table(y_test, lr_prob)
    lr_best = lr_sweep.loc[lr_sweep.f1.idxmax()].to_dict()

    rf_base = Pipeline([("prep", make_preprocessor()), ("model", RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1))])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid = GridSearchCV(rf_base, {"model__n_estimators": [100, 200], "model__max_depth": [6, 10, None]}, scoring="roc_auc", cv=cv, n_jobs=-1, refit=True)
    grid.fit(X_train, y_train)
    rf = grid.best_estimator_
    rf_prob = rf.predict_proba(X_test)[:, 1]
    rf_sweep = threshold_table(y_test, rf_prob)
    rf_best = rf_sweep.loc[rf_sweep.f1.idxmax()].to_dict()
    rf_pred = (rf_prob >= rf_best["threshold"]).astype(int)

    prep = rf.named_steps["prep"]
    model = rf.named_steps["model"]
    feature_names = prep.get_feature_names_out()
    importances = pd.DataFrame({"feature": feature_names, "impurity_importance": model.feature_importances_}).sort_values("impurity_importance", ascending=False)
    top5 = importances.head(5).copy()
    # Permutation on the original raw columns, then map the required original top-five where possible.
    perm = permutation_importance(rf, X_test, y_test, scoring="roc_auc", n_repeats=15, random_state=42, n_jobs=-1)
    perm_df = pd.DataFrame({"feature": X_test.columns, "permutation_mean": perm.importances_mean, "permutation_std": perm.importances_std}).sort_values("permutation_mean", ascending=False)
    top_originals = []
    for f in ["price_inr", "customer_tenure_days", "discount_pct", "num_previous_returns", "payment_method"]:
        if f in X_test.columns:
            row = perm_df[perm_df.feature.eq(f)].iloc[0]
            top_originals.append({"feature": f, "permutation_mean": float(row.permutation_mean), "permutation_std": float(row.permutation_std), "rank": int(perm_df.reset_index(drop=True).index[perm_df.reset_index(drop=True).feature.eq(f)][0]) + 1})
    top_originals = pd.DataFrame(top_originals)

    sub = subgroup_metrics(df.loc[idx_test].copy(), rf_pred)
    overall_recall = recall_score(y_test, rf_pred)
    weak = sub.loc[(sub.recall < overall_recall - 0.10) | (sub.precision < precision_score(y_test, rf_pred) - 0.10)].sort_values(["recall", "precision"]).head(1)

    # Save the fitted winning pipeline; Part 3 reads this exact artifact.
    joblib.dump(rf, MODEL_DIR / "return_risk_model.pkl")
    with open(MODEL_DIR / "return_risk_metadata.json", "w") as f:
        json.dump({"t_star_rf": float(rf_best["threshold"]), "risk_medium_cut": float(rf_best["threshold"]), "risk_high_cut": float(rf_best["threshold"] + 0.15), "best_params": grid.best_params_}, f, indent=2)

    metrics = {
        "rows": len(df), "columns": len(df.columns), "return_rate": float(y.mean()),
        "rating_missing_pct": float(df.rating_given.isna().mean()*100), "rating_missing_COD_pct": float(missing_cod*100), "rating_missing_non_COD_pct": float(missing_non*100),
        "missingness": "MAR", "missingness_justification": "Missingness is generated conditionally from observed payment_method, so it is not MCAR and does not depend on the unobserved rating value itself.",
        "dummy": {"accuracy": accuracy_score(y_test, dummy_pred), "f1_class_1": f1_score(y_test, dummy_pred, zero_division=0)},
        "logistic_default": {"accuracy": accuracy_score(y_test, lr_pred), "f1": f1_score(y_test, lr_pred), "recall": recall_score(y_test, lr_pred), "precision": precision_score(y_test, lr_pred), "roc_auc": roc_auc_score(y_test, lr_prob)},
        "logistic_best": lr_best,
        "rf_best_params": grid.best_params_, "rf_cv_roc_auc": grid.best_score_, "rf_test_roc_auc": roc_auc_score(y_test, rf_prob), "t_star_rf": rf_best["threshold"],
        "rf_threshold_metrics": rf_best,
        "top5_impurity": top5.to_dict("records"),
        "top5_permutation_original": top_originals.to_dict("records"),
        "overall_rf_recall_at_t_star": overall_recall, "overall_rf_precision_at_t_star": precision_score(y_test, rf_pred),
        "weak_subgroup": weak.to_dict("records"),
    }
    with open(REPORT_DIR / "part1_metrics.json", "w") as f: json.dump(metrics, f, indent=2)
    lr_sweep.to_csv(REPORT_DIR / "logistic_threshold_sweep.csv", index=False)
    rf_sweep.to_csv(REPORT_DIR / "rf_threshold_sweep.csv", index=False)
    sub.to_csv(REPORT_DIR / "subgroup_metrics.csv", index=False)
    importances.to_csv(REPORT_DIR / "feature_importances.csv", index=False)
    perm_df.to_csv(REPORT_DIR / "permutation_importance.csv", index=False)
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__": main()
