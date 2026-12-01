import hashlib
import json
from pathlib import Path

import torch
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, precision_recall_curve, precision_score,
    recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import train_test_split

from part1.explainability import FEATURE_LABELS, group_feature

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "return_risk_model.pkl"
METADATA_PATH = ROOT / "models" / "return_risk_metadata.json"
DATA_PATH = ROOT / "orders_dataset.csv"
REPORT_DIR = ROOT / "reports"


def sha256_file(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def reproduce_split(df, metadata):
    X = df[metadata["features"]]
    y = df["returned"]
    if set(y.unique()) != {0, 1}:
        raise ValueError("Expected binary returned labels 0 and 1.")
    seed = metadata["random_state"]
    X_full, X_test, y_full, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=seed
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_full, y_full, test_size=0.25, stratify=y_full, random_state=seed
    )
    splits = [X_train, X_val, X_test]
    indices = [set(frame.index) for frame in splits]
    if any(indices[i] & indices[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("Dataset splits overlap.")
    actual = [len(frame) for frame in splits]
    expected = [metadata[k] for k in ("training_rows", "validation_rows", "test_rows")]
    if actual != expected or sum(actual) != len(df):
        raise ValueError(f"Split size mismatch: {actual} versus {expected}")
    return X_train, X_val, X_test, y_train, y_val, y_test


def classification_metrics(y, predictions):
    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predictions)),
        "precision": float(precision_score(y, predictions, zero_division=0)),
        "recall": float(recall_score(y, predictions, zero_division=0)),
        "f1": float(f1_score(y, predictions, zero_division=0)),
    }


def evaluate_predictions(y_test, scores, threshold, y_train):
    predictions = (scores >= threshold).astype(int)
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    tn, fp, fn, tp = map(int, matrix.ravel())
    metrics = classification_metrics(y_test, predictions)
    metrics.update({
        "roc_auc": float(roc_auc_score(y_test, scores)),
        "average_precision": float(average_precision_score(y_test, scores)),
        "specificity": tn / (tn + fp),
    })
    fpr, tpr, _ = roc_curve(y_test, scores, drop_intermediate=False)
    precision, recall, _ = precision_recall_curve(y_test, scores)
    majority = int(y_train.mode().iloc[0])
    dummy = np.full(len(y_test), majority, dtype=int)
    return {
        "metrics": metrics,
        "confusion_matrix": {
            "labels": ["Not returned", "Returned"],
            "matrix": matrix.tolist(),
            "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        },
        "roc_curve": [
            {"fpr": float(x), "tpr": float(y)} for x, y in zip(fpr, tpr)
        ],
        "precision_recall_curve": [
            {"recall": float(r), "precision": float(p)}
            for r, p in zip(recall[::-1], precision[::-1])
        ],
        "test_prevalence": float(np.mean(y_test)),
        "majority_baseline": {
            "predicted_class": majority,
            **classification_metrics(y_test, dummy),
            "roc_auc": 0.5,
            "average_precision": float(np.mean(y_test)),
        },
    }


def compute_global_shap(pipeline, X_test, scores, class_index, batch_size=128):
    engineered = pipeline.named_steps["features"].transform(X_test)
    preprocessor = pipeline.named_steps["prep"]
    transformed = preprocessor.transform(engineered)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    transformed = np.asarray(transformed, dtype=float)
    names = [str(n) for n in preprocessor.get_feature_names_out()]
    model = pipeline.named_steps["model"]
    if transformed.shape != (len(X_test), len(names)):
        raise ValueError("Unexpected transformed feature dimensions.")
    explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
    baseline = float(np.asarray(explainer.expected_value)[class_index])
    batches = []
    for start in range(0, len(transformed), batch_size):
        end = min(start + batch_size, len(transformed))
        values = explainer.shap_values(transformed[start:end])
        if isinstance(values, list):
            values = np.asarray(values[class_index], dtype=float)
        else:
            values = np.asarray(values, dtype=float)[:, :, class_index]
        if values.shape != (end - start, len(names)):
            raise ValueError("Unexpected SHAP output dimensions.")
        batches.append(values)
        print(f"SHAP progress: {end}/{len(transformed)} orders", flush=True)
    values = np.concatenate(batches, axis=0)
    errors = np.abs(baseline + values.sum(axis=1) - scores)
    if not np.isfinite(values).all() or not np.all(errors <= 1e-5):
        raise RuntimeError("Global SHAP additivity check failed.")

    group_indices = {}
    for i, name in enumerate(names):
        group_indices.setdefault(group_feature(name), []).append(i)
    grouped = []
    grouped_values = []
    for key, indices in group_indices.items():
        signed = values[:, indices].sum(axis=1)
        grouped_values.append(signed)
        grouped.append({
            "feature": key,
            "label": FEATURE_LABELS.get(key, key.replace("_", " ").title()),
            "members": [names[i] for i in indices],
            "mean_absolute_shap": float(np.abs(signed).mean()),
            "mean_absolute_percentage_points": float(np.abs(signed).mean() * 100),
            "mean_signed_shap": float(signed.mean()),
        })
    if not np.allclose(np.column_stack(grouped_values).sum(axis=1), values.sum(axis=1), atol=1e-10, rtol=0):
        raise RuntimeError("Grouped SHAP contributions do not preserve additivity.")
    grouped.sort(key=lambda item: item["mean_absolute_shap"], reverse=True)
    individual = sorted([
        {"feature": name, "mean_absolute_shap": float(np.abs(values[:, i]).mean()),
         "mean_absolute_percentage_points": float(np.abs(values[:, i]).mean() * 100)}
        for i, name in enumerate(names)
    ], key=lambda item: item["mean_absolute_shap"], reverse=True)
    return {
        "method": "SHAP TreeExplainer - mean absolute grouped contribution",
        "baseline_score": baseline,
        "sample_count": len(X_test),
        "transformed_feature_count": len(names),
        "grouped_feature_count": len(grouped),
        "max_additivity_error": float(errors.max()),
        "additivity_passed": True,
        "grouped_features": grouped,
        "transformed_features": individual,
    }


def main():
    metadata = json.loads(METADATA_PATH.read_text())
    df = pd.read_csv(DATA_PATH)
    pipeline = joblib.load(MODEL_PATH)
    X_train, X_val, X_test, y_train, y_val, y_test = reproduce_split(df, metadata)
    class_index = list(pipeline.named_steps["model"].classes_).index(1)
    scores = np.asarray(pipeline.predict_proba(X_test)[:, class_index], dtype=float)
    if not np.isfinite(scores).all() or not np.all((scores >= 0) & (scores <= 1)):
        raise ValueError("Invalid model scores.")
    threshold = float(metadata["t_star_rf"])
    provenance = {
        "model_version": metadata["model_version"],
        "model_sha256": sha256_file(MODEL_PATH),
        "dataset_sha256": sha256_file(DATA_PATH),
        "evaluation_split": "Reconstructed original test split",
        "random_state": metadata["random_state"],
        "training_rows": len(X_train),
        "validation_rows": len(X_val),
        "test_rows": len(X_test),
        "test_returned_count": int(y_test.sum()),
        "threshold": threshold,
        "threshold_rule": "score >= threshold",
        "threshold_selection_split": metadata["threshold_selection_split"],
        "limitations": "Synthetic data; previously inspected test split. Original membership is assumed reproducible from unchanged CSV row order and split configuration. Scores are not calibrated return probabilities.",
    }
    evaluation = {"model": "Random Forest", **provenance,
                  **evaluate_predictions(y_test, scores, threshold, y_train)}
    save_json(REPORT_DIR / "return_risk_evaluation.json", evaluation)
    print("\nTEST SET EVALUATION")
    print(f"Train / validation / test: {len(X_train)} / {len(X_val)} / {len(X_test)}")
    print(f"Threshold: {threshold:.2f} | Test return rate: {y_test.mean():.2%}")
    for key, value in evaluation["metrics"].items():
        print(f"{key:20s}: {value:.6f}")
    print("Majority baseline accuracy:", evaluation["majority_baseline"]["accuracy"])
    print("Confusion matrix [[TN, FP], [FN, TP]]:", evaluation["confusion_matrix"]["matrix"])
    print("ROC points:", len(evaluation["roc_curve"]))
    print("Precision-recall points:", len(evaluation["precision_recall_curve"]))
    print("\nCALCULATING GLOBAL SHAP")
    global_shap = {"model": "Random Forest", **provenance,
                   **compute_global_shap(pipeline, X_test, scores, class_index)}
    save_json(REPORT_DIR / "return_risk_global_shap.json", global_shap)
    print("\nGLOBAL SHAP IMPORTANCE (mean absolute contribution in pp)")
    for index, item in enumerate(global_shap["grouped_features"], 1):
        print(f"{index:2d}. {item['label']:25s} {item['mean_absolute_percentage_points']:8.4f} pp")
    print("Maximum additivity error:", global_shap["max_additivity_error"])
    print("Additivity check: PASSED")
    print("\nReports saved:")
    print(REPORT_DIR / "return_risk_evaluation.json")
    print(REPORT_DIR / "return_risk_global_shap.json")
    print("\nMODEL EVALUATION: SUCCESS")


if __name__ == "__main__":
    main()
