import torch

import json
import math

import pytest
from fastapi.testclient import TestClient


SAMPLE = {
    "price_inr": 1999,
    "discount_pct": 20,
    "customer_tenure_days": 180,
    "num_previous_orders": 4,
    "num_previous_returns": 1,
    "delivery_distance_km": 120,
    "delivery_days": 4,
    "is_weekend_order": 0,
    "rating_given": 4,
    "product_category": "Apparel",
    "payment_method": "COD",
}
SCENARIOS = [
    pytest.param({}, 0.6345519927625652, id="cod"),
    pytest.param({"payment_method": "Prepaid_UPI"}, 0.48951796521407887, id="upi"),
    pytest.param({"customer_tenure_days": 10, "num_previous_orders": 0,
                  "num_previous_returns": 0}, 0.5831105993665706, id="new-customer"),
    pytest.param({"rating_given": None}, 0.6430695927877578, id="missing-rating"),
]


@pytest.fixture(scope="module")
def client():
    from backend.main import app

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def reports(client):
    response = client.get("/api/model-metrics")
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["success"] is True
    return data


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200


@pytest.mark.parametrize("changes,expected", SCENARIOS)
def test_return_risk_regression(changes, expected):
    from part3.tools import check_return_risk

    prediction = check_return_risk({**SAMPLE, **changes})
    score = prediction["return_probability"]
    assert 0 <= score <= 1
    assert score == pytest.approx(expected, abs=1e-5, rel=0)
    expected_bucket = "High" if score >= 0.58 else "Medium" if score >= 0.43 else "Low"
    assert prediction["risk_bucket"].casefold() == expected_bucket.casefold()


@pytest.mark.parametrize("changes,expected", SCENARIOS)
def test_shap_regression(changes, expected):
    from part1.explainability import explain_return_risk

    explanation = explain_return_risk({**SAMPLE, **changes})
    assert explanation["model_score"] == pytest.approx(expected, abs=1e-5, rel=0)
    assert explanation["additivity_passed"] is True
    assert explanation["additivity_error"] <= 1e-5
    assert explanation["transformed_feature_count"] == 23
    assert explanation["grouped_feature_count"] == 16
    assert len(explanation["top_factors"]) == 3
    grouped = sum(x["shap_value"] for x in explanation["grouped_features"])
    individual = sum(x["shap_value"] for x in explanation["transformed_features"])
    assert grouped == pytest.approx(individual, abs=1e-10, rel=0)
    assert explanation["baseline_score"] + grouped == pytest.approx(expected, abs=1e-5, rel=0)
    json.dumps(explanation, allow_nan=False)


def test_prediction_and_explanation_api_agree(client):
    prediction = client.post("/api/return-risk", json=SAMPLE)
    explanation = client.post("/api/explain-risk", json=SAMPLE)
    assert prediction.status_code == 200, prediction.text
    assert explanation.status_code == 200, explanation.text
    p, e = prediction.json(), explanation.json()
    assert p["success"] is True and e["success"] is True
    assert e["explanation"]["additivity_passed"] is True
    assert p["prediction"]["return_probability"] == pytest.approx(
        e["explanation"]["model_score"], abs=1e-5, rel=0
    )


@pytest.mark.parametrize("endpoint", ["/api/return-risk", "/api/explain-risk"])
@pytest.mark.parametrize("changes", [
    pytest.param({"price_inr": -100}, id="negative-price"),
    pytest.param({"discount_pct": 101}, id="invalid-discount"),
    pytest.param({"num_previous_orders": 1, "num_previous_returns": 2}, id="invalid-return-count"),
    pytest.param({"product_category": "Unknown"}, id="invalid-category"),
    pytest.param({"payment_method": "Unknown"}, id="invalid-payment"),
    pytest.param({"is_weekend_order": 2}, id="invalid-weekend"),
    pytest.param({"rating_given": 6}, id="invalid-rating"),
])
def test_invalid_order_rejected(client, endpoint, changes):
    response = client.post(endpoint, json={**SAMPLE, **changes})
    assert response.status_code in (400, 422), response.text


@pytest.mark.parametrize("endpoint", ["/api/return-risk", "/api/explain-risk"])
def test_missing_order_fields(client, endpoint):
    response = client.post(endpoint, json={})
    assert response.status_code == 422, response.text


@pytest.mark.parametrize("endpoint", ["/api/classify-image", "/api/classify-fashion"])
def test_corrupt_image_rejected(client, endpoint):
    response = client.post(endpoint, files={"file": ("broken.png", b"not an image", "image/png")})
    assert response.status_code in (400, 415, 422), response.text


@pytest.mark.parametrize("endpoint", ["/api/classify-image", "/api/classify-fashion"])
def test_missing_image_rejected(client, endpoint):
    assert client.post(endpoint).status_code == 422


def test_missing_chat_message_rejected(client):
    assert client.post("/api/chat", json={}).status_code == 422


def test_metrics_confusion_matrix(reports):
    evaluation = reports["evaluation"]
    cm = evaluation["confusion_matrix"]
    tn, fp, fn, tp = (cm[key] for key in ("tn", "fp", "fn", "tp"))
    assert cm["matrix"] == [[tn, fp], [fn, tp]]
    assert cm["matrix"] == [[352, 575], [60, 213]]
    assert tn + fp + fn + tp == evaluation["test_rows"] == 1200
    assert fn + tp == evaluation["test_returned_count"]
    metrics = evaluation["metrics"]
    assert metrics["accuracy"] == pytest.approx((tn + tp) / 1200)
    assert metrics["precision"] == pytest.approx(tp / (tp + fp))
    assert metrics["recall"] == pytest.approx(tp / (tp + fn))
    assert metrics["f1"] == pytest.approx(2 * tp / (2 * tp + fp + fn))


def test_evaluation_curves(reports):
    evaluation = reports["evaluation"]
    roc = evaluation["roc_curve"]
    pr = evaluation["precision_recall_curve"]
    assert len(roc) == len(pr) == 1201
    for curve, x, y in ((roc, "fpr", "tpr"), (pr, "recall", "precision")):
        assert all(0 <= p[x] <= 1 and 0 <= p[y] <= 1 for p in curve)
        assert all(a[x] <= b[x] for a, b in zip(curve, curve[1:]))
    assert roc[0] == {"fpr": 0.0, "tpr": 0.0}
    assert roc[-1] == {"fpr": 1.0, "tpr": 1.0}
    auc = sum((b["fpr"] - a["fpr"]) * (a["tpr"] + b["tpr"]) / 2 for a, b in zip(roc, roc[1:]))
    assert auc == pytest.approx(evaluation["metrics"]["roc_auc"], abs=1e-10)


def test_feature_importance_reports(reports):
    rf = reports["feature_importance"]
    shap = reports["global_shap"]
    assert len(rf["grouped_features"]) == len(shap["grouped_features"]) == 16
    assert sum(x["importance"] for x in rf["grouped_features"]) == pytest.approx(1.0)
    assert shap["sample_count"] == reports["evaluation"]["test_rows"]
    assert shap["additivity_passed"] is True
    assert shap["max_additivity_error"] <= 1e-5
    assert all(math.isfinite(x["mean_absolute_shap"]) and x["mean_absolute_shap"] >= 0 for x in shap["grouped_features"])


def test_missing_metrics_reports(client, monkeypatch, tmp_path):
    import backend.metrics as metrics

    monkeypatch.setattr(metrics, "REPORT_DIR", tmp_path)
    response = client.get("/api/model-metrics")
    assert response.status_code == 503, response.text


def test_inconsistent_metrics_reports(client, reports, monkeypatch, tmp_path):
    import backend.metrics as metrics

    for key, filename in metrics.REPORT_FILES.items():
        data = dict(reports[key])
        if key == "global_shap":
            data["sample_count"] = 1
        (tmp_path / filename).write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(metrics, "REPORT_DIR", tmp_path)
    response = client.get("/api/model-metrics")
    assert response.status_code == 503, response.text
