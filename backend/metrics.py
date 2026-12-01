import json
import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException

router = APIRouter()
logger = logging.getLogger(__name__)
REPORT_DIR = Path(__file__).resolve().parents[1] / "part1" / "reports"
REPORT_FILES = {
    "evaluation": "return_risk_evaluation.json",
    "feature_importance": "return_risk_feature_importance.json",
    "global_shap": "return_risk_global_shap.json",
}


def read_report(filename):
    path = REPORT_DIR / filename
    with path.open(encoding="utf-8") as file:
        report = json.load(file)
    if not isinstance(report, dict):
        raise ValueError("Expected a JSON report object.")
    return report


@router.get("/api/model-metrics")
def get_model_metrics():
    try:
        reports = {
            key: read_report(filename)
            for key, filename in REPORT_FILES.items()
        }
        evaluation = reports["evaluation"]
        global_shap = reports["global_shap"]
        importance = reports["feature_importance"]

        for key in ("model_version", "model_sha256", "dataset_sha256", "threshold", "test_rows"):
            if evaluation[key] != global_shap[key]:
                raise ValueError(f"Evaluation and SHAP reports differ: {key}")

        if global_shap["sample_count"] != evaluation["test_rows"]:
            raise ValueError("Global SHAP sample count does not match the test split.")
        if global_shap["additivity_passed"] is not True:
            raise ValueError("Global SHAP verification did not pass.")
        for key in ("grouped_feature_count", "transformed_feature_count"):
            if importance[key] != global_shap[key]:
                raise ValueError(f"Feature report dimensions differ: {key}")

        return {"success": True, **reports}

    except FileNotFoundError as error:
        logger.warning("A model metrics report is missing: %s", error.filename)
        raise HTTPException(
            status_code=503,
            detail="Model metrics reports are not available. Generate the reports first.",
        ) from error
    except (OSError, ValueError, KeyError, TypeError) as error:
        logger.exception("Unable to read consistent model metrics reports.")
        raise HTTPException(
            status_code=503,
            detail="Model metrics reports are invalid or inconsistent.",
        ) from error
