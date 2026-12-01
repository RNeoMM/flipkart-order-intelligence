
import torch

from pathlib import Path
from tempfile import TemporaryDirectory
from io import BytesIO
from threading import Lock
from typing import Literal

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from PIL import Image, UnidentifiedImageError

from part3.advanced_agent import invoke
from part1.explainability import explain_return_risk

from part3.tools import (
    check_return_risk,
    classify_product_image,
    classify_fashion_image,
)


app = FastAPI(
    title="Flipkart Order Intelligence API",
    description=(
        "Educational AI portfolio project for return-risk "
        "prediction, product classification and customer support."
    ),
    version="1.0.0",
)

from backend.security import ApiProtectionMiddleware
app.add_middleware(ApiProtectionMiddleware)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

MODEL_LOCK = Lock()

MAX_IMAGE_SIZE = 5 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000


class OrderFeatures(BaseModel):

    price_inr: float = Field(gt=0)
    discount_pct: float = Field(ge=0, le=100)

    customer_tenure_days: int = Field(ge=0)

    num_previous_orders: int = Field(ge=0)
    num_previous_returns: int = Field(ge=0)

    delivery_distance_km: float = Field(ge=0)
    delivery_days: float = Field(ge=0)

    is_weekend_order: Literal[0, 1]

    rating_given: float | None = Field(
        default=None,
        ge=1,
        le=5,
    )

    product_category: Literal[
        "Apparel",
        "Electronics",
        "Home",
        "Footwear",
        "Beauty",
    ]

    payment_method: Literal[
        "COD",
        "Prepaid_Card",
        "Prepaid_UPI",
        "Wallet",
    ]


class ChatRequest(BaseModel):

    message: str = Field(
        min_length=1,
        max_length=2000,
    )

    order_features: OrderFeatures | None = None


@app.get("/")
def home():

    return {
        "name": "Flipkart Order Intelligence API",
        "version": "1.0.0",
        "status": "running",
        "documentation": "/docs",
        "project_type": "Educational demonstration",
    }


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "api": "FastAPI",
        "version": "1.0.0",
    }


@app.post("/api/return-risk")
def predict_return_risk(order: OrderFeatures):

    try:

        with MODEL_LOCK:

            result = check_return_risk(
                order.model_dump()
            )

        return {
            "success": True,
            "prediction": result,
            "disclaimer": (
                "Experimental model trained on synthetic "
                "order data. Scores are not guaranteed "
                "real-world return probabilities."
            ),
        }

    except ValueError as error:

        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail="Return-risk prediction failed.",
        ) from error


def process_image(file, classifier):

    try:

        content = file.file.read(
            MAX_IMAGE_SIZE + 1
        )

    finally:

        file.file.close()

    if not content:

        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty.",
        )

    if len(content) > MAX_IMAGE_SIZE:

        raise HTTPException(
            status_code=413,
            detail="Maximum image size is 5 MB.",
        )

    try:

        with Image.open(BytesIO(content)) as image:

            if image.format not in [
                "JPEG",
                "PNG",
                "WEBP",
            ]:

                raise HTTPException(
                    status_code=415,
                    detail="Use JPEG, PNG or WEBP images.",
                )

            if image.width * image.height > MAX_IMAGE_PIXELS:

                raise HTTPException(
                    status_code=413,
                    detail="Image dimensions are too large.",
                )

            image.verify()

    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        Image.DecompressionBombError,
    ) as error:

        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image.",
        ) from error

    try:

        with TemporaryDirectory() as directory:

            path = Path(directory) / "product_image"

            path.write_bytes(content)

            with MODEL_LOCK:

                result = classifier(str(path))

        return {
            "success": True,
            "prediction": result,
            "disclaimer": (
                "Predicted categories are suggestions. "
                "Model scores do not guarantee correctness."
            ),
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail="Image classification failed.",
        ) from error


@app.post("/api/classify-image")
def classify_image(file: UploadFile = File(...)):

    return process_image(
        file,
        classify_product_image,
    )


@app.post("/api/classify-fashion")
def classify_fashion(file: UploadFile = File(...)):

    return process_image(
        file,
        classify_fashion_image,
    )


@app.post("/api/chat")
def chat(request: ChatRequest):

    message = request.message.strip()

    if not message:

        raise HTTPException(
            status_code=422,
            detail="Message cannot be empty.",
        )

    order = (
        request.order_features.model_dump()
        if request.order_features is not None
        else None
    )

    try:

        with MODEL_LOCK:

            result = invoke(
                message=message,
                order_features=order,
            )

        return {
            "success": True,
            "intent": result["intent"],
            "response": result["answer"],
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail="Assistant request failed.",
        ) from error
    


@app.post("/api/explain-risk")
def explain_risk(order: OrderFeatures):

    try:

        with MODEL_LOCK:

            explanation = explain_return_risk(
                order.model_dump()
            )

        return {
            "success": True,
            "explanation": explanation,
        }

    except ValueError as error:

        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail="Return-risk explanation failed.",
        ) from error
    
from backend.metrics import router as metrics_router

app.include_router(metrics_router)



