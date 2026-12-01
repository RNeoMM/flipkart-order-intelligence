
from pathlib import Path
from functools import lru_cache

import torch

from PIL import Image, ImageOps
from torch import nn
from torchvision import models, transforms


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "ecommerce_classifier.pt"

DISPLAY_NAMES = {
    "apparel": "Apparel & Accessories",
    "beauty": "Health & Beauty",
    "electronics": "Electronics",
    "furniture": "Furniture",
    "hardware": "Hardware",
    "home_garden": "Home & Garden",
    "office_supplies": "Office Supplies",
    "pet_supplies": "Pet Supplies",
    "sports": "Sporting Goods",
    "toys": "Toys & Games",
}


@lru_cache(maxsize=1)
def load_model(path, modified_time):

    bundle = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    class_names = bundle["class_names"]
    input_size = bundle["input_size"]

    model = models.resnet18(weights=None)

    model.fc = nn.Sequential(
        nn.Dropout(0.25),
        nn.Linear(
            model.fc.in_features,
            len(class_names),
        ),
    )

    model.load_state_dict(bundle["state_dict"])
    model.eval()

    preprocess = transforms.Compose([
        transforms.Resize(
            (input_size, input_size)
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            bundle["imagenet_mean"],
            bundle["imagenet_std"],
        ),
    ])

    return model, preprocess, class_names


def classify_product_image(
    image_path: str,
    model_path=None,
) -> dict:

    path = Path(
        model_path or MODEL_PATH
    ).resolve()

    if not path.is_file():
        raise FileNotFoundError(
            "E-commerce classifier model not found."
        )

    model, preprocess, class_names = load_model(
        str(path),
        path.stat().st_mtime_ns,
    )

    with Image.open(image_path) as image:

        image = ImageOps.exif_transpose(image)
        image = image.convert("RGB")

        x = preprocess(image).unsqueeze(0)

    with torch.inference_mode():

        logits = model(x)

        probabilities = torch.softmax(
            logits,
            dim=1,
        )[0]

    sorted_indices = torch.argsort(
        probabilities,
        descending=True,
    ).tolist()

    all_probs = {
        DISPLAY_NAMES.get(
            class_names[i],
            class_names[i],
        ): float(probabilities[i])
        for i in sorted_indices
    }

    top_predictions = [
        {
            "label": DISPLAY_NAMES.get(
                class_names[i],
                class_names[i],
            ),
            "confidence": float(probabilities[i]),
        }
        for i in sorted_indices[:3]
    ]

    class_id = sorted_indices[0]

    label = DISPLAY_NAMES.get(
        class_names[class_id],
        class_names[class_id],
    )

    return {
        "label": label,
        "raw_label": class_names[class_id],
        "class_id": class_id,
        "confidence": float(probabilities[class_id]),
        "top_predictions": top_predictions,
        "all_probs": all_probs,
    }
