
from pathlib import Path
from functools import lru_cache

import torch

from PIL import Image
from torch import nn
from torchvision import models, transforms


ROOT = Path(__file__).resolve().parent

MODEL_PATH = (
    ROOT / "models" / "product_classifier.pt"
)


@lru_cache(maxsize=1)
def _load_model(path, modified_time):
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

    model.load_state_dict(
        bundle["state_dict"]
    )

    model.eval()

    preprocess = transforms.Compose([
        transforms.Grayscale(
            num_output_channels=3
        ),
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
            "Product classifier model not found. "
            "Train the model before running inference."
        )

    model, preprocess, class_names = _load_model(
        str(path),
        path.stat().st_mtime_ns,
    )

    with Image.open(image_path) as image:
        image = image.convert("L")

        x = preprocess(image).unsqueeze(0)

    with torch.inference_mode():
        logits = model(x)

        probabilities = torch.softmax(
            logits,
            dim=1,
        )[0]

    class_id = int(probabilities.argmax())

    all_probs = {
        name: float(probabilities[index])
        for index, name in enumerate(class_names)
    }

    return {
        "label": class_names[class_id],
        "class_id": class_id,
        "confidence": float(
            probabilities[class_id]
        ),
        "all_probs": all_probs,
    }
