
from pathlib import Path
import argparse
import json
import random

import torch
import pandas as pd

from torchvision.datasets import ImageFolder
from transformers import AutoProcessor, CLIPModel

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "shopify_products"
REPORT_DIR = ROOT.parent.parent / "reports"

MODEL_NAME = "openai/clip-vit-base-patch32"

BATCH_SIZE = 16
RANDOM_STATE = 42

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")


CATEGORY_PROMPTS = {
    "apparel": (
        "clothing, fashion accessories, shoes, "
        "shirts or dresses"
    ),
    "beauty": (
        "cosmetics, skincare, personal care "
        "or beauty products"
    ),
    "electronics": (
        "electronic devices, computers, smartphones, "
        "headphones or electronic components"
    ),
    "furniture": (
        "furniture, sofas, chairs, tables, "
        "beds or cabinets"
    ),
    "hardware": (
        "hardware tools, screws, bolts, "
        "power tools or building supplies"
    ),
    "home_garden": (
        "home decor, kitchenware, household goods "
        "or gardening products"
    ),
    "office_supplies": (
        "stationery, notebooks, pens, paper "
        "or office supplies"
    ),
    "pet_supplies": (
        "pet accessories, animal food, pet beds "
        "or animal care products"
    ),
    "sports": (
        "sporting goods, exercise equipment, "
        "sports accessories or fitness products"
    ),
    "toys": (
        "children's toys, board games, dolls, "
        "toy vehicles or play sets"
    ),
}


def select_indices(dataset, pilot=False):

    if not pilot:
        return list(range(len(dataset)))

    rng = random.Random(RANDOM_STATE)

    indices = []

    for class_id in range(len(dataset.classes)):

        candidates = [
            index
            for index, target in enumerate(dataset.targets)
            if target == class_id
        ]

        indices.extend(
            rng.sample(
                candidates,
                min(10, len(candidates)),
            )
        )

    rng.shuffle(indices)

    return indices


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pilot",
        action="store_true",
    )

    args = parser.parse_args()

    print("Device:", DEVICE)
    print("Model:", MODEL_NAME)
    print("Pilot mode:", args.pilot)

    dataset = ImageFolder(
        DATA_DIR / "val"
    )

    class_names = dataset.classes

    prompts = [
        "A product photograph of "
        + CATEGORY_PROMPTS[name]
        for name in class_names
    ]

    indices = select_indices(
        dataset,
        pilot=args.pilot,
    )

    print("Validation images:", len(indices))
    print("Product categories:", len(class_names))

    print("\nLoading CLIP model...")

    processor = AutoProcessor.from_pretrained(
        MODEL_NAME
    )

    model = CLIPModel.from_pretrained(
        MODEL_NAME
    ).to(DEVICE)

    model.eval()

    actual = []
    predicted = []
    top3_correct = 0

    records = []

    print("\nEvaluating product images...")

    with torch.inference_mode():

        for start in range(
            0,
            len(indices),
            BATCH_SIZE,
        ):

            batch_indices = indices[
                start:start + BATCH_SIZE
            ]

            images = []
            labels = []

            for index in batch_indices:

                image, label = dataset[index]

                images.append(
                    image.convert("RGB")
                )

                labels.append(label)

            inputs = processor(
                text=prompts,
                images=images,
                return_tensors="pt",
                padding=True,
                truncation=True,
            )

            inputs = {
                key: value.to(DEVICE)
                for key, value in inputs.items()
            }

            outputs = model(**inputs)

            probabilities = (
                outputs.logits_per_image
                .softmax(dim=1)
                .cpu()
            )

            scores, predictions = (
                probabilities.topk(3, dim=1)
            )

            for row, target in enumerate(labels):

                top_ids = predictions[row].tolist()

                actual.append(target)
                predicted.append(top_ids[0])

                if target in top_ids:
                    top3_correct += 1

                records.append({
                    "image_path": str(
                        Path(
                            dataset.samples[
                                batch_indices[row]
                            ][0]
                        ).relative_to(DATA_DIR)
                    ),
                    "actual": class_names[target],
                    "predicted": class_names[top_ids[0]],
                    "score": float(scores[row][0]),
                    "top3": [
                        class_names[i]
                        for i in top_ids
                    ],
                })

            print(
                f"Processed "
                f"{len(actual)}/{len(indices)} images",
                flush=True,
            )

    top1_accuracy = accuracy_score(
        actual,
        predicted,
    )

    top3_accuracy = (
        top3_correct / len(actual)
    )

    macro_f1 = f1_score(
        actual,
        predicted,
        labels=list(range(len(class_names))),
        average="macro",
        zero_division=0,
    )

    cm = confusion_matrix(
        actual,
        predicted,
        labels=list(range(len(class_names))),
    )

    report = classification_report(
        actual,
        predicted,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    print("\nCLIP evaluation completed.")

    print(
        f"Top-1 Accuracy: {top1_accuracy:.2%}"
    )

    print(
        f"Top-3 Accuracy: {top3_accuracy:.2%}"
    )

    print(f"Macro F1: {macro_f1:.4f}")

    print("\nClassification Report:")

    print(classification_report(
        actual,
        predicted,
        labels=list(range(len(class_names))),
        target_names=class_names,
        zero_division=0,
    ))

    print("\nConfusion Matrix:")
    print(cm)

    if args.pilot:
        print(
            "\nPilot completed. "
            "No final reports overwritten."
        )
        return

    summary = {
        "model": MODEL_NAME,
        "method": "zero-shot classification",
        "dataset": "Shopify Product Catalogue",
        "split": "validation",
        "device": str(DEVICE),
        "images": len(actual),
        "class_names": class_names,
        "prompts": prompts,
        "top1_accuracy": float(top1_accuracy),
        "top3_accuracy": float(top3_accuracy),
        "macro_f1": float(macro_f1),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    (REPORT_DIR / "clip_validation_metrics.json").write_text(
        json.dumps(summary, indent=2)
    )

    pd.DataFrame(records).to_csv(
        REPORT_DIR / "clip_validation_predictions.csv",
        index=False,
    )

    print("\nReports saved successfully.")
    print("Existing trained models remain unchanged.")


if __name__ == "__main__":
    main()
