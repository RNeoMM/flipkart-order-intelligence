
from pathlib import Path
import argparse
import json
import random
import shutil

import numpy as np
import torch

from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
)


ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data" / "shopify_products"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT.parent.parent / "reports"
SAMPLE_DIR = ROOT / "sample_images"

MODEL_PATH = MODEL_DIR / "ecommerce_classifier.pt"
CHECKPOINT_PATH = MODEL_DIR / "best_checkpoint.pt"

RANDOM_STATE = 42
BATCH_SIZE = 32
INPUT_SIZE = 224

HEAD_EPOCHS = 3
FINETUNE_EPOCHS = 3

HEAD_LR = 1e-3
FINETUNE_LR = 1e-4

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")


train_tf = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ColorJitter(
        brightness=0.1,
        contrast=0.1,
        saturation=0.1,
    ),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

test_tf = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def build_model(num_classes):
    model = models.resnet18(
        weights=models.ResNet18_Weights.DEFAULT
    )

    model.fc = nn.Sequential(
        nn.Dropout(0.25),
        nn.Linear(
            model.fc.in_features,
            num_classes,
        ),
    )

    return model


def configure_training(model, fine_tune=False):
    for parameter in model.parameters():
        parameter.requires_grad = False

    for parameter in model.fc.parameters():
        parameter.requires_grad = True

    if fine_tune:
        for parameter in model.layer4.parameters():
            parameter.requires_grad = True


def set_training_mode(model, fine_tune=False):
    model.eval()
    model.fc.train()

    if fine_tune:
        model.layer4.train()


def snapshot(model):
    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }


def balanced_subset(dataset, per_class):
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
                min(per_class, len(candidates)),
            )
        )

    return Subset(dataset, indices)


def evaluate(model, loader):
    model.eval()

    loss_fn = nn.CrossEntropyLoss()

    actual = []
    predicted = []

    total_loss = 0.0
    total_samples = 0

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(DEVICE)
            targets = labels.to(DEVICE)

            logits = model(images)
            loss = loss_fn(logits, targets)

            total_loss += loss.item() * labels.size(0)
            total_samples += labels.size(0)

            predictions = logits.argmax(dim=1)

            actual.extend(labels.tolist())
            predicted.extend(predictions.cpu().tolist())

    return {
        "loss": total_loss / total_samples,
        "accuracy": float(
            accuracy_score(actual, predicted)
        ),
        "actual": actual,
        "predicted": predicted,
    }


def make_artifact(model, class_names, best):
    return {
        "model_version": "1.0",
        "architecture": "resnet18",
        "dataset": "Shopify Product Catalogue",
        "state_dict": snapshot(model),
        "class_names": class_names,
        "class_to_idx": {
            name: index
            for index, name in enumerate(class_names)
        },
        "input_size": INPUT_SIZE,
        "image_mode": "RGB",
        "imagenet_mean": MEAN,
        "imagenet_std": STD,
        "best_validation_accuracy": best["accuracy"],
        "best_stage": best["stage"],
        "best_epoch": best["epoch"],
    }


def train_stage(
    model,
    train_loader,
    val_loader,
    optimizer,
    epochs,
    stage,
    class_names,
    best,
    history,
    fine_tune=False,
    smoke_test=False,
):
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
        set_training_mode(model, fine_tune)

        total_loss = 0.0
        correct = 0
        total_samples = 0

        for batch, (images, labels) in enumerate(
            train_loader,
            start=1,
        ):
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = loss_fn(logits, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)

            correct += (
                logits.argmax(dim=1) == labels
            ).sum().item()

            total_samples += labels.size(0)

            if batch % 25 == 0 or batch == len(train_loader):
                print(
                    f"{stage} | "
                    f"Epoch {epoch}/{epochs} | "
                    f"Batch {batch}/{len(train_loader)} | "
                    f"Loss: {total_loss / total_samples:.4f}",
                    flush=True,
                )

        train_loss = total_loss / total_samples
        train_accuracy = correct / total_samples

        validation = evaluate(model, val_loader)

        val_accuracy = validation["accuracy"]
        val_loss = validation["loss"]

        history.append({
            "stage": stage,
            "epoch": epoch,
            "train_loss": float(train_loss),
            "train_accuracy": float(train_accuracy),
            "val_loss": float(val_loss),
            "val_accuracy": float(val_accuracy),
        })

        print(
            f"Epoch {epoch}/{epochs} completed | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Accuracy: {train_accuracy:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Accuracy: {val_accuracy:.4f}",
            flush=True,
        )

        if val_accuracy > best["accuracy"]:
            best.update({
                "accuracy": val_accuracy,
                "weights": snapshot(model),
                "stage": stage,
                "epoch": epoch,
            })

            if not smoke_test:
                MODEL_DIR.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                torch.save(
                    make_artifact(
                        model,
                        class_names,
                        best,
                    ),
                    CHECKPOINT_PATH,
                )

            print("Best validation model updated.")

    model.load_state_dict(best["weights"])


def export_samples(dataset):
    SAMPLE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    exported = []

    for class_id, class_name in enumerate(dataset.classes):
        source_path = next(
            path
            for path, target in dataset.samples
            if target == class_id
        )

        destination = SAMPLE_DIR / f"{class_name}.jpg"

        shutil.copy2(
            source_path,
            destination,
        )

        exported.append(
            str(destination.relative_to(ROOT))
        )

    return exported


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke-test",
        action="store_true",
    )

    args = parser.parse_args()

    random.seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    torch.manual_seed(RANDOM_STATE)

    print("Device:", DEVICE)
    print("Batch size:", BATCH_SIZE)
    print("Smoke test:", args.smoke_test)

    print("\nLoading Shopify product images...")

    train_dataset = datasets.ImageFolder(
        DATA_DIR / "train",
        transform=train_tf,
    )

    val_dataset = datasets.ImageFolder(
        DATA_DIR / "val",
        transform=test_tf,
    )

    class_names = train_dataset.classes

    assert train_dataset.class_to_idx == val_dataset.class_to_idx
    assert len(class_names) == 10

    print("\nProduct categories:")

    for index, name in enumerate(class_names):
        print(f"{index}: {name}")

    if args.smoke_test:
        train_data = balanced_subset(
            train_dataset,
            per_class=8,
        )

        val_data = balanced_subset(
            val_dataset,
            per_class=4,
        )
    else:
        train_data = train_dataset
        val_data = val_dataset

    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_data,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    print("\nTraining images:", len(train_data))
    print("Validation images:", len(val_data))

    print("\nLoading pretrained ResNet-18...")

    model = build_model(
        len(class_names)
    ).to(DEVICE)

    best = {
        "accuracy": -1.0,
        "weights": None,
        "stage": None,
        "epoch": None,
    }

    history = []

    configure_training(model)

    print(
        "Total parameters:",
        sum(p.numel() for p in model.parameters()),
    )

    print(
        "Trainable parameters:",
        sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        ),
    )

    optimizer = torch.optim.Adam(
        model.fc.parameters(),
        lr=HEAD_LR,
    )

    print("\nTraining classification head...")

    train_stage(
        model,
        train_loader,
        val_loader,
        optimizer,
        epochs=1 if args.smoke_test else HEAD_EPOCHS,
        stage="Feature Extraction",
        class_names=class_names,
        best=best,
        history=history,
        smoke_test=args.smoke_test,
    )

    head_accuracy = best["accuracy"]

    print(
        f"\nBest head validation accuracy: "
        f"{head_accuracy:.2%}"
    )

    print("\nFine-tuning ResNet-18 Layer 4...")

    configure_training(
        model,
        fine_tune=True,
    )

    print(
        "Fine-tuning trainable parameters:",
        sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        ),
    )

    optimizer = torch.optim.Adam([
        {
            "params": model.layer4.parameters(),
            "lr": FINETUNE_LR,
        },
        {
            "params": model.fc.parameters(),
            "lr": FINETUNE_LR * 3,
        },
    ])

    train_stage(
        model,
        train_loader,
        val_loader,
        optimizer,
        epochs=1 if args.smoke_test else FINETUNE_EPOCHS,
        stage="Fine-tuning",
        class_names=class_names,
        best=best,
        history=history,
        fine_tune=True,
        smoke_test=args.smoke_test,
    )

    print("\nSelected stage:", best["stage"])

    print(
        f"Best validation accuracy: "
        f"{best['accuracy']:.2%}"
    )

    if args.smoke_test:
        print("\nSmoke test completed successfully.")
        print("No final models or reports overwritten.")
        return

    model.load_state_dict(best["weights"])

    test_dataset = datasets.ImageFolder(
        DATA_DIR / "test",
        transform=test_tf,
    )

    assert (
        train_dataset.class_to_idx
        == test_dataset.class_to_idx
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    print("\nEvaluating selected model on test data...")

    result = evaluate(model, test_loader)

    labels = list(range(len(class_names)))

    cm = confusion_matrix(
        result["actual"],
        result["predicted"],
        labels=labels,
    )

    report = classification_report(
        result["actual"],
        result["predicted"],
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    artifact = make_artifact(
        model,
        class_names,
        best,
    )

    torch.save(
        artifact,
        MODEL_PATH,
    )

    samples = export_samples(val_dataset)

    summary = {
        "model_version": "1.0",
        "architecture": "ResNet-18",
        "dataset": "Shopify Product Catalogue",
        "device": str(DEVICE),
        "image_mode": "RGB",
        "class_names": class_names,
        "class_to_idx": train_dataset.class_to_idx,
        "train_size": len(train_dataset),
        "val_size": len(val_dataset),
        "test_size": len(test_dataset),
        "head_validation_accuracy": head_accuracy,
        "best_validation_accuracy": best["accuracy"],
        "best_stage": best["stage"],
        "best_epoch": best["epoch"],
        "test_accuracy": result["accuracy"],
        "test_loss": result["loss"],
        "macro_f1": report["macro avg"]["f1-score"],
        "weighted_f1": report["weighted avg"]["f1-score"],
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "training_history": history,
        "sample_images": samples,
    }

    (REPORT_DIR / "ecommerce_metrics.json").write_text(
        json.dumps(summary, indent=2)
    )

    (REPORT_DIR / "ecommerce_training_history.json").write_text(
        json.dumps(history, indent=2)
    )

    print("\nTraining completed successfully.")

    print(
        f"Head Validation Accuracy: "
        f"{head_accuracy:.2%}"
    )

    print(
        f"Best Validation Accuracy: "
        f"{best['accuracy']:.2%}"
    )

    print(
        f"Test Accuracy: "
        f"{result['accuracy']:.2%}"
    )

    print(
        f"Macro F1: "
        f"{report['macro avg']['f1-score']:.4f}"
    )

    print("\nClassification Report:")

    print(classification_report(
        result["actual"],
        result["predicted"],
        labels=labels,
        target_names=class_names,
        zero_division=0,
    ))

    print("Confusion Matrix:")
    print(cm)

    print("\nModel saved at:")
    print(MODEL_PATH)

    print("\nReports saved at:")
    print(REPORT_DIR)


if __name__ == "__main__":
    main()
