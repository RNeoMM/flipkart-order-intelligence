
from pathlib import Path
import argparse
import json

import numpy as np
import torch

from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
)

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "product_classifier.pt"
SAMPLE_DIR = ROOT / "data" / "sample_images"
REPORT_DIR = ROOT.parent / "reports"

CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

RANDOM_STATE = 42
BATCH_SIZE = 32
HEAD_LR = 1e-3
FINETUNE_LR = 1e-4
HEAD_EPOCHS = 3
FINETUNE_EPOCHS = 3
INPUT_SIZE = 224

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

train_tf = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

test_tf = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def build_model():
    model = models.resnet18(
        weights=models.ResNet18_Weights.DEFAULT
    )

    for parameter in model.parameters():
        parameter.requires_grad = False

    model.fc = nn.Sequential(
        nn.Dropout(0.25),
        nn.Linear(
            model.fc.in_features,
            len(CLASS_NAMES),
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


def evaluate(model, loader):
    model.eval()

    actual = []
    predicted = []

    loss_fn = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            targets = labels.to(DEVICE)

            logits = model(images)
            loss = loss_fn(logits, targets)

            total_loss += loss.item() * labels.size(0)
            total_samples += labels.size(0)

            predictions = logits.argmax(dim=1)

            actual.extend(labels.tolist())
            predicted.extend(
                predictions.cpu().tolist()
            )

    return {
        "loss": total_loss / total_samples,
        "accuracy": float(
            accuracy_score(actual, predicted)
        ),
        "y": actual,
        "pred": predicted,
    }


def train_epochs(
    model,
    loader,
    val_loader,
    optimizer,
    epochs,
    stage,
    fine_tune=False,
):
    loss_fn = nn.CrossEntropyLoss()

    best_accuracy = -1.0
    best_weights = None
    history = []

    for epoch in range(1, epochs + 1):
        set_training_mode(model, fine_tune)

        total_loss = 0.0
        correct = 0
        total_samples = 0

        for batch, (images, labels) in enumerate(
            loader, start=1
        ):
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = loss_fn(logits, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)

            predictions = logits.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total_samples += labels.size(0)

            if batch % 100 == 0 or batch == len(loader):
                print(
                    f"{stage} | "
                    f"Epoch {epoch}/{epochs} | "
                    f"Batch {batch}/{len(loader)} | "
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

        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_weights = snapshot(model)

            print("Best validation model updated.")

    model.load_state_dict(best_weights)

    return best_accuracy, best_weights, history


def export_sample_images(raw_test):
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

    targets = raw_test.targets.numpy()
    samples = []

    for class_id, class_name in enumerate(CLASS_NAMES):
        index = int(
            np.where(targets == class_id)[0][0]
        )

        image = Image.fromarray(
            raw_test.data[index].numpy()
        )

        filename = (
            class_name.lower()
            .replace("/", "_")
            .replace(" ", "_")
        )

        path = SAMPLE_DIR / (
            f"{class_id:02d}_{filename}.png"
        )

        image.save(path)

        samples.append(
            str(path.relative_to(ROOT))
        )

    return samples


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke-test",
        action="store_true",
    )

    args = parser.parse_args()

    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)

    print("Device:", DEVICE)
    print("Batch size:", BATCH_SIZE)

    print("\nLoading Fashion-MNIST dataset...")

    train_ds = datasets.FashionMNIST(
        ROOT / "data",
        train=True,
        download=True,
        transform=train_tf,
    )

    val_base = datasets.FashionMNIST(
        ROOT / "data",
        train=True,
        download=False,
        transform=test_tf,
    )

    y = train_ds.targets.numpy()

    train_idx, val_idx = train_test_split(
        np.arange(len(y)),
        test_size=5000,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    if args.smoke_test:
        train_idx, _ = train_test_split(
            train_idx,
            train_size=512,
            stratify=y[train_idx],
            random_state=RANDOM_STATE,
        )

        val_idx, _ = train_test_split(
            val_idx,
            train_size=256,
            stratify=y[val_idx],
            random_state=RANDOM_STATE,
        )

    train_loader = DataLoader(
        Subset(train_ds, train_idx),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )

    val_loader = DataLoader(
        Subset(val_base, val_idx),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    print("\nTraining images:", len(train_idx))
    print("Validation images:", len(val_idx))

    print("\nLoading pretrained ResNet-18...")

    model = build_model().to(DEVICE)

    configure_training(model)

    total_parameters = sum(
        p.numel() for p in model.parameters()
    )

    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Total parameters:", total_parameters)
    print("Trainable parameters:", trainable_parameters)

    optimizer = torch.optim.Adam(
        model.fc.parameters(),
        lr=HEAD_LR,
    )

    print("\nTraining classification head...")

    before, head_weights, history = train_epochs(
        model,
        train_loader,
        val_loader,
        optimizer,
        epochs=1 if args.smoke_test else HEAD_EPOCHS,
        stage="Feature Extraction",
    )

    if args.smoke_test:
        print("\nSmoke test completed successfully.")
        print("Device:", DEVICE)
        print(f"Validation accuracy: {before:.4f}")
        print("No trained model or reports overwritten.")
        return

    fine_tuning_attempted = False
    fine_tuned = False

    final_accuracy = before
    best_weights = head_weights

    if before < 0.80:
        print("\nFine-tuning Layer 4...")

        fine_tuning_attempted = True

        configure_training(
            model,
            fine_tune=True,
        )

        optimizer = torch.optim.Adam(
            filter(
                lambda p: p.requires_grad,
                model.parameters(),
            ),
            lr=FINETUNE_LR,
        )

        after, fine_weights, fine_history = train_epochs(
            model,
            train_loader,
            val_loader,
            optimizer,
            epochs=FINETUNE_EPOCHS,
            stage="Fine-tuning",
            fine_tune=True,
        )

        history.extend(fine_history)

        if after > before:
            best_weights = fine_weights
            final_accuracy = after
            fine_tuned = True

    model.load_state_dict(best_weights)

    test_ds = datasets.FashionMNIST(
        ROOT / "data",
        train=False,
        download=True,
        transform=test_tf,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    print("\nEvaluating final model...")

    result = evaluate(model, test_loader)

    cm = confusion_matrix(
        result["y"],
        result["pred"],
        labels=list(range(len(CLASS_NAMES))),
    )

    report = classification_report(
        result["y"],
        result["pred"],
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    raw_test = datasets.FashionMNIST(
        ROOT / "data",
        train=False,
        download=False,
    )

    samples = export_sample_images(raw_test)

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    artifact = {
        "model_version": "2.0",
        "architecture": "resnet18",
        "state_dict": snapshot(model),
        "class_names": CLASS_NAMES,
        "input_size": INPUT_SIZE,
        "imagenet_mean": MEAN,
        "imagenet_std": STD,
        "fine_tuned": fine_tuned,
    }

    torch.save(artifact, MODEL_PATH)

    summary = {
        "model_version": "2.0",
        "architecture": "ResNet-18",
        "dataset": "Fashion-MNIST",
        "device": str(DEVICE),
        "batch_size": BATCH_SIZE,
        "train_size": len(train_idx),
        "val_size": len(val_idx),
        "test_size": len(test_ds),
        "feature_extraction_val_accuracy": before,
        "fine_tuning_required": fine_tuning_attempted,
        "fine_tuned": fine_tuned,
        "final_val_accuracy": final_accuracy,
        "test_accuracy": result["accuracy"],
        "test_loss": result["loss"],
        "macro_f1": report["macro avg"]["f1-score"],
        "weighted_f1": report["weighted avg"]["f1-score"],
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "training_history": history,
        "sample_images": samples,
    }

    (REPORT_DIR / "part2_metrics.json").write_text(
        json.dumps(summary, indent=2)
    )

    (REPORT_DIR / "part2_training_history.json").write_text(
        json.dumps(history, indent=2)
    )

    print("\nTraining completed successfully.")
    print("Device:", DEVICE)

    print(
        f"Best Validation Accuracy: "
        f"{final_accuracy:.2%}"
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
        result["y"],
        result["pred"],
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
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
