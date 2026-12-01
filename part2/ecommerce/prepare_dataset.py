
from pathlib import Path
from collections import Counter
from io import BytesIO
import argparse
import csv
import hashlib
import random

from datasets import load_dataset, Image as HFImage
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parent

CATEGORIES = {
    "Electronics": "electronics",
    "Furniture": "furniture",
    "Apparel & Accessories": "apparel",
    "Health & Beauty": "beauty",
    "Home & Garden": "home_garden",
    "Sporting Goods": "sports",
    "Toys & Games": "toys",
    "Office Supplies": "office_supplies",
    "Animals & Pet Supplies": "pet_supplies",
    "Hardware": "hardware",
}

RANDOM_STATE = 42
IMAGE_SIZE = 320


def load_split(split):
    dataset = load_dataset(
        "parquet",
        data_files={
            split: (
                "hf://datasets/Shopify/product-catalogue/"
                f"data/{split}-*.parquet"
            )
        },
        split=split,
        streaming=True,
        columns=[
            "product_title",
            "product_image",
            "ground_truth_category",
        ],
    )

    return dataset.cast_column(
        "product_image",
        HFImage(decode=False),
    )


def prepare_image(image_data):
    if not image_data or not image_data.get("bytes"):
        return None

    with Image.open(
        BytesIO(image_data["bytes"])
    ) as source:

        image = ImageOps.exif_transpose(source)
        image = image.convert("RGB")

        image.thumbnail(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.LANCZOS,
        )

        return image.copy()


def image_hash(image):
    content = (
        str(image.size).encode()
        + image.tobytes()
    )

    return hashlib.sha256(content).hexdigest()


def collect_images(
    source_split,
    assignments,
    output_dir,
    seen,
    records,
):
    dataset = load_split(source_split)

    counts = Counter()
    skipped = 0

    total_target = sum(
        len(slots)
        for slots in assignments.values()
    )

    print(f"\nReading Shopify {source_split} split...")

    for row in dataset:

        category = row.get("ground_truth_category")

        if not category:
            continue

        main_category = category.split(">")[0].strip()

        if main_category not in CATEGORIES:
            continue

        label = CATEGORIES[main_category]

        if counts[label] >= len(assignments[label]):
            continue

        try:
            image = prepare_image(
                row.get("product_image")
            )

            if image is None:
                skipped += 1
                continue

            digest = image_hash(image)

        except Exception:
            skipped += 1
            continue

        if digest in seen:
            skipped += 1
            continue

        destination = assignments[label][counts[label]]

        folder = output_dir / destination / label

        folder.mkdir(
            parents=True,
            exist_ok=True,
        )

        filename = f"{digest}.jpg"
        path = folder / filename

        image.save(
            path,
            format="JPEG",
            quality=90,
        )

        seen.add(digest)
        counts[label] += 1

        records.append({
            "path": str(path.relative_to(output_dir)),
            "category": main_category,
            "label": label,
            "source_split": source_split,
            "split": destination,
            "product_title": row.get("product_title"),
            "image_hash": digest,
        })

        total_saved = sum(counts.values())

        if total_saved % 50 == 0:
            print(
                f"Saved {total_saved}/{total_target} images",
                flush=True,
            )

        if total_saved >= total_target:
            break

    print(f"\n{source_split} collection results:")

    for label in assignments:
        print(
            f"{label}: "
            f"{counts[label]}/{len(assignments[label])}"
        )

    print("Skipped invalid or duplicate images:", skipped)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pilot",
        action="store_true",
    )

    args = parser.parse_args()

    train_target = 10 if args.pilot else 800
    val_target = 5 if args.pilot else 100
    test_target = 5 if args.pilot else 100

    output_dir = ROOT / "data" / (
        "shopify_pilot"
        if args.pilot
        else "shopify_products"
    )

    if output_dir.exists():
        raise FileExistsError(
            f"Output folder already exists: {output_dir}. "
            "Rename the existing folder before running again."
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    rng = random.Random(RANDOM_STATE)

    train_assignments = {}
    test_assignments = {}

    for label in CATEGORIES.values():

        slots = (
            ["train"] * train_target
            + ["val"] * val_target
        )

        rng.shuffle(slots)

        train_assignments[label] = slots
        test_assignments[label] = (
            ["test"] * test_target
        )

    seen = set()
    records = []

    print("Preparing Shopify product dataset...")
    print("Categories:", len(CATEGORIES))
    print("Pilot mode:", args.pilot)

    collect_images(
        "test",
        test_assignments,
        output_dir,
        seen,
        records,
    )

    collect_images(
        "train",
        train_assignments,
        output_dir,
        seen,
        records,
    )

    manifest_path = output_dir / "manifest.csv"

    fields = [
        "path",
        "category",
        "label",
        "source_split",
        "split",
        "product_title",
        "image_hash",
    ]

    with open(
        manifest_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )

        writer.writeheader()
        writer.writerows(records)

    summary = Counter(
        row["split"]
        for row in records
    )

    print("\nDataset preparation finished.")

    print("Training images:", summary["train"])
    print("Validation images:", summary["val"])
    print("Testing images:", summary["test"])
    print("Total images:", len(records))

    print("\nDataset saved at:")
    print(output_dir)

    print("\nManifest saved at:")
    print(manifest_path)


if __name__ == "__main__":
    main()

