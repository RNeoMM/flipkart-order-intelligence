
from collections import Counter
from datasets import load_dataset


def main():
    print("Connecting to Shopify Product Catalogue...")

    dataset = load_dataset(
        "parquet",
        data_files={
            "train": (
                "hf://datasets/Shopify/product-catalogue/"
                "data/train-*.parquet"
            )
        },
        split="train",
        streaming=True,
        columns=[
            "product_title",
            "ground_truth_category",
        ],
    )

    categories = Counter()

    print("\nSample products:\n")

    for index, row in enumerate(dataset.take(1000)):
        category = row["ground_truth_category"]

        if not category:
            continue

        main_category = category.split(">")[0].strip()

        categories[main_category] += 1

        if index < 10:
            print("Product:", row["product_title"])
            print("Category:", category)
            print()

    print("\nCategory distribution in inspected sample:")

    for category, count in categories.most_common():
        print(f"{category}: {count}")

    print("\nDataset inspection completed successfully.")


if __name__ == "__main__":
    main()
