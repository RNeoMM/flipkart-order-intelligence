# Product-category transcript

**User:** What category is this product photo?

**Intent:** `product_category`

**Tool:** `classify_product_image`

**Input:** a committed PNG under `part2/data/sample_images/`.

**Expected output after Part 2 training:** the label and confidence come directly from `models/product_classifier.pt`; this transcript is intentionally not assigned a fabricated confidence before the real Fashion-MNIST model is trained.
