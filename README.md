# Flipkart Order Intelligence & Support Assistant

A single end-to-end support system combining:

1. **Part 1:** return-risk scoring with a deterministic 6,000-row order dataset, Logistic Regression analysis, tuned Random Forest, threshold calibration, feature/permutation importance, and subgroup analysis.
2. **Part 2:** Fashion-MNIST product-image classification using the required **pretrained ResNet-18 transfer-learning pattern**. The training script downloads the canonical dataset and ImageNet weights when internet is available.
3. **Part 3:** a LangGraph support agent with grounded policy retrieval, real model tools, deterministic `MOCK_LLM`, prompt-injection filtering, groundedness refusal, conversational state, and a Streamlit frontend.

The code in this repository is newly authored for this brief. It is not copied from the earlier HOG/synthetic prototype. The assignment's required public Fashion-MNIST source is used directly by `part2/train_classifier.py`; no synthetic dataset is substituted in the submission training path.

> **Important environment note:** this build environment has outbound network access disabled, so I could not honestly download Fashion-MNIST or pretrained ImageNet weights here. Part 1 is fully trained and verified locally. Part 2 is submission-ready and is designed to be run once in Google Colab/Kaggle/a normal internet-enabled Python environment. Do **not** claim a Part 2 score until that real run has completed. This avoids fabricating an acceptance result.

## Repository layout

```text
.
├── part1/
│   ├── generate_orders.py
│   ├── orders_dataset.csv
│   ├── train_return_risk.py
│   └── models/
│       ├── return_risk_model.pkl
│       └── return_risk_metadata.json
├── part2/
│   ├── train_classifier.py
│   ├── inference.py
│   ├── requirements.txt
│   ├── data/sample_images/        # created after real Fashion-MNIST run
│   └── models/product_classifier.pt # created after real Fashion-MNIST run
├── part3/
│   ├── agent.py
│   ├── tools.py
│   ├── retrieval.py
│   ├── evaluate_retrieval.py
│   ├── data/
│   │   ├── policy_kb.json
│   │   └── retrieval_eval.json
│   └── transcripts/
├── frontend/app.py
├── reports/
└── requirements.txt
```

## Part 1 — verified local results

The generator is copied from the brief exactly, including `np.random.default_rng(42)` and all fixed category/payment distributions.

Run:

```bash
python part1/generate_orders.py
python part1/train_return_risk.py
```

Verified output:

| Measure | Result |
|---|---:|
| Rows | 6,000 |
| Columns | 13 |
| Return rate | 22.75% |
| Missing `rating_given` | 13.05% |
| Missing rating — COD | 22.831% |
| Missing rating — non-COD | 6.059% |
| Dummy accuracy | 77.25% |
| Dummy F1 for class 1 | 0.000 |
| Logistic ROC-AUC | 0.6253 |
| Logistic F1 @ 0.50 | 0.3921 |
| Logistic best threshold | 0.44 |
| Logistic recall @ best threshold | 75.82% |
| Logistic precision @ best threshold | 28.01% |
| Random Forest best params | `max_depth=6`, `n_estimators=100` |
| Random Forest CV ROC-AUC | 0.6178 |
| Random Forest test ROC-AUC | 0.6143 |
| `t*_rf` | 0.47 |
| Random Forest F1 @ `t*_rf` | 0.4030 |
| Random Forest recall @ `t*_rf` | 58.61% |
| Random Forest precision @ `t*_rf` | 30.71% |

### Missingness classification

`rating_given` is **MAR (missing at random conditional on observed `payment_method`)**. The generator uses a 22% missing probability for COD and 6% for non-COD orders, producing measured missingness of **22.831% vs 6.059%**. Therefore the missingness is not MCAR; it also is not MNAR because the generator does not condition missingness on the unobserved rating value itself.

### Honest evaluation

The DummyClassifier demonstrates the classic **high-accuracy, zero-recall trap**: it gets 77.25% accuracy simply by predicting the majority class every time, but its F1 for returned orders is zero. The useful comparison is therefore against a baseline and with business-aligned metrics such as recall, precision, F1 and ROC-AUC rather than accuracy alone.

### Threshold trade-off

The Logistic Regression default recall is 57.88%. At the F1-maximising threshold of 0.44, recall rises to 75.82% — a **17.95 percentage-point increase** — while precision falls from 29.64% to 28.01%. This intentionally accepts more false positives in exchange for catching more orders that are actually returned.

### Random Forest explainability

The impurity-based top five are:

1. `payment_method_COD`
2. `price_inr`
3. `customer_tenure_days`
4. `delivery_distance_km`
5. `discount_pct`

`payment_method_COD` is expected to matter because COD has a direct positive coefficient in the seeded return-generating process. Price matters because the generator gives higher-priced orders a positive contribution to return probability. Customer tenure matters because the generator applies a tenure-related adjustment. Discount can shift the synthetic return probability, while delivery distance appears in the impurity ranking despite not being part of the actual return-generating equation — a useful example of why tree impurity importance should be checked with permutation importance.

The permutation comparison shows the strongest real signal at the raw-feature level comes from `payment_method` (mean ROC-AUC drop about **0.0950**), followed by `price_inr` (**0.0098**) and `num_previous_returns` (**0.0075**). `customer_tenure_days` and `discount_pct` have negative mean drops in this held-out permutation run. A continuous variable can be overrated by impurity importance because a tree has many possible split points on a high-cardinality numeric column and can accumulate split-gain credit from noise.

### Subgroup/root-cause result

The weakest clearly identified subgroup in the saved run is **Prepaid_Card**, with recall **6.12%** and precision **25.00%**, versus overall recall **58.61%** and precision **30.71%** at `t*_rf`. A concrete next step is to evaluate a **Prepaid_Card-specific decision threshold** on a validation split, chosen to recover recall while monitoring precision, rather than using the global 0.47 threshold for every payment method.

### Saved artifact and risk buckets

`part1/models/return_risk_model.pkl` is the fitted **tuned Random Forest pipeline**, not Logistic Regression. Part 3 calls its real `predict_proba` output. The saved `t*_rf` is **0.47**; the current bucket policy is:

- Low: probability `< 0.47`
- Medium: `0.47 <= probability < 0.62`
- High: probability `>= 0.62`

The high cut is `t*_rf + 0.15`.

## Part 2 — real Fashion-MNIST transfer learning

This part deliberately uses the required source and architecture instead of the previous synthetic HOG workaround.

### Training environment

On an internet-enabled machine:

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
python part2/train_classifier.py
```

The script uses:

- Fashion-MNIST: 60,000 training images + 10,000 untouched test images.
- Stratified validation split: 55,000 train / 5,000 validation / 10,000 test.
- Grayscale replicated to 3 channels.
- Resize: **224×224**, matching ResNet-18.
- ImageNet mean/std normalization.
- Pretrained `ResNet18_Weights.DEFAULT`.
- Frozen backbone with a new 10-class classifier head.
- Adam, learning rate `1e-3`, batch size `128`.
- If validation accuracy is below 80%, `layer4` is unfrozen while earlier layers stay frozen and Adam uses `1e-4`.

The script saves the real model to `part2/models/product_classifier.pt`, exports one real test image per class into `part2/data/sample_images/`, and writes evaluation results to `reports/part2_metrics.json`.

**Do not invent the final accuracy/confusion matrix.** They must come from the actual Fashion-MNIST run. The code itself prints and saves the full 10×10 confusion matrix and per-class precision/recall.

## Part 3 — support agent

The policy KB contains 14 short documents and is chunked sentence-wise. The preferred retrieval stack is:

- `sentence-transformers` with `all-MiniLM-L6-v2`
- FAISS inner-product index over normalized embeddings

For environments where those optional packages/model weights are unavailable, the local demo falls back to TF-IDF so the frontend can still be exercised. A graded submission should install the listed packages and build the real sentence-transformer + FAISS index.

The graph contains four required nodes:

1. intent
2. retrieval
3. tools
4. response

It has conditional routing after the intent node. `MOCK_LLM` is deterministic and uses zero API keys/network calls.

### 4S + role prompt

The response prompt is annotated as:

- **Specific:** answer only from retrieved policy or real tool output.
- **Short:** keep customer responses concise.
- **Surround:** use the supplied evidence as the answer context.
- **Single:** emit one structured JSON object.
- **Role:** Flipkart support assistant.

The intent examples included in the prompt route footwear-return questions to `policy`, return-probability questions to `return_risk`, and product-photo questions to `product_category`.

### Guardrails

Input-side injection patterns such as `ignore previous instructions`, `ignore all rules`, and `pretend you are` are blocked. Policy answers require a retrieval score of at least **0.30**; otherwise the response explicitly refuses to fabricate an answer and prints the best score and threshold.

### Retrieval evaluation

Run:

```bash
cd part3
python evaluate_retrieval.py
```

Precision@3 and Recall@3 are calculated at the **document level** after deduplicating chunk parent IDs. The six evaluation queries and their document-level answer keys are in `part3/data/retrieval_eval.json`.

## Frontend

After Part 1 is available, the UI can already run in mock mode:

```bash
pip install -r requirements.txt
streamlit run frontend/app.py
```

The sidebar collects the same Part 1 features, and the chat interface routes policy and risk questions through the agent. After the real Part 2 training run, committed sample images can also be classified by the image tool.

## Git workflow required by the brief

The repository history is intentionally built around a feature branch with two commits followed by a merge into `main`:

```bash
git checkout -b feature/support-agent
git add .
git commit -m "feat: add support agent foundation"
# make the second feature commit
git add .
git commit -m "feat: add frontend and evaluation"
git checkout main
git merge --no-ff feature/support-agent -m "merge: support agent feature"
git log --graph --all --decorate --oneline
```

For the final repository, make the merge commit visible on GitHub. Do not squash the feature branch into one commit.

## Originality / plagiarism

The implementation is authored specifically for this project and uses the brief only as the specification. No copied repository code is being presented as original work. However, no tool can guarantee how an institution's plagiarism detector will score code; review the repository yourself and understand the implementation before submission.

## Final submission checklist

- [x] Part 1 exact 6,000-row generator and CSV
- [x] Part 1 trained Random Forest artifact
- [x] Part 1 threshold calibration and subgroup reports
- [x] Part 3 policy KB, RAG code, tools, guardrails and agent graph
- [x] Streamlit frontend
- [x] 8 transcript files
- [ ] Run real Fashion-MNIST Part 2 once online
- [ ] Commit `part2/models/product_classifier.pt`
- [ ] Commit at least 5 real test PNGs under `part2/data/sample_images/`
- [ ] Run retrieval evaluation with sentence-transformers + FAISS
- [ ] Create two feature commits on a branch and merge with `--no-ff`
- [ ] Push the single public GitHub repository URL

## Branch workflow

This repository keeps a visible feature branch and merge commit for the assignment workflow.

## Demo status

Part 1 is trained locally; Part 2 must be run against real Fashion-MNIST in an internet-enabled environment before final submission.
