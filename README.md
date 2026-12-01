# Flipkart Order Intelligence & Support Assistant

An independent, full-stack AI/ML portfolio project that combines return-risk scoring, product image classification, explainable AI and retrieval-augmented customer support in one interactive web application. It is a demonstration, not an official Flipkart product or policy service.

**Status:** Local React/FastAPI application and Linux AMD64 Docker deployment verified. Public hosting is not yet available.

## Features

| Module | Implementation |
| --- | --- |
| Return Risk | Random Forest with feature engineering, validation-selected decision threshold and three risk bands |
| Explainable AI | SHAP TreeExplainer, grouped feature contributions, prediction reconstruction and global importance |
| Product Classifier | ResNet-18 transfer learning on ten e-commerce categories |
| Fashion Classifier | Separate Fashion-MNIST ResNet-18 classifier |
| AI Assistant | LangGraph intent routing, semantic policy retrieval, optional Gemini generation and local fallback |
| Model Metrics | Actual evaluation reports, confusion matrix, ROC/PR curves and feature importance |
| Architecture & Demo | System overview and guided walkthrough for reviewers |

## Architecture

```mermaid
flowchart TD
    UI[React + Vite] <-->|HTTP / JSON / multipart| API[FastAPI]
    API --> RF[Feature engineering + Random Forest]
    RF --> SHAP[SHAP TreeExplainer]
    API --> CV[ResNet-18 classifiers]
    API --> AG[LangGraph assistant]
    AG --> RF
    AG --> RAG[Sentence Transformers + FAISS]
    RAG --> KB[Demo policy knowledge base]
    AG --> GEN[Optional Gemini or local response]
    API --> MET[Saved evaluation reports]
```

The Docker image builds the frontend and serves it together with the backend on one origin. The default container runs on CPU and does not require a Gemini API key.

## Model evaluation

### Return-risk model V3.0

The dataset contains 6,000 synthetic orders, split into 3,600 training, 1,200 validation and 1,200 test records using stratification and random state 42. The Random Forest uses 200 trees, maximum depth 6 and balanced class weights. Its classification threshold of 0.43 was selected on validation data; the high-risk band begins at 0.58.

| Test metric | Value |
| --- | ---: |
| ROC-AUC | 0.6284 |
| Average precision | 0.3229 |
| F1 score | 0.4015 |
| Recall | 78.02% |
| Precision | 27.03% |
| Accuracy | 47.08% |
| Balanced accuracy | 58.00% |
| Specificity | 37.97% |
| Majority-class baseline accuracy | 77.25% |

Confusion matrix (rows = actual, columns = predicted; class order = not returned, returned):

| | Not returned | Returned |
| --- | ---: | ---: |
| Not returned | 352 | 575 |
| Returned | 60 | 213 |

The test set has a 22.75% return rate. This operating point identifies many returns but generates many false alerts. The model has modest discrimination and is not suitable for real business decisions. Scores are not calibrated return probabilities. The original test split was reconstructed and previously inspected during development; these results are retrospective, not a fresh independent evaluation.

### Explainability

SHAP explains all 23 transformed features, aggregated into 16 groups. Global explanations were calculated across all 1,200 test orders, with maximum reconstruction error approximately 1.05 × 10^-15. Payment method was the largest mean absolute grouped contribution (7.154 percentage points). SHAP and impurity-based importance explain model behavior, not causal relationships.

### Computer vision

Previously recorded held-out evaluation results:

| Model | Test accuracy | Macro F1 |
| --- | ---: | ---: |
| Fashion-MNIST ResNet-18 | 87.2% | 0.8714 |
| E-commerce ResNet-18 | 49.1% | 0.4805 |

The Fashion-MNIST model is designed for grayscale fashion images; use the separate e-commerce classifier for ordinary product photos. The e-commerce classifier is experimental, and its predictions should be checked by a human. Its training categories and policy categories are separate taxonomies.

## Run locally with Docker

From the repository root, with Docker running:

```bash
docker build --platform linux/amd64 -t order-intelligence:demo .
docker run --rm --platform linux/amd64 \
  --name order-intelligence-demo \
  -p 127.0.0.1:7860:7860 \
  -e GEMINI_ENABLED=0 \
  order-intelligence:demo
```

Open <http://localhost:7860/>. API documentation is at <http://localhost:7860/docs>. On Apple Silicon, this targets the AMD64 Linux architecture using emulation. The first policy-retrieval request may download a public embedding model; network access may be needed. See [DEPLOYMENT.md](DEPLOYMENT.md) for more details.

## Developer workflow

Use Python 3.12 and Node.js. Create a virtual environment and install the requirements appropriate to your platform; the Docker configuration is the reference Linux CPU build.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m pip check
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

In a separate terminal:

```bash
cd frontend-react
npm ci
printf 'VITE_API_URL=http://127.0.0.1:8000\n' > .env.local
npm run dev
```

Open <http://localhost:5173/>. Saved model files and evaluation reports are required. Do not blindly upgrade model libraries; serialized models can be version-sensitive. For Linux, use the pinned CPU dependencies in the Dockerfile.

For optional Gemini generation, copy `.env.example` to `.env`, configure a private server-side API key and set `GEMINI_ENABLED=1`. Keep Gemini disabled for unrestricted public demonstrations unless quota and abuse controls are sufficient. Never put keys in frontend environment variables, commits or image build arguments.

## API reference

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | Server availability |
| POST | `/api/return-risk` | Order risk score |
| POST | `/api/explain-risk` | SHAP explanation |
| POST | `/api/classify-image` | E-commerce image classification |
| POST | `/api/classify-fashion` | Fashion image classification |
| POST | `/api/chat` | Risk or policy assistant |
| GET | `/api/model-metrics` | Evaluation and importance reports |

Example:

```bash
curl -X POST http://localhost:7860/api/return-risk \
  -H 'Content-Type: application/json' \
  -d '{"price_inr":1999,"discount_pct":20,"customer_tenure_days":180,"num_previous_orders":4,"num_previous_returns":1,"delivery_distance_km":120,"delivery_days":4,"is_weekend_order":0,"rating_given":4,"product_category":"Apparel","payment_method":"COD"}'
```

Expected model score for the saved V3.0 model: approximately 0.63455 (High risk).

## Automated tests and safeguards

```bash
python -m pip install -r requirements-dev.txt
python -m pytest tests/ -v
```

Latest recorded local run: **57 passed** (36 core tests, 12 AI workflow tests and 9 API protection tests). These include prediction regression, SHAP reconstruction, validation, image handling, policy retrieval, simulated Gemini failure and rate-limit checks. Passing tests do not establish complete security. The Docker application was also exercised locally; the full test suite was not reported as run inside the container.

The demo uses request body limits, concurrency limits, in-memory rate limiting and a single server worker. It has no user authentication. Public deployment requires appropriate trusted-proxy configuration, hosting-level abuse protection and monitoring.

## Repository layout

```text
backend/           FastAPI routes, middleware, metrics and deployment entry point
frontend-react/    React dashboard and guided demo
part1/             Return-risk model, feature engineering and SHAP
part2/             Fashion and e-commerce image classifiers
part3/             Policy knowledge base, retrieval and LangGraph assistant
reports/           Historical training and evaluation reports
part1/reports/     Current return-risk evaluation and importance reports
tests/             Core, AI workflow and API protection tests
Dockerfile         Combined CPU-only container
DEPLOYMENT.md      Deployment configuration and limitations
```

## Data and responsible use

- Order data is synthetic; no real customer data is required for the demo.
- Policy documents are illustrative and must not be treated as official retailer policy.
- The image datasets and pretrained model weights originate from third parties; review their respective licenses and redistribution terms before publishing data, sample images or checkpoints.
- The project is intended for education and portfolio demonstration, not automated return denial, customer profiling or production decision-making.
