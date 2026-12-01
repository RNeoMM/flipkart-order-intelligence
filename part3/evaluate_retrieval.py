
from pathlib import Path
import json

from part3.retrieval import (
    get_retriever,
    evaluate_retrieval,
)


ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = ROOT / "reports"


def main():

    retriever = get_retriever()

    rows = evaluate_retrieval()

    if not rows:
        raise ValueError(
            "Evaluation dataset is empty."
        )

    print("Backend:", retriever.backend)
    print("Policy documents:", len(retriever.kb))
    print("Indexed documents:", len(retriever.chunks))

    for row in rows:

        print("\nQuery:", row["query"])
        print("Retrieved:", row["retrieved_docs"])
        print("Expected:", row["relevant"])

        print(
            f"Precision@3: "
            f"{row['precision_at_3']:.4f}"
        )

        print(
            f"Recall@3: "
            f"{row['recall_at_3']:.4f}"
        )

        print(
            f"Reciprocal Rank: "
            f"{row['reciprocal_rank']:.4f}"
        )

    precision = sum(
        row["precision_at_3"]
        for row in rows
    ) / len(rows)

    recall = sum(
        row["recall_at_3"]
        for row in rows
    ) / len(rows)

    mrr = sum(
        row["reciprocal_rank"]
        for row in rows
    ) / len(rows)

    summary = {
        "version": "2.0",
        "method": "document-level retrieval",
        "backend": retriever.backend,
        "documents": len(retriever.kb),
        "evaluation_queries": len(rows),
        "mean_precision_at_3": precision,
        "mean_recall_at_3": recall,
        "mean_reciprocal_rank": mrr,
        "results": rows,
    }

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path = (
        REPORT_DIR / "retrieval_v2_metrics.json"
    )

    report_path.write_text(
        json.dumps(summary, indent=2)
    )

    print("\nFinal Retrieval Results")

    print(f"Mean Precision@3: {precision:.4f}")
    print(f"Mean Recall@3: {recall:.4f}")
    print(f"MRR: {mrr:.4f}")

    print("\nReport saved at:")
    print(report_path)


if __name__ == "__main__":
    main()
