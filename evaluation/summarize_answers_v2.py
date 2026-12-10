import pandas as pd

from src.config import RESULTS_DIR


df = pd.read_csv(
    RESULTS_DIR / "answer_review_v2.csv",
    keep_default_na=False,
    dtype={"faithfulness_label": str}
)

def percentage(series):

    if series.empty:
        return None

    return round(float(series.mean()) * 100, 2)


def boolean(series):

    return series.astype(str).str.lower().eq("true")


answered = df[
    ~boolean(df["abstained"])
]

unknown = df[
    ~boolean(df["answerable"])
]

known = df[
    boolean(df["answerable"])
]

faithfulness = df[
    df["faithfulness_label"].isin(["0", "1"])
]

review_complete = df[
    "faithfulness_label"
].ne("").all()

summary = {
    "total_questions": len(df),
    "correctness_pct": percentage(
        df["correctness_label"]
    ),
    "abstention_accuracy_pct": percentage(
        boolean(df["abstention_correct"])
    ),
    "unanswerable_rejection_pct": percentage(
        boolean(unknown["abstained"])
    ),
    "false_abstention_pct": percentage(
        boolean(known["abstained"])
    ),
    "citation_validity_answered_pct": percentage(
        boolean(answered["citation_valid"])
    ),
    "faithfulness_pct": (
        percentage(
            faithfulness["faithfulness_label"].astype(int)
        )
        if review_complete
        else None
    ),
    "faithfulness_reviewed": len(faithfulness),
    "faithfulness_review_complete": review_complete,
    "average_latency_seconds": round(
        df["latency_seconds"].mean(), 3
    )
}

report = pd.DataFrame([summary])

report.to_csv(
    RESULTS_DIR / "answer_summary_v2.csv",
    index=False
)

print("\nWORKSPACEIQ ANSWER QUALITY REPORT\n")

for metric, value in summary.items():
    print(f"{metric}: {value}")

print("\nResults saved successfully.")
