import pandas as pd

from src.config import RESULTS_DIR


INPUT = (
    RESULTS_DIR
    / "baseline"
    / "answer_details_hybrid_60.csv"
)

OUTPUT = (
    RESULTS_DIR
    / "answer_review.csv"
)

df = pd.read_csv(INPUT, keep_default_na=False)

assert len(df) == 60
assert df["question_id"].is_unique
assert df["error"].eq("").all()

incorrect_ids = {
    "Q016",
    "Q026",
    "Q027",
    "Q028",
    "Q030",
    "Q031",
    "Q034",
    "Q035",
    "Q036",
    "Q037",
    "Q039",
    "Q040",
    "Q043",
    "Q047",
    "Q056",
    "Q057",
    "Q058",
    "Q059",
    "Q060"
}

df["correctness_label"] = (
    ~df["question_id"].isin(incorrect_ids)
).astype(int)

df["faithfulness_label"] = ""

df["review_notes"] = ""

notes = {
    "Q010": "Correct facts but incorrect source citation.",
    "Q013": "Correct answer without citation.",
    "Q016": "Incorrect abstention.",
    "Q023": "Correct answer without citation.",
    "Q024": "Correct answer without citation.",
    "Q034": "Document ID returned instead of actual answer.",
    "Q043": "Conflates onboarding and training deadlines.",
    "Q047": "Unsupported Wi-Fi password answer."
}

for qid in incorrect_ids:
    if qid not in notes:
        notes[qid] = "Incorrect abstention."

for qid, note in notes.items():
    df.loc[
        df["question_id"] == qid,
        "review_notes"
    ] = note

df.to_csv(OUTPUT, index=False)

print("Total reviewed:", len(df))
print("Correct answers:", df["correctness_label"].sum())

print(
    "Answer correctness:",
    round(df["correctness_label"].mean() * 100, 2),
    "%"
)

print("\nCorrectness by category:\n")

print(
    df.groupby("category")["correctness_label"]
    .agg(["sum", "count", "mean"])
    .to_string()
)

print("\nSaved:", OUTPUT)
