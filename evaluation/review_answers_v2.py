import pandas as pd

from src.config import RESULTS_DIR

INPUT = RESULTS_DIR / "answer_details_v2_hybrid_60.csv"
OUTPUT = RESULTS_DIR / "answer_review_v2.csv"

df = pd.read_csv(INPUT, keep_default_na=False)

assert len(df) == 60
assert df["question_id"].is_unique
assert df["error"].eq("").all()

incorrect = {
    "Q031": "Incorrect abstention.",
    "Q033": "Incorrect authority: HR instead of security.",
    "Q035": "Incorrect abstention.",
    "Q036": "Incorrect access card policy explanation.",
    "Q039": "Incorrect authority: facility management required.",
    "Q040": "Confuses elevators with lifting.",
    "Q043": "Conflates onboarding and training deadlines.",
    "Q048": "Unsupported pet policy.",
    "Q057": "Incorrect Room Alpha capacity."
}

notes = {
    **incorrect,
    "Q037": "Correct answer but incorrect citation.",
    "Q041": "Correct facts with unnecessary citations."
}

df["correctness_label"] = (
    ~df["question_id"].isin(incorrect)
).astype(int)

df["faithfulness_label"] = ""

df["review_notes"] = (
    df["question_id"].map(notes).fillna("")
)

df.to_csv(OUTPUT, index=False)

print("V2 ANSWER REVIEW")
print("Total questions:", len(df))
print("Correct answers:", df["correctness_label"].sum())
print("Incorrect answers:", len(incorrect))

print(
    "Correctness:",
    round(df["correctness_label"].mean() * 100, 2),
    "%"
)

print("\nCategory-wise results:\n")

print(
    df.groupby("category")["correctness_label"]
    .agg(["sum", "count", "mean"])
    .to_string()
)

print("\nSaved:", OUTPUT)
