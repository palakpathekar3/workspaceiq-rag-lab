import pandas as pd

from src.config import RESULTS_DIR


PATH = RESULTS_DIR / "answer_review.csv"

df = pd.read_csv(
    PATH,
    keep_default_na=False,
    dtype={"faithfulness_label": str}
)

for index, row in df.iterrows():

    if row["faithfulness_label"] != "":
        continue

    if str(row["abstained"]).lower() == "true":

        df.at[index, "faithfulness_label"] = "N/A"
        df.to_csv(PATH, index=False)
        continue

    print("\n" + "=" * 70)

    print("Question ID:", row["question_id"])
    print("Question:", row["question"])
    print("\nExpected:", row["expected_answer"])
    print("\nGenerated:", row["generated_answer"])
    print("\nCitations:", row["citations"])
    print("\nRetrieved evidence:\n")
    print(row["retrieved_evidence"])

    while True:

        label = input(
            "\nFaithfulness [1/0/n/q]: "
        ).strip().lower()

        if label == "q":
            print("Review progress saved.")
            raise SystemExit(0)

        if label in {"1", "0", "n"}:
            break

        print("Enter 1, 0, n or q.")

    df.at[index, "faithfulness_label"] = (
        "N/A" if label == "n" else label
    )

    df.to_csv(PATH, index=False)

print("\nFaithfulness review completed.")
