# WorkspaceIQ — Failure Analysis

## Experimental Setup

25 synthetic workplace policy documents and
60 benchmark questions were used to compare
baseline V1 and improved V2 RAG pipelines.

Both versions used Qwen2.5-Coder 1.5B.

## 1. Retrieval Failures

Baseline hybrid retrieval achieved 90% Hit@5.
Paraphrased questions achieved only 66.67%.

Lexical mismatch caused failures such as:

- Guest badge versus visitor pass.
- Entry badge versus access card.
- New hire courses versus mandatory training.

Domain-specific query normalization increased
overall Hit@5 to 98% and paraphrased Hit@5 to 93.33%.

Employee vehicle registration remained a retrieval
failure.

## 2. Generation Failures

Correct retrieval did not always produce correct
answers.

Q043:
The model incorrectly combined onboarding and
mandatory training deadlines into five working days.

Expected:
Onboarding within five working days and mandatory
training within 30 days of joining.

Q057:
The model assigned Room Gamma's capacity of 20
people to Room Alpha, whose capacity is six.

These failures indicate entity and fact-binding
weaknesses in the small language model.

## 3. Hallucination and Abstention

V2 correctly abstained on nine of ten unanswerable
questions.

Q048 incorrectly rejected pets using an unrelated
access-card policy.

False abstention decreased from 32% to 4%.
However, faithfulness decreased from 94.12% to
87.76% as more factual answers were generated.

## 4. Citation Quality

Citation ID validity increased from 74.29% to 100%.

Nevertheless, Q037 cited the wrong document for
multi-factor authentication.

This demonstrates that citation existence checks
cannot guarantee semantic attribution.

## 5. Trade-offs

Answer correctness increased from 68.33% to 85%.
Average latency increased from 3.224s to 3.872s.

The improved system is more useful on this benchmark
but still requires stronger grounding safeguards.

## 6. Future Improvements

- Dense semantic retrieval and reranking.
- Claim-level evidence verification.
- Stronger language models.
- Entity-aware fact extraction.
- Independent held-out evaluation.
- Human verification of evaluation labels.

## Conclusion

Query normalization and improved prompting increased
retrieval and answer correctness. However, high
retrieval accuracy alone did not eliminate
hallucination or incorrect reasoning.

Results should be interpreted as benchmark-specific
rather than production-level reliability guarantees.
