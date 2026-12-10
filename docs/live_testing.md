# WorkspaceIQ - Live Functional Testing

Date: December 10, 2026

## Policy Assistant

| Test | Latency | Result |
|---|---:|---|
| Direct factual question | 16.864s | PASS |
| Paraphrased question | 4.365s | PASS |
| Unanswerable question | 4.733s | PASS |
| False-premise correction | 1.880s | PASS |
| Multi-document reasoning | 5.969s | PASS |

All five selected live Q&A tests passed.

## Dashboard Verification

- Policy Assistant: PASS
- Retrieval Explorer: PASS
- Knowledge Base search: PASS
- Evaluation Lab: PASS
- Grouped comparison charts: PASS

## Automated Testing

- Total tests: 45
- Passed: 45
- Failed: 0
- Execution time: 9.93 seconds

## Limitations

- Selected live tests are not an independent benchmark.
- Evaluation labels are AI-assisted.
- V2 was tuned on the same evaluation dataset.
- Faithfulness decreased from 94.12% to 87.76%.
- Initial browser memory issues were overcome for local testing.
- The answer quality chart uses an automatically scaled axis.
- No public application deployment was performed.
