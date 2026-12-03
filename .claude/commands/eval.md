---
description: Run the evaluation suites and summarise the results
---
1. Run the suites in `evals/` that exist (tool calling per enabled language, latency). $ARGUMENTS may restrict to one suite or one model.
2. Report per suite: score, threshold from `docs/technical-spec.md` section 12, pass or fail, and the 5 worst cases with their input and what went wrong.
3. Compare with the last results stored in `evals/results/` if any, and say whether this change is better, equal or worse.
4. Save the raw results to `evals/results/<date>-<model>.json`.
