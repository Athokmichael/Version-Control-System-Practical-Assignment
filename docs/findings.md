# Findings

The current findings are generated directly from each completed experiment: see [results/findings.md](../results/findings.md).

The previous report used actual shipping duration to predict late delivery and target-derived monetary columns to predict sales and quantity. Those scores mostly measured reconstruction of known outcomes. The new evaluation excludes those inputs and separates Order Id groups across holdout and cross-validation partitions. Its scores should not be compared as if the prediction task were unchanged.

The earlier application was also run unchanged on 30,000 real rows during this audit. Its outputs are retained in [docs/evidence](evidence/) for reproducibility, alongside the original notebook's failed execution log. Consult [the completion audit](completion-audit.md) for status and execution details.
