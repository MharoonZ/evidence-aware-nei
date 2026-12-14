## Canary analysis: candidate against stable

| Metric (median of samples) | Stable | Candidate | Ratio |
|---|---|---|---|
| Prediction latency | 3.3 ms | 3.3 ms | 1.02 |
| Container CPU | 83.1 % | 85.3 % | |
| Container memory | 64.5 MiB | 78.7 MiB | 1.22 |

IsolationForest fitted on 20 stable samples flagged 55% of the 20 candidate samples as outliers.

No anomaly: the candidate behaves like the stable version under the same load.
