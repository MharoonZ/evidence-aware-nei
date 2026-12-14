## Deployment: rolled back automatically

The candidate `871266f` (branch `demo/memory-regression`) was stopped and was **not** promoted.
The stable version (`a5fa2dd`) stayed in service the whole time; its health check after the rollback returned HTTP 200.

## Canary analysis: candidate against stable

| Metric (median of samples) | Stable | Candidate | Ratio |
|---|---|---|---|
| Prediction latency | 3.1 ms | 3.3 ms | 1.04 |
| Container CPU | 83.5 % | 83.8 % | |
| Container memory | 65.4 MiB | 84.3 MiB | 1.29 |

IsolationForest fitted on 20 stable samples flagged 70% of the 20 candidate samples as outliers.

anomaly: 70% of candidate samples flagged by IsolationForest and candidate memory 84 MiB is 1.29 times the stable baseline 65 MiB (+19 MiB)

## Failure triage: deployment of 871266f

**Category: Deployment: performance anomaly** (signature `latency-anomaly`, similarity 0.72)

- **Likely cause:** The new version is healthy but clearly slower or heavier than the version in service under the same load.
- **Recommended recovery:** Automatic rollback applies. Look for work added to the request path (blocking calls, files re-read per request, larger model). If the increase is intended, raise the limits in ci/anomaly.py in the same change and explain why.
- **Matched log line:** `anomaly: 70% of candidate samples flagged by IsolationForest and candidate memory 84 MiB is 1.29 times the stable baseline 65 MiB (+19 MiB)`

_Classified locally with TF-IDF and cosine similarity against 53 labelled examples of 13 failure types (ci/failure_kb.json)._

### Language-model analysis

Not performed. No ANTHROPIC_API_KEY secret is configured, so the language model was not called.

<details><summary>Log excerpt used (1 lines)</summary>

```text
anomaly: 70% of candidate samples flagged by IsolationForest and candidate memory 84 MiB is 1.29 times the stable baseline 65 MiB (+19 MiB)
```

</details>


Run: https://github.com/MharoonZ/evidence-aware-nei/actions/runs/49294753815
