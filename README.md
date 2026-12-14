# Evidence Aware NEI Detection

Software Construction and Development project by Laiba Amir (FA23-BSE-067), Mian Haroon Zahid (FA23-BSE-080) and Shimza Sajid (FA23-BSE-173), Section B.

The project asks one question: **does a fact-verification model stay sensible when the evidence is related to the claim but not enough to settle it?** It trains a CPU baseline on the public SciFact dataset and compares it on two matched tests. The *easy* test uses unrelated passages as "Not Enough Information" (NEI). The *hard* test uses related passages that do not settle the claim. Both tests are scored before and after temperature scaling.

All ten delivery modules (pipeline stages P01 to P11) are implemented. The full reference is in [docs/DOCUMENTATION.md](docs/DOCUMENTATION.md).

## Status of the results: read this first

Hard NEI pairs must be judged by **two people**. Software cannot do that part, so it is the one step the team still has to perform:

- The review tool, the adjudication rule and everything after it are implemented and tested.
- The delivered results were produced with the **provisional** review policy, which skips the human review so the rest of the pipeline can run. Every provisional output is marked as such in its file and in the app. **These numbers are a rehearsal, not research results.**
- To get reviewed results: open the app, complete the *Hard NEI review* page with two reviewers (173 candidates), then run the pipeline with the two-reviewer policy. Nothing else needs to change.

## Quick start

Requirements: Node.js 20 or newer. Python 3.10 or newer is needed only to run the pipeline (not to use the app with the delivered model).

```powershell
npm start
```

Open http://127.0.0.1:4173. On Windows you can double-click `START_APP.cmd` instead. Keep the terminal open; press Ctrl+C to stop.

To run the pipeline, install the Python packages once:

```powershell
python -m pip install -r requirements.txt
```

## Common commands

| Command | What it does |
|---|---|
| `npm start` | Start the backend and the web app |
| `python -m pipeline run` | Run every stage that is not complete (two-reviewer policy; waits at P05 until the review is done) |
| `python -m pipeline run --review-policy provisional-unreviewed` | Rehearsal run without human review |
| `python -m pipeline status` | Show the checkpoint of each stage |
| `python -m pipeline replay` | NFR-01: recompute the 16 metrics from the saved scores |
| `python -m pipeline recovery-test` | NFR-02: interrupt P09, restart, check nothing completed is repeated |
| `python -m pipeline run --force P07` | Retrain the model, then refresh the later stages |
| `npm test` | Run all Node and Python tests |

## Rerun the evaluation (second team member, under 30 minutes)

1. Install Node.js 20+ and Python 3.10+, then run `python -m pip install -r requirements.txt`.
2. Run `python -m pipeline replay`. It reads `artifacts/release/replay-bundle.json`, recomputes the 16 metric values from the saved scores and the saved temperature, and prints each original value next to the reproduced one. It passes when all 16 agree within 0.000001. No retraining takes place.
3. Optional: run `python -m pipeline status` to see the stage checkpoints, and `npm start` to read the same results on the *Evaluation* and *Pipeline* pages.

## The app

| Page | Purpose |
|---|---|
| Overview | Dataset counts, split sizes, model summary, pipeline progress |
| Verify a claim | Type a claim and a passage; get SUPPORT / REFUTE / NEI with probabilities. Example buttons load held-out validation pairs and show the true label next to the prediction |
| Dataset explorer | Search and filter the 1,882 claim-evidence pairs; open the source paper |
| Model training | Training settings, C comparison and validation confusion matrix |
| Prediction history | Saved predictions with CSV export |
| Hard NEI review | Two reviewers judge each hard NEI candidate independently |
| Evaluation | The 16 metric values, reliability diagrams, confidence histograms and the hard-NEI error table |
| Pipeline | Stage checkpoints, a Run button, and the reproduction, recovery, package and throughput checks |

## Delivered run at a glance

| Item | Value |
|---|---:|
| SciFact abstracts / claims | 5,183 / 1,109 |
| Claim groups | 572 |
| Prepared pairs (fit / validation / calibration / final test) | 1,882 (1,147 / 277 / 180 / 278) |
| Model | TF-IDF + logistic regression, C = 3, 26,902 features |
| Validation accuracy / Macro-F1 | 81.59% / 66.93% |
| Temperature (fitted on 180 easy calibration pairs) | 1.068 |
| Pairs in each final test | 244 (72 SUPPORT, 33 REFUTE, 139 NEI) |
| Replay check | 16 of 16 values within 0.000001 |
| Recovery check | 0 completed stages repeated |

Provisional comparison (hard NEI not yet reviewed by people):

| Metric | Easy, before | Easy, after | Hard, before | Hard, after |
|---|---:|---:|---:|---:|
| NEI-F1 | 0.9485 | 0.9485 | 0.0633 | 0.0633 |
| Macro-F1 | 0.7045 | 0.7045 | 0.2558 | 0.2558 |
| ECE (10 bins) | 0.0374 | 0.0370 | 0.4322 | 0.4184 |
| Brier score | 0.2394 | 0.2399 | 1.0331 | 1.0166 |

## Folder layout

```text
frontend/     Web app: HTML, CSS, JavaScript (no build step, no dependencies)
backend/      Node.js HTTP server, JSON API, model inference in JavaScript
pipeline/     Python batch pipeline: controller, checkpoints, artifact store, stages P01-P11
ml/           train.py, kept as a short wrapper around stage P07
data/         SciFact files, prepared pairs, hard NEI candidates and reviews, frozen tests
artifacts/    Model, scores, temperature, evaluation, release files, pipeline checkpoints
tests/        Node tests (API, model) and Python tests (pipeline)
scripts/      Dataset download, HTML report and hand-in ZIP helpers
ci/           Scripts of the CI/CD pipeline: change impact, AI review, triage, anomaly detection
.github/      GitHub Actions workflows (CI/CD pipeline and CodeQL)
docs/         Full project documentation
```

## CI/CD

Every push and pull request runs the pipeline in `.github/workflows/ci.yml`: change impact analysis, tests, AI review, container build, deployment with canary analysis and automatic rollback, and failure triage. See section 15 of [docs/DOCUMENTATION.md](docs/DOCUMENTATION.md).

## Data and licence

SciFact: Wadden et al., *Fact or Fiction: Verifying Scientific Claims* (2020), https://github.com/allenai/scifact. Claims and annotations are CC BY 4.0; abstracts come from S2ORC under ODC-By 1.0. See [DATA_ATTRIBUTION.md](DATA_ATTRIBUTION.md).

The model is a lexical baseline for a course experiment. It compares wording and is not a source of scientific or medical judgement.
