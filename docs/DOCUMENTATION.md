# Evidence Aware NEI Detection: Project Documentation

Version 1.0.0. Laiba Amir (FA23-BSE-067), Mian Haroon Zahid (FA23-BSE-080), Shimza Sajid (FA23-BSE-173). Section B, Software Construction and Development, submitted to Prof. Sana Maqbool.

Contents

1. [What the project does](#1-what-the-project-does)
2. [Requirements and where each is met](#2-requirements-and-where-each-is-met)
3. [Architecture](#3-architecture)
4. [Technologies](#4-technologies)
5. [Modules and pipeline stages](#5-modules-and-pipeline-stages)
6. [Data storage](#6-data-storage)
7. [Backend API](#7-backend-api)
8. [Frontend](#8-frontend)
9. [Setup](#9-setup)
10. [Running the pipeline](#10-running-the-pipeline)
11. [Using the app](#11-using-the-app)
12. [Testing](#12-testing)
13. [Results of the delivered run](#13-results-of-the-delivered-run)
14. [Limits and open items](#14-limits-and-open-items)

---

## 1. What the project does

A fact-verification model reads a scientific **claim** and an **evidence passage** and answers with one of three labels:

| Label | Meaning |
|---|---|
| SUPPORT | The passage supports the claim |
| REFUTE | The passage contradicts the claim |
| NEI | Not Enough Information: the passage does not settle the claim |

NEI comes in two kinds, and the difference between them is the subject of the project:

- **Easy NEI**: the passage is about something else. A model can spot this from the lack of shared words.
- **Hard NEI**: the passage is about the same topic, often from the very paper the claim cites, but still does not say whether the claim is true.

The experiment trains one model, then evaluates it on two tests that are identical except for their NEI passages (easy in one, hard in the other). It reports four metrics on each test, before and after temperature scaling, and checks whether the model becomes overconfident when NEI gets hard.

The software has two parts:

- a **batch pipeline** (Python) that prepares the data, trains the model, calibrates it, evaluates it and builds a reproducible research package;
- a **research workbench** (Node.js backend and a browser frontend) for trying the model, browsing the data, recording the human review of hard NEI and reading the results.

---

## 2. Requirements and where each is met

The requirements come from the team's assignment documents. This implementation was checked against Lab Assignment 03 (architecture and non-functional requirements). The functional requirement numbers FR-01 to FR-11 follow the ten-module breakdown used since the 40% milestone.

### 2.1 Functional requirements

| Requirement | Module | Stage | Where it is implemented |
|---|---|---|---|
| FR-01 Import SciFact, normalise labels, keep source IDs | M01 | P01 | `pipeline/stages/p01_import.py`, Dataset explorer |
| FR-02 Grouped splits with no leakage | M02 | P02 | `p02_splits.py` |
| FR-03 Easy NEI from unrelated passages | M02 | P03 | `p03_easy_nei.py` |
| FR-04 Hard NEI candidates and two-person review | M05 | P04, P05 | `p04_hard_candidates.py`, `p05_review.py`, Hard NEI review page |
| FR-05 Frozen, matched easy and hard tests | M06 | P06 | `p06_freeze.py` |
| FR-06 CPU baseline training | M03 | P07 | `p07_train.py` |
| FR-07 Score export and interactive verification | M04 | P08 | `p08_score.py`, Verify a claim page |
| FR-08 Temperature scaling on easy calibration data | M07 | P09 | `p09_calibrate.py` |
| FR-09 NEI-F1, Macro-F1, ECE and Brier on both tests | M08 | P10 | `p10_evaluate.py`, `evaluator.py`, Evaluation page |
| FR-10 Reliability diagrams, histograms, error analysis | M09 | P10 | `plots.py`, `p10_evaluate.py`, Evaluation page |
| FR-11 Reproduction check and research package | M10 | P11 | `p11_release.py`, `validator.py`, Pipeline page |

### 2.2 Non-functional requirements

| ID | Requirement | How it is met | Evidence |
|---|---|---|---|
| NFR-01 Reproducibility (Critical) | Replayed metrics within 0.000001 of the originals, for 4 metrics × 4 conditions = 16 values, from saved scores without retraining | `ReproducibilityValidator` (`pipeline/validator.py`) recomputes all 16 values from the replay bundle with the same `Evaluator`; P11 refuses to build the package unless all pass | `artifacts/release/reproduction-report.json`; `python -m pipeline replay` |
| NFR-02 Reliability and recoverability (High) | After P01 to P08 complete and P09 is interrupted before its checkpoint, a restart re-executes 0 completed stages | `CheckpointManager` and `PipelineController` skip stages whose checkpoint, inputs, configuration and outputs are unchanged | `artifacts/release/recovery-report.json`; `python -m pipeline recovery-test` |
| NFR-03 Performance | 1,000 pairs scored within 60 s on the test laptop | P08 times feature extraction and scoring of 1,000 pairs and fails if the limit is exceeded | `artifacts/scores/throughput.json` (about 0.1 s) |
| NFR-04 Security and privacy | 0 credentials or private records in the research package | P11 scans every packaged file and blocks the package on any finding; reviewer names and workbench history are never packaged | `artifacts/release/package-scan.json` |
| NFR-05 Usability | A second member reruns the evaluation within 30 minutes using the README | Three-step section "Rerun the evaluation" in `README.md`; one command | `README.md` |

### 2.3 Rules the design must respect

| Rule | Enforcement |
|---|---|
| Final-test data never enters training, model selection or temperature fitting | P07 declares and reads only the fit and model-validation split files and asserts the split of every row; P09 reads only the calibration score file |
| Hard NEI is used for final testing only | Candidates are selected from final-test claims only; P06 checks that the calibration set has no hard NEI; P09 rejects a score file containing hard NEI |
| The temperature is fitted on easy calibration data and applied unchanged to both tests | One value in `temperature.json`, used by P10, the replay and the workbench |
| The two tests share all SUPPORT and REFUTE rows and have matched NEI claim IDs | Checked in P06; the freeze is refused if any check fails |
| Reproduction means replaying the evaluation from saved scores, not retraining | The validator has no access to the model or the training code |
| Human review stays a human task; software records the decisions | P05 only applies the acceptance rule to recorded decisions and waits when reviews are missing |

---

## 3. Architecture

### 3.1 Style: Batch Sequential

The pipeline is a chain of eleven stages. Each stage reads complete saved inputs, does one job, publishes complete outputs and records a checkpoint. A later stage starts only after the stages it depends on are complete.

The style fits the two leading quality requirements:

- every stage boundary is a natural **recovery point** (NFR-02);
- every intermediate result is a **saved file**, so the evaluation can be replayed from scores and settings (NFR-01).

```text
                       +--> P03 easy NEI ---------------------+
P01 import -> P02 splits                                       +--> P06 freeze --+
                       +--> P04 hard candidates -> P05 review -+                 |
                       |                          (two people)                   v
                       +--> P07 train ------------------------------------> P08 score
                                                                                 |
                                   P11 replay + package <- P10 evaluate <- P09 calibrate
```

Dependencies as coded: P02←P01, P03←P02, P04←P03, P05←P04, P06←P05, P07←P03, P08←P06+P07, P09←P08, P10←P09, P11←P10. Training (P07) does not depend on the review, so it can finish while the review is still open.

### 3.2 Shared services

| Service | File | Responsibility |
|---|---|---|
| PipelineController | `pipeline/controller.py` | Runs the stages in order, decides skip or execute, handles failure, waiting and resume, writes the execution log |
| CheckpointManager | `pipeline/checkpoints.py` | Stores each stage's status, configuration fingerprint, input fingerprints and output list; decides whether saved outputs can be reused |
| ArtifactStore | `pipeline/store.py` | Writes outputs atomically (temporary file, then rename), records SHA-256, size and schema version, and verifies files later |
| Evaluator | `pipeline/evaluator.py` | The only implementation of softmax, temperature scaling and the four metrics; used by P09, P10 and the validator |
| ReproducibilityValidator | `pipeline/validator.py` | Recomputes the 16 values from a replay bundle and compares them with the originals |

### 3.3 When a stage is skipped

A completed stage is skipped only if all of these hold:

1. its checkpoint says COMPLETED (or STALE, see below);
2. the part of the configuration it uses has the same fingerprint as when it ran;
3. every input file has the same SHA-256 as when it ran;
4. every output file still matches the hash in the artifact manifest.

Otherwise it executes again. If a stage is about to execute, the stages after it are marked STALE ("out of date"); a stale stage becomes COMPLETED again without work if, when its turn comes, its inputs turn out to be unchanged.

A stage ends in one of these states: COMPLETED, FAILED (later stages are blocked), WAITING (P05, when reviews are missing), RUNNING (the process died mid-stage; treated as not done on the next run).

Outputs are published before the checkpoint is committed. If the process stops between the two, the stage simply runs again; no half-written file can be mistaken for a finished one.

### 3.4 Application architecture

```text
Browser (frontend/app.js)
      |  fetch('/api/...')  JSON over HTTP, same origin, 127.0.0.1 only
      v
Node.js server (backend/server.mjs) ---- reads ----> data/ and artifacts/ (JSON files)
      |                                 writes ---> workbench-history.json, data/hard/reviews.json
      |  spawns
      v
python -m pipeline run        (the same pipeline as the command line)
```

The model crosses the language boundary as a JSON file. `backend/inference.mjs` rebuilds the Python feature layout in JavaScript; a test checks that all 277 validation predictions match Python within 1e-8.

---

## 4. Technologies

| Area | Technology | Notes |
|---|---|---|
| Pipeline | Python 3.10+ (developed on 3.13.2) | Standard library plus the four packages below |
| Machine learning | scikit-learn 1.7 (TF-IDF, logistic regression), NumPy 2, SciPy 1.16, joblib | CPU only, about 3 s to train |
| Calibration | Temperature scaling, fitted with `scipy.optimize.minimize_scalar` | One parameter |
| Backend | Node.js 20+ `node:http`, ES modules | No framework and no npm dependencies |
| Frontend | HTML, CSS, JavaScript (ES modules) | No framework, no build step, hash routing |
| Plots | SVG written directly by `pipeline/plots.py` | No plotting library needed |
| Storage | JSON files on disk | No database server; see section 6 |
| Tests | `node:test`, Python `unittest` | No test dependencies |
| Dataset | SciFact (Allen Institute for AI) | 5,183 abstracts, 1,109 labelled claims |

Not used: paid APIs, a GPU, user accounts, web scraping. DeBERTa-v3-base was an optional alternative to the baseline; see section 14.

---

## 5. Modules and pipeline stages

### 5.1 Delivery modules

| Module | Name | Stages | Status |
|---|---|---|---|
| M01 | SciFact data management | P01 | Implemented |
| M02 | Grouped preparation and easy NEI | P02, P03 | Implemented |
| M03 | CPU baseline training | P07 | Implemented |
| M04 | Verification workbench and score export | P08 | Implemented |
| M05 | Hard NEI selection and human review | P04, P05 | Implemented (the review itself is done by people) |
| M06 | Matched final-test freezing | P06 | Implemented |
| M07 | Temperature calibration | P09 | Implemented |
| M08 | Shift evaluation | P10 | Implemented |
| M09 | Confidence and error analysis | P10 | Implemented |
| M10 | Reproducibility and research release | P11 | Implemented |

### 5.2 Stage reference

All paths are relative to the project folder. Settings are in `pipeline/config.json`.

**P01 Import and normalise SciFact.** Reads `data/raw/corpus.jsonl`, `claims_train.jsonl`, `claims_dev.jsonl`. Pools the 809 + 300 claims, renames SciFact's `CONTRADICT` to `REFUTE`, joins the rationale sentences into one evidence text per (claim, paper), keeps document IDs, titles and sentence numbers, and checks that every referenced paper exists. Before reading, it compares the SHA-256 of the three files with the values pinned in `pipeline/config.json` (`dataset.sha256`) and stops if a file is not the release the experiment is fixed to. Writes `data/stages/p01-claims.json` and an import report with the SHA-256 of the raw files.

**P02 Grouped data splits.** Claims that cite the same paper, or have the same wording, are joined into groups (union-find): 572 groups. Whole groups are shuffled with seed 42 and assigned 60 / 15 / 10 / 15 % to fit, model-validation, calibration and final-test. Writes `data/split-manifest.json`. No claim or group appears in two splits.

**P03 Easy NEI generation.** For each claim, picks a random passage from a paper the claim does not cite, with the same number of sentences as the real evidence and a word overlap (Jaccard) of at most 0.025. Writes `data/pairs.json` (1,882 pairs) and one file per split in `data/splits/`.

**P04 Hard NEI candidate selection.** For each of the 173 final-test claims, looks inside the papers the claim cites and takes the run of sentences that shares the most words with the claim while avoiding every sentence an annotator marked as evidence. The passage has the same length as the claim's easy NEI passage where possible. 79 candidates come from cited papers for which SciFact has no evidence annotation, 94 from evidence papers outside the annotated sentences. Writes `data/hard/candidates.json`. A candidate is only a proposal: a passage outside the annotated rationale can still settle the claim, which is why P05 exists.

**P05 Hard NEI human review.** Reads the decisions recorded on the review page (`data/hard/reviews.json`) and applies the rule. Two policies:

| Policy | Behaviour |
|---|---|
| `two-reviewer` (default) | Waits until every candidate has decisions from two different reviewers. A candidate is accepted only when both answer *insufficient*. Reports percent agreement and Cohen's kappa. Reviewer names are replaced by R1, R2 in the output |
| `provisional-unreviewed` | Rehearsal only. Uses no human decision; accepts candidates whose claim-word coverage is at least 0.2. Marks its output `provisional: true`, and the mark is carried into every later file, the plots, the package and the app |

Writes `data/hard/adjudicated.json`.

**P06 Matched test freezing.** Builds three datasets in `data/frozen/`: `easy-test.json` and `hard-test.json` (the same SUPPORT and REFUTE rows; easy or hard NEI for the same claim IDs) and `calibration-easy.json`. Ten checks must pass (identical SUPPORT/REFUTE rows, matched NEI claim IDs, one NEI pair per claim, final-test rows only, no claim or group shared with other splits, no hard NEI in calibration, calibration and tests disjoint, all labels present, unique IDs). Writes `freeze-report.json` with the checks and the file hashes.

**P07 Baseline training.** Reads only the fit and model-validation splits. TF-IDF (unigrams, sublinear, at most 7,000 terms) is fitted on fit text. Each pair becomes: claim vector, evidence vector, absolute difference, element-wise product, and six lexical features (two overlap ratios, three negation flags, shared numbers); 26,902 features in total. Logistic regression with balanced class weights is trained for C = 0.3, 1 and 3; the C with the best model-validation Macro-F1 is kept (C = 3). Writes `artifacts/model.json` (portable), `baseline.joblib`, `validation-predictions.json`, `training-summary.json`.

**P08 Score export.** Verifies the saved model file against its recorded hash, then scores the calibration set and both tests. Writes raw scores (logits) with pair ID, claim ID and label to `artifacts/scores/`. Also times 1,000 pairs for NFR-03.

**P09 Temperature calibration.** Reads only the calibration scores. Finds the single temperature T > 0 that minimises the negative log-likelihood of softmax(logits / T). Writes `artifacts/calibration/temperature.json`.

**P10 Evaluation and error analysis.** For each test and each calibration state computes:

| Metric | Definition |
|---|---|
| NEI-F1 | F1 of the NEI class |
| Macro-F1 | Mean of the three class F1 scores |
| ECE | 10 equal-width confidence bins over (0, 1], right-closed; sum over bins of (share of pairs) × abs(accuracy − mean confidence); confidence is the probability of the predicted label |
| Brier score | Mean over pairs of the squared error summed over the three classes (0 is perfect, 2 is worst) |

Writes `artifacts/evaluation/metrics.json` (the 16 values, confusion matrices, per-class scores, reliability bins, NEI-only confidence), three SVG figures, and `hard-nei-errors.json`: every hard NEI pair not labelled NEI, with claim, passage, source, predicted label, confidence before and after calibration, shared words, and how the same claim fared on the easy test.

Temperature scaling does not change which label wins, so NEI-F1 and Macro-F1 are identical before and after; only ECE and Brier can move.

**P11 Reproduction check and research package.** Builds the replay bundle (configuration, class order, package versions, metric settings, temperature, raw test scores with labels and IDs, original metrics), reads it back from disk and replays the evaluation. If all 16 values match within 0.000001, scans the package contents for credentials and private records, and only then writes `artifacts/release/research-package.zip` and its manifest.

---

## 6. Data storage

The project has **no database server**. A research pipeline needs complete, inspectable, hashable files, so all state is kept as JSON files written atomically. The tables below are the equivalent of a database schema.

### 6.1 Source data (read-only)

| File | Records | Fields |
|---|---|---|
| `data/raw/corpus.jsonl` | 5,183 abstracts | `doc_id`, `title`, `abstract` (list of sentences), `structured` |
| `data/raw/claims_train.jsonl`, `claims_dev.jsonl` | 809 + 300 claims | `id`, `claim`, `evidence` (paper → rationales with `sentences`, `label`), `cited_doc_ids` |

### 6.2 Prepared data

| File | Written by | Content |
|---|---|---|
| `data/stages/p01-claims.json` | P01 | Normalised claims with evidence text |
| `data/split-manifest.json` | P02 | `claim_id`, `group_id`, `split` for all 1,109 claims |
| `data/pairs.json` | P03 | 1,882 pairs, schema below |
| `data/splits/{fit,model-validation,calibration,final-test}.json` | P03 | The same rows, one file per split |
| `data/hard/candidates.json` | P04 | 173 candidates: pair fields plus `claim_coverage`, `jaccard`, `source_kind`, `easy_pair_id`, `annotated_evidence` |
| `data/hard/reviews.json` | Backend | Review log: `candidate_id`, `reviewer`, `decision`, `note`, `at` |
| `data/hard/adjudicated.json` | P05 | Policy, counts, agreement, one decision per candidate |
| `data/frozen/*.json` | P06 | Easy test, hard test, calibration set, freeze report |

Pair schema (every row in `pairs.json`, the split files and the frozen tests):

| Field | Meaning |
|---|---|
| `id` | Unique pair ID: `<claim>-<paper>-rationale`, `-easy` or `-hard` |
| `claim_id`, `group_id` | Claim and its leakage group |
| `claim`, `evidence` | The two texts |
| `evidence_id`, `source_title`, `sentence_ids` | Source paper (Semantic Scholar corpus ID), its title, sentence numbers |
| `label` | SUPPORT, REFUTE or NEI |
| `construction` | `annotated-rationale`, `easy-unrelated` or `hard-related` |
| `split` | fit, model-validation, calibration or final-test |

Split sizes: fit 1,147 pairs, model-validation 277, calibration 180, final-test 278.

### 6.3 Artifacts

| File | Written by | Content |
|---|---|---|
| `artifacts/model.json` | P07 | Vocabulary, IDF weights, coefficients, intercepts, class order |
| `artifacts/baseline.joblib` | P07 | The scikit-learn objects (load only your own copy; joblib files can run code) |
| `artifacts/validation-predictions.json`, `training-summary.json` | P07 | Validation scores and the training record |
| `artifacts/scores/{calibration-easy,easy-test,hard-test}.json` | P08 | `id`, `claim_id`, `label`, `construction`, `logits` per pair |
| `artifacts/scores/throughput.json` | P08 | NFR-03 measurement |
| `artifacts/calibration/temperature.json` | P09 | T, NLL and ECE before and after on the calibration set |
| `artifacts/evaluation/metrics.json`, `hard-nei-errors.json`, `plots/*.svg` | P10 | Results |
| `artifacts/release/replay-bundle.json`, `reproduction-report.json`, `package-scan.json`, `release-manifest.json`, `research-package.zip` | P11 | Release |
| `artifacts/release/recovery-report.json` | recovery test | NFR-02 evidence |
| `artifacts/pipeline/checkpoints.json` | CheckpointManager | Status, fingerprints, outputs, execution count per stage |
| `artifacts/pipeline/artifact-manifest.json` | ArtifactStore | SHA-256, size, schema version, producing stage per output |
| `artifacts/pipeline/execution-log.jsonl` | PipelineController | One line per stage event: executed, skipped, failed, waiting, blocked |
| `artifacts/pipeline/run-config.json` | PipelineController | Settings of the last run |
| `artifacts/workbench-history.json` | Backend | Last 500 predictions made in the app (private; never packaged) |

---

## 7. Backend API

Base URL `http://127.0.0.1:4173`. All responses are JSON unless stated. Errors have the form `{"error": "message"}`.

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | `{status, model_loaded, version}` |
| GET | `/api/summary` | Training summary plus module counts, pipeline progress, `final_test_scored`, `calibration_fitted`, `temperature`, hard NEI counts, `provisional` |
| GET | `/api/modules` | The ten modules and their status |
| GET | `/api/dataset?q=&label=&split=&page=` | Search and filter pairs, 12 per page |
| GET | `/api/examples` | One SUPPORT, REFUTE and NEI pair from the model-validation split |
| POST | `/api/predict` | Body `{claim, evidence}` (10 to 3,000 and 20 to 20,000 characters). Returns label, confidence, `probabilities` (calibrated when a temperature exists), `uncalibrated_probabilities`, `logits`, `calibrated`, `temperature`. Saved to history |
| GET | `/api/history` | Saved predictions |
| GET | `/api/history/export` | CSV download |
| GET | `/api/manifest` | Split manifest |
| GET | `/api/pipeline` | Stage checkpoints, last review policy, current job, last 40 log entries |
| POST | `/api/pipeline/run` | Body `{review_policy}`. Starts `python -m pipeline run`; 409 if one is running |
| GET | `/api/hard-nei?reviewer=&show=todo\|done\|all&page=` | Candidates with review progress. Shows only the named reviewer's own decision |
| POST | `/api/hard-nei/reviews` | Body `{candidate_id, reviewer, decision, note}`; decision is `insufficient`, `sufficient` or `unrelated`. 409 when two other reviewers have already reviewed the candidate |
| GET | `/api/evaluation` | Metrics, conditions, temperature, throughput, freeze report; `{available:false}` before P10 |
| GET | `/api/evaluation/errors` | Hard NEI error table |
| GET | `/api/evaluation/plots/{reliability\|confidence-histogram\|metric-comparison}.svg` | Figures |
| GET | `/api/release` | Reproduction, recovery, scan, manifest and resource-trial reports |
| GET | `/api/release/package` | Research package ZIP |

Security measures: the server listens on the local machine only; POST bodies must be `application/json` and at most 160 KB (enough for the 3,000 + 20,000 character limits in any script); a known route called with another method is answered with 405 and an `Allow` header; requests from another origin are refused (403); a Content-Security-Policy allows only same-origin scripts, styles and images; CSV cells that start with a formula character are neutralised; plot names are checked against a fixed list.

Environment variables: `PORT` (default 4173), `NEI_PYTHON` (Python executable for pipeline runs, default `python`), `NEI_ROOT` (another workspace for data and artifacts), `NEI_HISTORY_PATH` and `NEI_REVIEWS_PATH` (alternative files, used by the tests).

---

## 8. Frontend

Three files in `frontend/`: `index.html` (shell and navigation), `styles.css`, `app.js`. The page is a single-page app with hash routes; every page fetches its data from the API when opened.

| Route | Page | API used |
|---|---|---|
| `#overview` | Overview | summary |
| `#verify` | Verify a claim | examples, predict |
| `#dataset` | Dataset explorer | dataset, manifest |
| `#training` | Model training | summary |
| `#history` | Prediction history | history, history/export |
| `#review` | Hard NEI review | hard-nei, hard-nei/reviews |
| `#evaluation` | Evaluation | evaluation, evaluation/errors, plots |
| `#pipeline` | Pipeline | pipeline, pipeline/run, release, evaluation |

All text that comes from data is HTML-escaped before it is inserted. The reviewer name is remembered in the browser's local storage.

---

## 9. Setup

1. Install **Node.js 20 or newer**. This is enough to run the app with the delivered model and results.
2. For the pipeline, install **Python 3.10 or newer** and the packages:

   ```powershell
   python -m pip install -r requirements.txt
   ```

   `requirements-lock.txt` lists the exact versions of the delivered run. A virtual environment works too; start the app with `NEI_PYTHON` pointing at its `python.exe` if you want the Run button to use it.
3. The SciFact files are included in `data/raw`. If they are missing: `python scripts/download_data.py`.

There are no npm packages to install.

---

## 10. Running the pipeline

```powershell
python -m pipeline run
```

Typical output:

```text
P01  skipped   checkpoint valid; outputs verified
...
P05  waiting   0 of 173 hard NEI candidates have 2 independent reviews. ...
P06  blocked   waiting for P05
P07  executed    2.73s  C=3.0, validation Macro-F1 0.6693
```

| Option | Effect |
|---|---|
| `--review-policy two-reviewer` | Default. Reviewed results; waits at P05 until the review is complete |
| `--review-policy provisional-unreviewed` | Rehearsal without human review; everything is marked provisional |
| `--until P07` | Stop after a stage |
| `--force P07` or `--force all` | Execute stages again even if their checkpoints are valid |

Other commands: `status`, `replay [--bundle FILE] [--output FILE]`, `recovery-test`, `resource-trial`. Each exits with code 0 on success and 1 on failure.

Switching policy changes only P05's configuration, so P01 to P04 and P07 are skipped and the later stages refresh.

The recovery test runs in a separate temporary folder and never touches the project's data; it only writes its report.

---

## 11. Using the app

**Try the model.** Open *Verify a claim*, type or paste a claim and a passage, press *Analyze evidence*. The example buttons load pairs from the model-validation split, which the model was not fitted on, and the result shows the true label next to the prediction. Final-test pairs are never offered as examples.

**Do the hard NEI review** (two team members, on the same computer or in turn):

1. Open *Hard NEI review*, enter your name, press *Use this name*.
2. For each candidate read the claim and the passage. Open "Evidence that SciFact annotators marked" if you want to see what real evidence for this claim looks like.
3. Choose *Insufficient* (related, but does not settle the claim), *Sufficient* (it supports or contradicts the claim) or *Unrelated*. A note is optional. You can change your answer later under "Reviewed by me".
4. The second reviewer repeats this under their own name. Neither reviewer is shown the other's answers.
5. When the progress bar shows 173 / 173, open *Pipeline*, choose **Two-reviewer** and press *Run pipeline*. P05 adjudicates, P06 freezes the reviewed tests, and P08 to P11 produce the reviewed results.

**Read the results.** *Evaluation* shows the 16 values, the three figures, confidence on the NEI pairs, confusion matrices and the error table. *Pipeline* shows each stage's checkpoint and the four checks (reproduction, recovery, package scan, throughput), and offers the research package for download.

---

## 12. Testing

```powershell
npm test
```

runs both suites (`npm run test:node`, `npm run test:python` run them separately). Tests use temporary files and folders and do not change project data.

| Suite | File | Tests | Covers |
|---|---|---:|---|
| Model (Node) | `tests/model.test.mjs` | 8 | Node/Python parity on all 277 validation pairs (< 1e-8); split isolation; easy NEI excludes cited and evidence papers; probability validity; module registry; temperature scaling in JavaScript; independent JavaScript recomputation of NEI-F1 and Brier from the saved scores; Unicode and unseen words |
| API (Node) | `tests/api.test.mjs` | 11 | Every endpoint on a live server: security headers, validation (400, 403, 404, 405, 409, 415), examples from validation only, calibrated prediction arithmetic, history and CSV, pipeline listing, the full two-reviewer flow including reviewer independence, evaluation, plots, release and package download |
| Pipeline (Python) | `tests/test_pipeline.py` | 23 | A complete run in a fresh workspace; second run executes nothing; prepared data identical to the project copy; training inputs; candidates avoid annotated evidence; matched tests; hard NEI never in training or calibration; temperature minimises NLL; 16 metrics; traceable error table; replay passes and fails on changed scores or temperature; package contents; throughput; a damaged output is detected and rebuilt; the two-reviewer policy waits, then uses fixture reviews, and a changed decision reruns only what depends on it; Cohen's kappa; the recovery test; metric arithmetic by hand (softmax, Brier, ECE, bin edges, F1); the privacy scan |

Result at delivery: all pass. Node reports 20 (the 19 above plus the wrapper around the API suite); Python reports 23.

### 12.1 Software Testing Assignment 3

A second, larger set of 171 recorded test cases (93 black-box, 54 white-box, 24 regression) is in `tests/assignment3/`. Each case stores its identifier, type, feature, preconditions, steps, input, expected result, actual result and status.

```powershell
python tests/assignment3/run_all.py my-run
```

runs all of them (about five minutes; the browser cases need Microsoft Edge or Google Chrome), measures code coverage, and writes logs to `tests/assignment3/evidence/logs/my-run/` and results to `tests/assignment3/results/my-run/`. The report and the test-case workbook are in `docs/testing/`. That testing found ten defects, all corrected. Among them: P01 now refuses source files that are not the pinned SciFact release; the replay command reports a damaged bundle in one line; and saving an output waits and retries when another program, such as the workbench reading the pipeline status, has the file open (on Windows this used to fail a stage now and then).

Manual checks performed in the browser: all eight pages load without console errors; a prediction on a validation example shows the true label; a review is recorded and leaves the reviewer's to-do list; the Run button completes a provisional run and shows the waiting state under the two-reviewer policy; no horizontal overflow at 375 px width.

---

## 13. Results of the delivered run

**The comparison below is provisional.** The 139 hard NEI pairs were accepted by the script (claim-word coverage of at least 0.2), not by two reviewers. Some of them may in fact support or contradict their claim, which would make the hard test look worse than it is. Treat the table as proof that the pipeline works end to end.

Tests: 244 pairs each (72 SUPPORT, 33 REFUTE, 139 NEI). Temperature T = 1.068, fitted on 180 easy calibration pairs.

| Metric | Easy, before | Easy, after | Hard, before | Hard, after |
|---|---:|---:|---:|---:|
| NEI-F1 | 0.9485 | 0.9485 | 0.0633 | 0.0633 |
| Macro-F1 | 0.7045 | 0.7045 | 0.2558 | 0.2558 |
| ECE (10 bins) | 0.0374 | 0.0370 | 0.4322 | 0.4184 |
| Brier score | 0.2394 | 0.2399 | 1.0331 | 1.0166 |

What the provisional run shows:

- On easy NEI the model labels 138 of 139 pairs correctly. On the hard passages for the same claims it labels 5 of 139 as NEI; 107 are called SUPPORT and 27 REFUTE.
- It stays confident while wrong: mean confidence on the hard test is about 0.72 with an accuracy of 0.29, and 50 hard NEI errors have a confidence of 0.8 or more (43 after calibration).
- Temperature scaling fitted on easy data barely helps on hard data (ECE 0.432 → 0.418). The model was already nearly calibrated on easy data (T close to 1), so there was little for it to correct.

This is the expected behaviour of a word-overlap model: related wording looks like support. Whether the size of the effect holds up is exactly what the human review will decide.

Model selection (validation, 277 pairs): accuracy 81.59%, Macro-F1 66.93%, NEI-F1 92.26%. REFUTE is the weak class (9 of 27 correct).

---

## 14. Limits and open items

- **Human review is pending.** 0 of 173 candidates have two reviews at delivery. Until the review is done and the pipeline is run with the two-reviewer policy, all final-test results are provisional.
- **The reviewers are trusted by name.** The app has no accounts (out of scope), so "two different reviewers" means two different names.
- **The baseline is lexical.** It compares words and cannot reason about meaning. It is weak on REFUTE and, on the provisional hard test, on related passages.
- **One rationale per paper.** When SciFact gives several rationale sets for a (claim, paper), the first is used as the evidence text (353 cases); all of them are excluded when selecting hard candidates.
- **DeBERTa was not trained.** The requirements make it optional, subject to a resource trial. `python -m pipeline resource-trial` records what the machine has (`artifacts/pipeline/deberta-resource-trial.json`). On the development machine the libraries and memory are present but there is no GPU; the team's results use the CPU baseline.
- **Project-specific splits.** Public train and dev claims are pooled and re-split, so the numbers are not comparable with the official SciFact leaderboard.
- **Local, single-user app.** The server listens on 127.0.0.1 unless the `HOST` variable is set (the container image sets it to 0.0.0.0). It has no accounts and is not meant to be exposed on a public network.

---

## 15. CI/CD pipeline with AI automation

The repository has one GitHub Actions pipeline, `.github/workflows/ci.yml`, and a CodeQL workflow, `.github/workflows/codeql.yml`. The scripts they call are in `ci/`. The Software Engineering Assignment 4 report in `docs/devops/` describes the implementation and its measured results.

| Job | What it does | Script |
|---|---|---|
| Plan | Maps the changed files to the jobs that can be affected; a documentation-only change skips tests, build and deployment | `ci/select_tests.py` |
| Static checks and tests | Loads every source file, then runs the project tests and the selected Assignment 3 suites with coverage | |
| AI review and test generation | Sends the diff to a language model for a defect review, asks it for tests of the changed files and runs them without secrets; advisory, never blocks | `ci/ai_review.py`, `ci/ai_testgen.py`, `ci/llm.py` |
| Build image | Builds the container image with the layer cache of earlier runs and pushes it to the GitHub Container Registry | `Dockerfile` |
| Deploy with canary analysis | Starts the stable image and the candidate side by side, runs the health check, smoke test and load, compares them with an IsolationForest, then promotes the candidate or rolls back and diagnoses | `ci/smoke.py`, `ci/anomaly.py`, `ci/triage.py` |
| Failure triage | Classifies the log of a failed job against labelled failure signatures (TF-IDF, cosine similarity) and recommends a recovery | `ci/triage.py`, `ci/failure_kb.json` |
| Pipeline insights | Compares the duration of the run with earlier runs and flags an unusually slow one | `ci/anomaly.py` |

Settings:

- **Language model (optional).** The review, test generation and the written failure analysis need a repository secret named `ANTHROPIC_API_KEY`. Without it these steps report "not performed" and everything else works. The model can be changed with the repository variable `AI_MODEL` (default `claude-opus-5-5`). The key is read only by `ci/llm.py` through the environment and is never printed.
- **Permissions.** The workflow token is read-only by default. Only the jobs that need more ask for it: `packages: write` to push the image, `pull-requests: write` to comment, `actions: read` to read run history, `security-events: write` for CodeQL.
- **Deployment target.** There is no production server for this project. "Deployment" means: the image is published to the registry, and the tag `stable` is moved to it only after the candidate container passed the health check, the smoke test and the canary analysis on the runner. A failed candidate is stopped and `stable` is left unchanged.

Run the image locally:

```powershell
docker run --rm -p 4173:4173 ghcr.io/mharoonz/evidence-aware-nei:stable
```
