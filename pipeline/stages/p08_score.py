"""P08 - Score the frozen datasets with the saved model and export the raw scores."""
import io
import time

import joblib

from ..common import LABELS, features
from . import p06_freeze, p07_train

ID = "P08"
NAME = "Score export"
DEPENDS = ["P06", "P07"]
CONFIG_KEYS = ["class_order", "performance"]

DATASETS = {"calibration-easy": p06_freeze.CALIBRATION, "easy-test": p06_freeze.EASY_TEST, "hard-test": p06_freeze.HARD_TEST}
THROUGHPUT = "artifacts/scores/throughput.json"


def score_file(name):
    return f"artifacts/scores/{name}.json"


def inputs(config):
    return [p07_train.MODEL_BINARY, p06_freeze.REPORT] + list(DATASETS.values())


def run(ctx):
    ok, reason = ctx.store.verify(p07_train.MODEL_BINARY)
    if not ok:
        raise RuntimeError(f"The saved model cannot be trusted: {reason}")
    saved = joblib.load(io.BytesIO((ctx.root / p07_train.MODEL_BINARY).read_bytes()))
    if saved["labels"] != LABELS:
        raise AssertionError("The saved model uses a different class order")
    vectorizer, classifier = saved["vectorizer"], saved["classifier"]
    freeze = ctx.read(p06_freeze.REPORT)
    model_name = ctx.config["model"]["name"]

    everything = []
    for name, path in DATASETS.items():
        rows = ctx.read(path)
        everything.extend(rows)
        logits = classifier.decision_function(features(vectorizer, rows))
        ctx.publish_json(score_file(name), {
            "dataset": name, "model": model_name, "class_order": LABELS, "provisional": freeze["provisional"],
            "source_sha256": freeze["sha256"][name],
            "rows": [{"id": r["id"], "claim_id": r["claim_id"], "label": r["label"], "construction": r["construction"],
                      "logits": score.tolist()} for r, score in zip(rows, logits)]})

    # NFR-03: feature extraction and scoring of 1,000 pairs within the time limit.
    target = ctx.config["performance"]["pairs"]
    batch = [everything[i % len(everything)] for i in range(target)]
    started = time.perf_counter()
    classifier.decision_function(features(vectorizer, batch))
    seconds = time.perf_counter() - started
    limit = ctx.config["performance"]["limit_seconds"]
    ctx.publish_json(THROUGHPUT, {"pairs": target, "seconds": round(seconds, 4), "limit_seconds": limit,
                                  "pairs_per_second": round(target / seconds, 1), "passed": seconds <= limit})
    if seconds > limit:
        raise RuntimeError(f"Scoring {target} pairs took {seconds:.1f}s, above the {limit}s limit")
    return f"3 score files; {target} pairs scored in {seconds:.2f}s"
