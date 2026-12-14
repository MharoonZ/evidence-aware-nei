"""P07 - Train the CPU baseline on fit data and select C on model-validation data.

This stage reads only the fit and model-validation splits. Calibration and
final-test records never reach it.
"""
from collections import Counter
import hashlib
import io
import platform
import time

import joblib
import numpy as np
import scipy
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from ..common import LABELS, features
from . import p01_import, p02_splits, p03_easy_nei

ID = "P07"
NAME = "Baseline training"
DEPENDS = ["P03"]
CONFIG_KEYS = ["seed", "model", "class_order"]

MODEL = "artifacts/model.json"
MODEL_BINARY = "artifacts/baseline.joblib"
VALIDATION = "artifacts/validation-predictions.json"
SUMMARY = "artifacts/training-summary.json"

FIT = p03_easy_nei.split_file("fit")
MODEL_VALIDATION = p03_easy_nei.split_file("model-validation")


def inputs(config):
    return [FIT, MODEL_VALIDATION]


def run(ctx):
    started = time.perf_counter()
    settings, seed = ctx.config["model"], ctx.config["seed"]
    fit, val = ctx.read(FIT), ctx.read(MODEL_VALIDATION)
    if {r["split"] for r in fit} != {"fit"} or {r["split"] for r in val} != {"model-validation"}:
        raise AssertionError("Training received records from a split it must not see")

    vectorizer = TfidfVectorizer(lowercase=True, token_pattern=r"(?u)\b[a-zA-Z0-9]{2,}\b",
                                 max_features=settings["max_features"], sublinear_tf=True,
                                 ngram_range=(1, 1), dtype=np.float64)
    vectorizer.fit([r[key] for r in fit for key in ["claim", "evidence"]])
    x_fit, x_val = features(vectorizer, fit), features(vectorizer, val)
    y_fit = [LABELS.index(r["label"]) for r in fit]
    y_val = [LABELS.index(r["label"]) for r in val]

    candidates, best = [], None
    for c in settings["c_grid"]:
        model = LogisticRegression(C=c, max_iter=settings["max_iter"], class_weight=settings["class_weight"],
                                   random_state=seed, solver="lbfgs")
        model.fit(x_fit, y_fit)
        score = f1_score(y_val, model.predict(x_val), average="macro", labels=[0, 1, 2], zero_division=0)
        candidates.append({"C": c, "validation_macro_f1": float(score)})
        if best is None or score > best[0]:
            best = (score, c, model)
    score, c, model = best
    probabilities = model.predict_proba(x_val)
    logits = model.decision_function(x_val)
    predicted = model.predict(x_val)

    artifact = {"schema_version": 1, "labels": LABELS,
                "vocabulary": {term: int(index) for term, index in vectorizer.vocabulary_.items()},
                "idf": vectorizer.idf_.tolist(), "coefficients": model.coef_.tolist(), "intercept": model.intercept_.tolist(),
                "feature_blocks": ["claim_tfidf", "evidence_tfidf", "absolute_difference", "elementwise_product", "six_lexical_features"],
                "model_name": settings["name"], "temperature": None, "C": c, "seed": seed}
    ctx.publish_json(MODEL, artifact)

    binary = io.BytesIO()
    joblib.dump({"vectorizer": vectorizer, "classifier": model, "labels": LABELS}, binary)
    ctx.store.publish_bytes(MODEL_BINARY, binary.getvalue())

    ctx.publish_json(VALIDATION, [
        {"id": r["id"], "claim_id": r["claim_id"], "label": r["label"], "prediction": LABELS[int(p)],
         "probabilities": pr.tolist(), "logits": lg.tolist()}
        for r, p, pr, lg in zip(val, predicted, probabilities, logits)])

    rows = ctx.read(p03_easy_nei.PAIRS)
    manifest = ctx.read(p02_splits.MANIFEST)
    imported = ctx.read(p01_import.REPORT)
    summary = {
        "model_name": settings["name"], "run_id": ctx.config["run_id"], "seed": seed, "device": "CPU",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seconds": round(time.perf_counter() - started, 2),
        "total_pairs": len(rows), "total_claims": len(manifest), "corpus_documents": imported["corpus_documents"],
        "claim_groups": len({r["group_id"] for r in manifest}),
        "vocabulary_size": len(vectorizer.vocabulary_), "features": int(x_fit.shape[1]), "selected_C": c, "candidates": candidates,
        "split_counts": dict(Counter(r["split"] for r in rows)),
        "split_claims": dict(Counter(r["split"] for r in manifest)),
        "label_counts": dict(Counter(r["label"] for r in rows)),
        "validation": {"accuracy": float(accuracy_score(y_val, predicted)), "macro_f1": float(score),
                       "nei_f1": float(f1_score(y_val, predicted, labels=[2], average="macro", zero_division=0)),
                       "confusion_matrix": confusion_matrix(y_val, predicted, labels=[0, 1, 2]).tolist(), "count": len(val)},
        "split_overlap": 0, "source": ctx.config["dataset"]["source"], "dataset_url": ctx.config["dataset"]["url"],
        "raw_sha256": imported["raw_sha256"],
        "model_sha256": hashlib.sha256(binary.getvalue()).hexdigest(),
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__, "numpy": np.__version__, "scipy": scipy.__version__},
        "limitations": [
            "Lexical baseline; it compares wording and cannot establish scientific truth.",
            "Model-validation data was used to choose C, so validation scores are not final results.",
            "Easy NEI is built from low-overlap uncited passages and is not manually reviewed.",
            "Final results come only from the frozen easy and hard tests scored in P08 and evaluated in P10."],
    }
    ctx.publish_json(SUMMARY, summary)
    return f"C={c}, validation Macro-F1 {score:.4f}"
