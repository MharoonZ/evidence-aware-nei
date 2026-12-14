"""P10 - Evaluate both final tests before and after calibration, with plots and error analysis."""
from ..common import LABELS, words
from ..evaluator import CALIBRATION_STATES, METRICS, TESTS, evaluate, metric_table, unpack
from .. import plots
from . import p06_freeze, p08_score, p09_calibrate

ID = "P10"
NAME = "Evaluation and error analysis"
DEPENDS = ["P09"]
CONFIG_KEYS = ["metrics", "class_order"]

METRICS_FILE = "artifacts/evaluation/metrics.json"
ERRORS = "artifacts/evaluation/hard-nei-errors.json"
PLOTS = {"reliability": "artifacts/evaluation/plots/reliability.svg",
         "confidence-histogram": "artifacts/evaluation/plots/confidence-histogram.svg",
         "metric-comparison": "artifacts/evaluation/plots/metric-comparison.svg"}
SCORE_FILES = {"easy": p08_score.score_file("easy-test"), "hard": p08_score.score_file("hard-test")}
TEST_FILES = {"easy": p06_freeze.EASY_TEST, "hard": p06_freeze.HARD_TEST}


def inputs(config):
    return list(SCORE_FILES.values()) + [p09_calibrate.TEMPERATURE] + list(TEST_FILES.values())


def run(ctx):
    bins = ctx.config["metrics"]["ece_bins"]
    saved = {test: ctx.read(path) for test, path in SCORE_FILES.items()}
    calibration = ctx.read(p09_calibrate.TEMPERATURE)
    temperature = calibration["temperature"]
    provisional = any(s["provisional"] for s in saved.values())
    model = saved["easy"]["model"]
    scores = {test: unpack(saved[test]) for test in TESTS}

    results = {(test, state): evaluate(*scores[test], temperature if state == "calibrated" else 1.0, bins)
               for test in TESTS for state in CALIBRATION_STATES}
    table = metric_table(model, scores, temperature, bins)
    value = {(m["test"], m["calibration"], m["metric"]): m["value"] for m in table}

    conditions = [{"test": test, "calibration": state, "pairs": r["pairs"], "metrics": r["metrics"],
                   "accuracy": r["accuracy"], "mean_confidence": r["mean_confidence"],
                   "confusion_matrix": r["confusion_matrix"], "per_class": r["per_class"], "reliability": r["reliability"]}
                  for (test, state), r in results.items()]
    shift = [{"calibration": state, "metric": metric, "easy": value[("easy", state, metric)], "hard": value[("hard", state, metric)],
              "difference": value[("hard", state, metric)] - value[("easy", state, metric)]}
             for state in CALIBRATION_STATES for metric in METRICS]

    # Confidence on the matched NEI rows only: the part of the test that changes.
    nei_confidence = {}
    for test in TESTS:
        rows = [i for i, row in enumerate(saved[test]["rows"]) if row["label"] == "NEI"]
        for state in CALIBRATION_STATES:
            r = results[(test, state)]
            wrong = [i for i in rows if LABELS[int(r["predicted"][i])] != "NEI"]
            nei_confidence[f"{test}/{state}"] = {
                "nei_pairs": len(rows), "predicted_nei": len(rows) - len(wrong), "wrong": len(wrong),
                "mean_confidence": float(r["confidence"][rows].mean()),
                "mean_confidence_when_wrong": float(r["confidence"][wrong].mean()) if wrong else None,
                "wrong_with_confidence_at_least_0.8": int(sum(1 for i in wrong if r["confidence"][i] >= 0.8))}

    ctx.publish_json(METRICS_FILE, {
        "run_id": ctx.config["run_id"], "model": model, "class_order": LABELS, "provisional": provisional,
        "temperature": temperature, "metric_settings": ctx.config["metrics"],
        "metrics": table, "conditions": conditions, "shift": shift, "nei_confidence": nei_confidence,
        "calibration_set": {key: calibration[key] for key in ("pairs", "nll_before", "nll_after", "ece_before", "ece_after")},
        "note": "Temperature scaling does not change which label is predicted, so NEI-F1 and Macro-F1 are the same "
                "before and after calibration; only ECE and Brier score can change."})

    # Traceable table of hard NEI pairs the model did not label NEI.
    hard_rows = {r["id"]: r for r in ctx.read(TEST_FILES["hard"])}
    easy_by_claim = {row["claim_id"]: i for i, row in enumerate(saved["easy"]["rows"]) if row["label"] == "NEI"}
    raw, scaled = results[("hard", "uncalibrated")], results[("hard", "calibrated")]
    easy_raw = results[("easy", "uncalibrated")]
    errors = []
    for i, row in enumerate(saved["hard"]["rows"]):
        if row["label"] != "NEI" or LABELS[int(raw["predicted"][i])] == "NEI":
            continue
        pair = hard_rows[row["id"]]
        claim_words, evidence_words = words(pair["claim"]), words(pair["evidence"])
        j = easy_by_claim[row["claim_id"]]
        errors.append({
            "id": row["id"], "claim_id": row["claim_id"], "claim": pair["claim"], "evidence": pair["evidence"],
            "evidence_id": pair["evidence_id"], "source_title": pair["source_title"], "sentence_ids": pair["sentence_ids"],
            "predicted": LABELS[int(raw["predicted"][i])],
            "confidence_uncalibrated": float(raw["confidence"][i]), "confidence_calibrated": float(scaled["confidence"][i]),
            "nei_probability_uncalibrated": float(raw["probabilities"][i][LABELS.index("NEI")]),
            "claim_coverage": len(claim_words & evidence_words) / max(len(claim_words), 1),
            "shared_words": sorted(claim_words & evidence_words),
            "easy_pair_prediction": LABELS[int(easy_raw["predicted"][j])],
            "easy_pair_confidence": float(easy_raw["confidence"][j])})
    errors.sort(key=lambda e: -e["confidence_uncalibrated"])
    hard_nei = sum(1 for row in saved["hard"]["rows"] if row["label"] == "NEI")
    ctx.publish_json(ERRORS, {
        "provisional": provisional, "hard_nei_pairs": hard_nei, "errors": len(errors),
        "error_rate": len(errors) / hard_nei,
        "predicted_as": {label: sum(1 for e in errors if e["predicted"] == label) for label in ("SUPPORT", "REFUTE")},
        "same_claim_correct_on_easy_test": sum(1 for e in errors if e["easy_pair_prediction"] == "NEI"),
        "mean_claim_coverage_of_errors": sum(e["claim_coverage"] for e in errors) / len(errors) if errors else None,
        "rows": errors})

    by_key = {key: dict(conditions[i], **{}) for i, key in enumerate(results)}
    ctx.store.publish_text(PLOTS["reliability"], plots.reliability_figure(by_key, provisional))
    ctx.store.publish_text(PLOTS["confidence-histogram"], plots.histogram_figure(by_key, provisional))
    ctx.store.publish_text(PLOTS["metric-comparison"], plots.metric_figure(table, provisional))
    return (f"16 metrics; hard NEI-F1 {value[('hard', 'uncalibrated', 'nei_f1')]:.3f} vs easy "
            f"{value[('easy', 'uncalibrated', 'nei_f1')]:.3f}; {len(errors)} hard NEI errors")
