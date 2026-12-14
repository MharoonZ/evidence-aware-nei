"""Evaluator: the one place where probabilities and metrics are computed.

P09, P10 and the ReproducibilityValidator all call these functions, so an
evaluation replay uses exactly the code that produced the original numbers.
"""
import numpy as np

from .common import LABELS

METRICS = ["nei_f1", "macro_f1", "ece", "brier"]
TESTS = ["easy", "hard"]
CALIBRATION_STATES = ["uncalibrated", "calibrated"]
NEI = LABELS.index("NEI")


def softmax(logits, temperature=1.0):
    """Class probabilities from raw scores divided by the temperature."""
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    exp = np.exp(scaled)
    return exp / exp.sum(axis=1, keepdims=True)


def nll(logits, labels, temperature=1.0):
    """Mean negative log-likelihood of the true labels."""
    probabilities = softmax(logits, temperature)
    picked = probabilities[np.arange(len(labels)), np.asarray(labels)]
    return float(-np.log(np.clip(picked, 1e-300, None)).mean())


def confusion(labels, predicted, classes=len(LABELS)):
    matrix = np.zeros((classes, classes), dtype=np.int64)
    for truth, guess in zip(labels, predicted):
        matrix[truth, guess] += 1
    return matrix


def per_class(matrix):
    rows = []
    for k in range(matrix.shape[0]):
        true_positive = int(matrix[k, k])
        predicted, actual = int(matrix[:, k].sum()), int(matrix[k, :].sum())
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / actual if actual else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({"label": LABELS[k], "precision": precision, "recall": recall, "f1": f1, "support": actual})
    return rows


def reliability_bins(confidence, correct, bins):
    """Equal-width bins over (0, 1], closed on the right."""
    index = np.clip(np.ceil(confidence * bins).astype(int) - 1, 0, bins - 1)
    rows = []
    for b in range(bins):
        inside = index == b
        count = int(inside.sum())
        rows.append({"bin": b + 1, "lower": b / bins, "upper": (b + 1) / bins, "count": count,
                     "accuracy": float(correct[inside].mean()) if count else None,
                     "confidence": float(confidence[inside].mean()) if count else None})
    return rows


def expected_calibration_error(bins, total):
    return float(sum(b["count"] / total * abs(b["accuracy"] - b["confidence"]) for b in bins if b["count"]))


def brier_score(probabilities, labels):
    """Mean over pairs of the squared error summed over the classes (range 0 to 2)."""
    target = np.zeros_like(probabilities)
    target[np.arange(len(labels)), labels] = 1.0
    return float(((probabilities - target) ** 2).sum(axis=1).mean())


def evaluate(logits, labels, temperature=1.0, bins=10):
    """Everything reported for one test under one calibration state."""
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = softmax(logits, temperature)
    predicted = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    correct = (predicted == labels).astype(np.float64)
    matrix = confusion(labels, predicted)
    classes = per_class(matrix)
    reliability = reliability_bins(confidence, correct, bins)
    return {
        "pairs": int(len(labels)),
        "metrics": {
            "nei_f1": classes[NEI]["f1"],
            "macro_f1": float(np.mean([c["f1"] for c in classes])),
            "ece": expected_calibration_error(reliability, len(labels)),
            "brier": brier_score(probabilities, labels),
        },
        "accuracy": float(correct.mean()),
        "mean_confidence": float(confidence.mean()),
        "confusion_matrix": matrix.tolist(),
        "per_class": classes,
        "reliability": reliability,
        "probabilities": probabilities,
        "predicted": predicted,
        "confidence": confidence,
    }


def metric_table(model, scores, temperature, bins=10):
    """The 4 metrics x 2 tests x 2 calibration states = 16 reported values.

    scores -- {"easy": (logits, labels), "hard": (logits, labels)}
    """
    rows = []
    for test in TESTS:
        logits, labels = scores[test]
        for state in CALIBRATION_STATES:
            result = evaluate(logits, labels, temperature if state == "calibrated" else 1.0, bins)
            for metric in METRICS:
                rows.append({"model": model, "test": test, "calibration": state, "metric": metric,
                             "value": result["metrics"][metric]})
    return rows


def unpack(score_file):
    """(logits, label indices) from a saved score file."""
    logits = np.array([row["logits"] for row in score_file["rows"]], dtype=np.float64)
    labels = np.array([score_file["class_order"].index(row["label"]) for row in score_file["rows"]], dtype=np.int64)
    return logits, labels
