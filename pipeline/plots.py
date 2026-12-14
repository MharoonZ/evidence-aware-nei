"""SVG figures for the evaluation, written without a plotting library.

Colour identifies the test everywhere: blue is the easy test, orange is the
hard test. Each figure is a grid of small panels that share one scale.
"""
from xml.sax.saxutils import escape

COLOR = {"easy": "#257de0", "hard": "#f47230"}
INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
FONT = "font-family=\"Segoe UI, Arial, sans-serif\""
TEST_NAME = {"easy": "Easy test", "hard": "Hard test"}
STATE_NAME = {"uncalibrated": "before calibration", "calibrated": "after calibration"}
METRIC_NAME = {"nei_f1": "NEI-F1", "macro_f1": "Macro-F1", "ece": "ECE (10 bins)", "brier": "Brier score"}
HIGHER_IS_BETTER = {"nei_f1": True, "macro_f1": True, "ece": False, "brier": False}


def text(x, y, value, size=12, fill=INK, anchor="start", weight="normal"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}" {FONT}>{escape(str(value))}</text>')


def document(width, height, title, body, note=None):
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img">',
             f"<title>{escape(title)}</title>",
             f'<rect width="{width}" height="{height}" fill="{SURFACE}"/>',
             text(24, 30, title, 15, INK, "start", "600")]
    if note:
        parts.append(text(24, 49, note, 11.5, MUTED))
    parts.extend(body)
    parts.append("</svg>")
    return "\n".join(parts)


def legend(x, y):
    parts = []
    for i, test in enumerate(("easy", "hard")):
        left = x + i * 110
        parts.append(f'<rect x="{left}" y="{y - 9}" width="10" height="10" rx="2" fill="{COLOR[test]}"/>')
        parts.append(text(left + 16, y, TEST_NAME[test], 11.5, MUTED))
    return parts


def frame(left, top, size_x, size_y, x_ticks, y_ticks, y_max, x_label=None, y_label=None, y_format="{:.1f}"):
    """Axes of one panel: horizontal grid lines, tick labels and optional axis titles."""
    parts = []
    for tick in y_ticks:
        y = top + size_y - tick / y_max * size_y
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + size_x}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(text(left - 7, y + 4, y_format.format(tick), 10.5, MUTED, "end"))
    for tick in x_ticks:
        x = left + tick * size_x
        parts.append(text(x, top + size_y + 15, f"{tick:.1f}", 10.5, MUTED, "middle"))
    parts.append(f'<line x1="{left}" y1="{top + size_y}" x2="{left + size_x}" y2="{top + size_y}" stroke="{MUTED}" stroke-width="1"/>')
    if x_label:
        parts.append(text(left + size_x / 2, top + size_y + 32, x_label, 11, MUTED, "middle"))
    if y_label:
        cx, cy = left - 36, top + size_y / 2
        parts.append(f'<text x="{cx}" y="{cy}" font-size="11" fill="{MUTED}" text-anchor="middle" {FONT} '
                     f'transform="rotate(-90 {cx} {cy})">{escape(y_label)}</text>')
    return parts


def reliability_figure(conditions, provisional):
    """Accuracy against confidence per bin; a calibrated model sits on the diagonal."""
    size, gap_x, gap_y, left0, top0 = 230, 86, 96, 72, 104
    body = legend(left0, 74)
    for row, test in enumerate(("easy", "hard")):
        for column, state in enumerate(("uncalibrated", "calibrated")):
            condition = conditions[(test, state)]
            left, top = left0 + column * (size + gap_x), top0 + row * (size + gap_y)
            body.append(text(left, top - 12, f"{TEST_NAME[test]}, {STATE_NAME[state]}", 12, INK, "start", "600"))
            body.extend(frame(left, top, size, size, [0, 0.2, 0.4, 0.6, 0.8, 1.0], [0, 0.2, 0.4, 0.6, 0.8, 1.0], 1.0,
                              "Confidence", "Accuracy"))
            body.append(f'<line x1="{left}" y1="{top + size}" x2="{left + size}" y2="{top}" stroke="{MUTED}" '
                        f'stroke-width="1" stroke-dasharray="4 4"/>')
            points = [(left + b["confidence"] * size, top + size - b["accuracy"] * size, b)
                      for b in condition["reliability"] if b["count"]]
            if len(points) > 1:
                path = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in points)
                body.append(f'<polyline points="{path}" fill="none" stroke="{COLOR[test]}" stroke-width="2" stroke-linejoin="round"/>')
            for x, y, b in points:
                body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{COLOR[test]}" stroke="{SURFACE}" stroke-width="2">'
                            f'<title>Confidence {b["confidence"]:.3f}, accuracy {b["accuracy"]:.3f}, {b["count"]} pairs</title></circle>')
            body.append(text(left + 8, top + 16, f'ECE {condition["metrics"]["ece"]:.4f}', 11.5, INK))
    note = "Dashed line: perfect calibration. Points below it are overconfident."
    if provisional:
        note += " Provisional: hard NEI not yet human-reviewed."
    return document(2 * size + gap_x + left0 + 40, 2 * size + gap_y + top0 + 50, "Reliability diagrams", body, note)


def histogram_figure(conditions, provisional):
    """Share of predictions in each confidence bin."""
    size_x, size_y, gap_x, gap_y, left0, top0 = 250, 150, 76, 92, 72, 104
    peak = max(b["count"] / c["pairs"] for c in conditions.values() for b in c["reliability"])
    y_max = max(0.2, -(-peak * 10 // 1) / 10)
    ticks = [round(y_max * i / 4, 3) for i in range(5)]
    body = legend(left0, 74)
    for row, test in enumerate(("easy", "hard")):
        for column, state in enumerate(("uncalibrated", "calibrated")):
            condition = conditions[(test, state)]
            left, top = left0 + column * (size_x + gap_x), top0 + row * (size_y + gap_y)
            body.append(text(left, top - 12, f"{TEST_NAME[test]}, {STATE_NAME[state]}", 12, INK, "start", "600"))
            body.extend(frame(left, top, size_x, size_y, [0, 0.2, 0.4, 0.6, 0.8, 1.0], ticks, y_max,
                              "Confidence", "Share of pairs", "{:.0%}"))
            width = size_x / len(condition["reliability"])
            for b in condition["reliability"]:
                if not b["count"]:
                    continue
                share = b["count"] / condition["pairs"]
                height = share / y_max * size_y
                x, y = left + (b["bin"] - 1) * width + 1, top + size_y - height
                body.append(f'<path d="M{x:.1f},{top + size_y:.1f} V{y + min(3, height):.1f} Q{x:.1f},{y:.1f} {x + min(3, height):.1f},{y:.1f} '
                            f'H{x + width - 2 - min(3, height):.1f} Q{x + width - 2:.1f},{y:.1f} {x + width - 2:.1f},{y + min(3, height):.1f} '
                            f'V{top + size_y:.1f} Z" fill="{COLOR[test]}">'
                            f'<title>Confidence {b["lower"]:.1f} to {b["upper"]:.1f}: {b["count"]} pairs ({share:.1%})</title></path>')
            body.append(text(left + 8, top + 14, f'Mean confidence {condition["mean_confidence"]:.3f}, accuracy {condition["accuracy"]:.3f}', 11, INK))
    note = "Confidence is the probability of the predicted label."
    if provisional:
        note += " Provisional: hard NEI not yet human-reviewed."
    return document(2 * size_x + gap_x + left0 + 40, 2 * size_y + gap_y + top0 + 50, "Confidence histograms", body, note)


def metric_figure(metrics, provisional):
    """One panel per metric: easy and hard test, before and after calibration."""
    size_x, size_y, gap_x, left0, top0 = 170, 190, 44, 40, 136
    value = {(m["test"], m["calibration"], m["metric"]): m["value"] for m in metrics}
    body = legend(left0, 74)
    for index, metric in enumerate(("nei_f1", "macro_f1", "ece", "brier")):
        left = left0 + index * (size_x + gap_x)
        peak = max(value[(t, s, metric)] for t in ("easy", "hard") for s in ("uncalibrated", "calibrated"))
        y_max = 1.1 if HIGHER_IS_BETTER[metric] else max(0.1, -(-peak * 1.15 * 10 // 1) / 10)
        direction = "higher is better" if HIGHER_IS_BETTER[metric] else "lower is better"
        body.append(text(left, top0 - 26, METRIC_NAME[metric], 12, INK, "start", "600"))
        body.append(text(left, top0 - 11, direction, 10.5, MUTED))
        for tick in [y_max * i / 4 for i in range(5)]:
            y = top0 + size_y - tick / y_max * size_y
            body.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + size_x}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
        body.append(f'<line x1="{left}" y1="{top0 + size_y}" x2="{left + size_x}" y2="{top0 + size_y}" stroke="{MUTED}" stroke-width="1"/>')
        bar = 30
        for group, state in enumerate(("uncalibrated", "calibrated")):
            centre = left + size_x * (0.27 + 0.46 * group)
            for offset, test in ((-bar - 1, "easy"), (1, "hard")):
                amount = value[(test, state, metric)]
                height = amount / y_max * size_y
                x, y = centre + offset, top0 + size_y - height
                r = min(4, height)
                body.append(f'<path d="M{x:.1f},{top0 + size_y:.1f} V{y + r:.1f} Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f} H{x + bar - r:.1f} '
                            f'Q{x + bar:.1f},{y:.1f} {x + bar:.1f},{y + r:.1f} V{top0 + size_y:.1f} Z" fill="{COLOR[test]}">'
                            f'<title>{TEST_NAME[test]}, {STATE_NAME[state]}: {amount:.6f}</title></path>')
                body.append(text(x + bar / 2, y - 5, f"{amount:.3f}", 10.5, INK, "middle"))
            body.append(text(centre, top0 + size_y + 16, "before" if state == "uncalibrated" else "after", 11, MUTED, "middle"))
    note = "Before and after temperature scaling. Easy and hard tests share all SUPPORT and REFUTE rows."
    if provisional:
        note += " Provisional: hard NEI not yet human-reviewed."
    return document(4 * size_x + 3 * gap_x + left0 + 30, top0 + size_y + 40, "Easy test against hard test", body, note)
