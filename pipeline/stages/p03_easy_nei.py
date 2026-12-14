"""P03 - Build the claim-evidence pairs and one easy (unrelated) NEI pair per claim."""
from collections import Counter
import random

from ..common import LABELS, load_lines, words
from . import p01_import, p02_splits

ID = "P03"
NAME = "Easy NEI generation"
DEPENDS = ["P02"]
CONFIG_KEYS = ["easy_nei", "splits", "class_order"]

PAIRS = "data/pairs.json"
REPORT = "data/stages/p03-pairs-report.json"


def split_file(name):
    return f"data/splits/{name}.json"


def inputs(config):
    return [p01_import.CORPUS, p01_import.CLAIMS, p02_splits.MANIFEST, p02_splits.RNG_STATE]


def run(ctx):
    corpus = {str(doc["doc_id"]): doc for doc in load_lines(ctx.root / p01_import.CORPUS)}
    claims = ctx.read(p01_import.CLAIMS)
    assignment = {row["claim_id"]: row for row in ctx.read(p02_splits.MANIFEST)}
    saved = ctx.read(p02_splits.RNG_STATE)
    rng = random.Random()
    rng.setstate((saved["version"], tuple(saved["state"]), saved["gauss_next"]))

    limit = ctx.config["easy_nei"]["max_jaccard"]
    attempts = ctx.config["easy_nei"]["max_attempts"]
    doc_ids = sorted(corpus)
    rows = []
    for claim in claims:
        claim_id = claim["claim_id"]
        group_id, split = assignment[claim_id]["group_id"], assignment[claim_id]["split"]
        annotated = [{
            "id": f"{claim_id}-{e['doc_id']}-rationale", "claim_id": claim_id, "group_id": group_id,
            "claim": claim["claim"], "evidence": e["text"], "evidence_id": e["doc_id"],
            "source_title": e["source_title"], "sentence_ids": e["sentence_ids"],
            "label": e["label"], "construction": "annotated-rationale", "split": split,
        } for e in claim["evidence"]]
        rows.extend(annotated)

        # An unrelated passage of the same sentence count as the real evidence,
        # so passage length does not give the label away.
        excluded = set(claim["cited_doc_ids"]) | set(claim["evidence_doc_ids"])
        sentence_count = max(1, len(annotated[0]["sentence_ids"]) if annotated else 1)
        for _ in range(attempts):
            doc_id = rng.choice(doc_ids)
            if doc_id in excluded:
                continue
            abstract = corpus[doc_id]["abstract"]
            if len(abstract) < sentence_count:
                continue
            at = rng.randrange(len(abstract) - sentence_count + 1)
            evidence = " ".join(abstract[at:at + sentence_count])
            claim_words, evidence_words = words(claim["claim"]), words(evidence)
            if len(claim_words & evidence_words) / max(len(claim_words | evidence_words), 1) <= limit:
                break
        else:
            raise RuntimeError(f"Cannot generate an unrelated passage for claim {claim_id}")
        rows.append({
            "id": f"{claim_id}-{doc_id}-easy", "claim_id": claim_id, "group_id": group_id,
            "claim": claim["claim"], "evidence": evidence, "evidence_id": doc_id,
            "source_title": corpus[doc_id]["title"], "sentence_ids": list(range(at, at + sentence_count)),
            "label": "NEI", "construction": "easy-unrelated", "split": split,
        })

    names = ctx.config["splits"]["names"]
    for name in names:
        if {r["label"] for r in rows if r["split"] == name} != set(LABELS):
            raise AssertionError(f"Split {name} does not contain all three labels")
    if len({r["id"] for r in rows}) != len(rows):
        raise AssertionError("Duplicate pair IDs")

    ctx.publish_json(PAIRS, rows)
    for name in names:
        ctx.publish_json(split_file(name), [r for r in rows if r["split"] == name])
    report = {
        "pairs": len(rows),
        "pairs_per_split": dict(Counter(r["split"] for r in rows)),
        "pairs_per_label": dict(Counter(r["label"] for r in rows)),
        "easy_nei_pairs": sum(1 for r in rows if r["construction"] == "easy-unrelated"),
    }
    ctx.publish_json(REPORT, report)
    return f"{report['pairs']} pairs, {report['easy_nei_pairs']} easy NEI"
