"""P01 - Import and normalise the public SciFact records."""
from collections import Counter

from ..common import load_lines, sha256_file

ID = "P01"
NAME = "Import and normalise SciFact"
DEPENDS = []
CONFIG_KEYS = ["dataset", "class_order"]

CORPUS = "data/raw/corpus.jsonl"
CLAIM_FILES = ["data/raw/claims_train.jsonl", "data/raw/claims_dev.jsonl"]
CLAIMS = "data/stages/p01-claims.json"
REPORT = "data/stages/p01-import-report.json"


def inputs(config):
    return [CORPUS] + CLAIM_FILES


def run(ctx):
    missing = [p for p in inputs(ctx.config) if not (ctx.root / p).is_file()]
    if missing:
        raise FileNotFoundError("Missing SciFact files (" + ", ".join(missing) + "). Run: python scripts/download_data.py")
    # The experiment is fixed to one SciFact release. A file that differs from it would silently
    # change every later result, so it is refused here.
    pinned = ctx.config["dataset"].get("sha256", {})
    different = [p.rsplit("/", 1)[1] for p in inputs(ctx.config)
                 if p.rsplit("/", 1)[1] in pinned and sha256_file(ctx.root / p) != pinned[p.rsplit("/", 1)[1]]]
    if different:
        raise ValueError("Not the SciFact release this experiment is fixed to: " + ", ".join(different) + " (SHA-256 differs from "
                         "dataset.sha256 in pipeline/config.json). Download the files again with: python scripts/download_data.py")
    corpus = {str(doc["doc_id"]): doc for doc in load_lines(ctx.root / CORPUS)}
    raw_claims = [claim for path in CLAIM_FILES for claim in load_lines(ctx.root / path)]

    records = []
    for claim in raw_claims:
        evidence = []
        for doc_id, rationales in claim["evidence"].items():
            if not rationales:
                continue
            doc_id = str(doc_id)
            abstract = corpus[doc_id]["abstract"]
            first = rationales[0]
            evidence.append({
                "doc_id": doc_id,
                # SciFact says CONTRADICT; the project's label set says REFUTE.
                "label": "REFUTE" if first["label"] == "CONTRADICT" else "SUPPORT",
                "sentence_ids": first["sentences"],
                "text": " ".join(abstract[i] for i in first["sentences"]),
                "source_title": corpus[doc_id]["title"],
                "rationale_sets": len(rationales),
                "all_rationale_sentence_ids": sorted({i for r in rationales for i in r["sentences"]}),
            })
        records.append({
            "claim_id": str(claim["id"]),
            "claim": claim["claim"],
            "cited_doc_ids": [str(d) for d in claim["cited_doc_ids"]],
            "evidence_doc_ids": [str(d) for d in claim["evidence"]],
            "evidence": evidence,
        })

    ids = [r["claim_id"] for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate claim IDs in the SciFact claim files")
    for record in records:
        unknown = [d for d in record["cited_doc_ids"] + record["evidence_doc_ids"] if d not in corpus]
        if unknown:
            raise ValueError(f"Claim {record['claim_id']} refers to documents missing from the corpus: {unknown}")

    labels = Counter(e["label"] for r in records for e in r["evidence"])
    report = {
        "claims": len(records),
        "corpus_documents": len(corpus),
        "claims_with_evidence": sum(1 for r in records if r["evidence"]),
        "claims_without_evidence": sum(1 for r in records if not r["evidence"]),
        "annotated_pairs": dict(labels),
        "evidence_with_more_than_one_rationale_set": sum(1 for r in records for e in r["evidence"] if e["rationale_sets"] > 1),
        "raw_sha256": {p.rsplit("/", 1)[1]: sha256_file(ctx.root / p) for p in inputs(ctx.config)},
    }
    ctx.publish_json(CLAIMS, records)
    ctx.publish_json(REPORT, report)
    return f"{report['claims']} claims, {report['corpus_documents']} documents"
