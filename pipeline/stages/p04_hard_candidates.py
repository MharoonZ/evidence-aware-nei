"""P04 - Select hard NEI candidates: related passages that should not settle the claim.

For every final-test claim the stage looks inside the papers the claim cites
and takes the passage that shares the most wording with the claim while
avoiding every sentence an annotator marked as evidence. Whether such a
passage is really insufficient is a human judgement, made in P05.
"""
from ..common import load_lines, words
from . import p01_import, p02_splits, p03_easy_nei

ID = "P04"
NAME = "Hard NEI candidate selection"
DEPENDS = ["P03"]
CONFIG_KEYS = ["hard_nei"]

CANDIDATES = "data/hard/candidates.json"
REPORT = "data/stages/p04-candidate-report.json"


def inputs(config):
    return [p01_import.CORPUS, p01_import.CLAIMS, p02_splits.MANIFEST, p03_easy_nei.PAIRS]


def best_window(claim_words, abstract, blocked, length):
    """Highest-overlap run of `length` consecutive sentences that avoids blocked sentences."""
    best = None
    for start in range(len(abstract) - length + 1):
        sentence_ids = list(range(start, start + length))
        if blocked.intersection(sentence_ids):
            continue
        text = " ".join(abstract[i] for i in sentence_ids)
        passage_words = words(text)
        shared = len(claim_words & passage_words)
        coverage = shared / max(len(claim_words), 1)
        jaccard = shared / max(len(claim_words | passage_words), 1)
        key = (coverage, jaccard, -start)
        if best is None or key > best[0]:
            best = (key, sentence_ids, text, coverage, jaccard)
    return best


def run(ctx):
    target = ctx.config["hard_nei"]["split"]
    corpus = {str(doc["doc_id"]): doc for doc in load_lines(ctx.root / p01_import.CORPUS)}
    claims = {c["claim_id"]: c for c in ctx.read(p01_import.CLAIMS)}
    assignment = [row for row in ctx.read(p02_splits.MANIFEST) if row["split"] == target]
    easy = {r["claim_id"]: r for r in ctx.read(p03_easy_nei.PAIRS) if r["construction"] == "easy-unrelated"}

    candidates, without = [], []
    for row in assignment:
        claim = claims[row["claim_id"]]
        claim_words = words(claim["claim"])
        rationale = {e["doc_id"]: set(e["all_rationale_sentence_ids"]) for e in claim["evidence"]}
        length = len(easy[claim["claim_id"]]["sentence_ids"])
        chosen = None
        # Prefer the same passage length as the matched easy pair; shorten only if nothing fits.
        for size in range(length, 0, -1):
            for doc_id in sorted(set(claim["cited_doc_ids"]) | set(rationale)):
                abstract = corpus[doc_id]["abstract"]
                found = best_window(claim_words, abstract, rationale.get(doc_id, set()), size)
                if found and (chosen is None or (found[0], doc_id) > (chosen[1][0], chosen[0])):
                    chosen = (doc_id, found)
            if chosen:
                break
        if chosen is None:
            without.append(claim["claim_id"])
            continue
        doc_id, (_, sentence_ids, text, coverage, jaccard) = chosen
        candidates.append({
            "id": f"{claim['claim_id']}-{doc_id}-hard", "claim_id": claim["claim_id"], "group_id": row["group_id"],
            "claim": claim["claim"], "evidence": text, "evidence_id": doc_id,
            "source_title": corpus[doc_id]["title"], "sentence_ids": sentence_ids,
            "label": "NEI", "construction": "hard-related", "split": target,
            "claim_coverage": round(coverage, 6), "jaccard": round(jaccard, 6),
            "source_kind": "evidence-paper-outside-rationale" if doc_id in rationale else "cited-paper-without-evidence",
            "easy_pair_id": easy[claim["claim_id"]]["id"],
            "annotated_evidence": [{"evidence_id": e["doc_id"], "label": e["label"], "evidence": e["text"]} for e in claim["evidence"]],
        })

    if len({c["id"] for c in candidates}) != len(candidates):
        raise AssertionError("Duplicate hard NEI candidate IDs")
    report = {
        "split": target, "claims": len(assignment), "candidates": len(candidates), "claims_without_candidate": without,
        "from_cited_paper_without_evidence": sum(1 for c in candidates if c["source_kind"] == "cited-paper-without-evidence"),
        "from_evidence_paper_outside_rationale": sum(1 for c in candidates if c["source_kind"] == "evidence-paper-outside-rationale"),
        "mean_claim_coverage": round(sum(c["claim_coverage"] for c in candidates) / max(len(candidates), 1), 6),
        "same_length_as_easy_pair": sum(1 for c in candidates if len(c["sentence_ids"]) == len(easy[c["claim_id"]]["sentence_ids"])),
    }
    ctx.publish_json(CANDIDATES, candidates)
    ctx.publish_json(REPORT, report)
    return f"{len(candidates)} candidates for {len(assignment)} {target} claims"
