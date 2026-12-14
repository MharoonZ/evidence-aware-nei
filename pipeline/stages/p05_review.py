"""P05 - Adjudicate the human reviews of the hard NEI candidates.

The judgement itself is made by people on the review page of the workbench;
the backend stores every decision in data/hard/reviews.json. This stage only
reads those decisions and applies the acceptance rule.

Policies
  two-reviewer            A candidate is accepted when two different reviewers
                          both answer "insufficient". The stage waits until
                          every candidate has two reviews.
  provisional-unreviewed  Rehearsal mode for running the remaining stages
                          before the review is finished. No human decision is
                          used, and every output derived from it is marked
                          provisional. Not for reported results.
"""
from collections import Counter

from ..controller import WaitingForInput
from . import p04_hard_candidates

ID = "P05"
NAME = "Hard NEI human review"
DEPENDS = ["P04"]
CONFIG_KEYS = ["review"]

REVIEWS = "data/hard/reviews.json"
ADJUDICATED = "data/hard/adjudicated.json"


def inputs(config):
    if config["review"]["policy"] == "two-reviewer":
        return [p04_hard_candidates.CANDIDATES, REVIEWS]
    return [p04_hard_candidates.CANDIDATES]


def latest_reviews(path, valid_ids, decisions):
    """Latest decision of each reviewer for each candidate, in the order first recorded."""
    if not path.is_file():
        return {}
    import json
    by_candidate = {}
    for review in json.loads(path.read_text(encoding="utf-8")).get("reviews", []):
        reviewer = " ".join(str(review.get("reviewer", "")).split()).lower()
        if review.get("candidate_id") not in valid_ids or review.get("decision") not in decisions or not reviewer:
            continue
        by_candidate.setdefault(review["candidate_id"], {})[reviewer] = review["decision"]
    return by_candidate


def cohen_kappa(pairs, categories):
    if not pairs:
        return None
    n = len(pairs)
    observed = sum(1 for a, b in pairs if a == b) / n
    first, second = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    expected = sum(first[c] * second[c] for c in categories) / (n * n)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def run(ctx):
    settings = ctx.config["review"]
    candidates = ctx.read(p04_hard_candidates.CANDIDATES)
    if settings["policy"] == "provisional-unreviewed":
        floor = settings["provisional_min_claim_coverage"]
        decisions = [{"candidate_id": c["id"], "claim_id": c["claim_id"],
                      "status": "accepted" if c["claim_coverage"] >= floor else "rejected",
                      "basis": "provisional-unreviewed", "reviews": []} for c in candidates]
        agreement, provisional, reviewers = None, True, 0
    else:
        required = settings["required_reviewers"]
        reviews = latest_reviews(ctx.root / REVIEWS, {c["id"] for c in candidates}, settings["decisions"])
        done = sum(1 for c in candidates if len(reviews.get(c["id"], {})) >= required)
        if done < len(candidates):
            raise WaitingForInput(f"{done} of {len(candidates)} hard NEI candidates have {required} independent reviews. "
                                  "Record the remaining decisions on the Hard NEI review page, then run the pipeline again.")
        # Reviewer names stay in reviews.json; published results use R1, R2, ...
        alias = {}
        for candidate in candidates:
            for name in reviews[candidate["id"]]:
                alias.setdefault(name, f"R{len(alias) + 1}")
        decisions, pairs = [], []
        for candidate in candidates:
            given = list(reviews[candidate["id"]].items())[:required]
            answers = [decision for _, decision in given]
            pairs.append((answers[0], answers[1]))
            decisions.append({"candidate_id": candidate["id"], "claim_id": candidate["claim_id"],
                              "status": "accepted" if all(a == "insufficient" for a in answers) else "rejected",
                              "basis": "two-reviewer",
                              "reviews": [{"reviewer": alias[name], "decision": decision} for name, decision in given]})
        kappa = cohen_kappa(pairs, settings["decisions"])
        agreement = {"pairs": len(pairs), "percent_agreement": sum(1 for a, b in pairs if a == b) / len(pairs),
                     "cohen_kappa": kappa, "both_insufficient": sum(1 for a, b in pairs if a == b == "insufficient")}
        provisional, reviewers = False, len(alias)

    accepted = sum(1 for d in decisions if d["status"] == "accepted")
    ctx.publish_json(ADJUDICATED, {
        "schema_version": 1, "policy": settings["policy"], "provisional": provisional,
        "rule": settings["accept_when"] if not provisional else "no human review; candidates above the lexical-overlap floor",
        "candidates": len(candidates), "accepted": accepted, "rejected": len(decisions) - accepted,
        "reviewers": reviewers, "agreement": agreement, "decisions": decisions})
    label = "provisional, not reviewed" if provisional else f"{reviewers} reviewers"
    return f"{accepted} of {len(candidates)} accepted ({label})"
