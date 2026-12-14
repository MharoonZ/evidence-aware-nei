"""P06 - Freeze the matched easy and hard final tests and the easy calibration set.

The two tests share every SUPPORT and REFUTE row. They differ only in the NEI
rows: for the same claims, the easy test has the unrelated passage and the
hard test has the accepted related-but-insufficient passage.
"""
from collections import Counter

from ..common import LABELS
from . import p02_splits, p03_easy_nei, p04_hard_candidates, p05_review

ID = "P06"
NAME = "Matched test freezing"
DEPENDS = ["P05"]
CONFIG_KEYS = ["hard_nei", "class_order"]

EASY_TEST = "data/frozen/easy-test.json"
HARD_TEST = "data/frozen/hard-test.json"
CALIBRATION = "data/frozen/calibration-easy.json"
REPORT = "data/frozen/freeze-report.json"

COLUMNS = ["id", "claim_id", "group_id", "claim", "evidence", "evidence_id", "source_title",
           "sentence_ids", "label", "construction", "split"]

FINAL_SPLIT = p03_easy_nei.split_file("final-test")
CALIBRATION_SPLIT = p03_easy_nei.split_file("calibration")


def inputs(config):
    return [FINAL_SPLIT, CALIBRATION_SPLIT, p02_splits.MANIFEST, p04_hard_candidates.CANDIDATES, p05_review.ADJUDICATED]


def run(ctx):
    final = ctx.read(FINAL_SPLIT)
    calibration = ctx.read(CALIBRATION_SPLIT)
    manifest = ctx.read(p02_splits.MANIFEST)
    candidates = {c["id"]: c for c in ctx.read(p04_hard_candidates.CANDIDATES)}
    adjudicated = ctx.read(p05_review.ADJUDICATED)

    accepted = [candidates[d["candidate_id"]] for d in adjudicated["decisions"] if d["status"] == "accepted"]
    if not accepted:
        raise ValueError("No hard NEI candidate was accepted, so a matched hard test cannot be frozen")
    accepted_claims = {c["claim_id"] for c in accepted}

    shared = [r for r in final if r["label"] != "NEI"]
    easy_nei = [r for r in final if r["label"] == "NEI" and r["claim_id"] in accepted_claims]
    hard_nei = [{column: c[column] for column in COLUMNS} for c in accepted]
    easy_test, hard_test = shared + easy_nei, shared + hard_nei

    other_claims = {r["claim_id"] for r in manifest if r["split"] != "final-test"}
    other_groups = {r["group_id"] for r in manifest if r["split"] != "final-test"}
    checks = {
        "support_refute_rows_identical":
            [r for r in easy_test if r["label"] != "NEI"] == [r for r in hard_test if r["label"] != "NEI"],
        "nei_claim_ids_matched":
            sorted(r["claim_id"] for r in easy_nei) == sorted(r["claim_id"] for r in hard_nei) and len(easy_nei) == len(accepted_claims),
        "one_nei_pair_per_claim": len(hard_nei) == len(accepted_claims),
        "tests_contain_only_final_test_rows": all(r["split"] == "final-test" for r in easy_test + hard_test),
        "no_claim_shared_with_other_splits": not ({r["claim_id"] for r in easy_test + hard_test} & other_claims),
        "no_group_shared_with_other_splits": not ({r["group_id"] for r in easy_test + hard_test} & other_groups),
        "calibration_has_no_hard_nei": all(r["split"] == "calibration" and r["construction"] != "hard-related" for r in calibration),
        "calibration_and_tests_disjoint": not ({r["claim_id"] for r in calibration} & {r["claim_id"] for r in easy_test + hard_test}),
        "all_labels_present": all({r["label"] for r in rows} == set(LABELS) for rows in (easy_test, hard_test, calibration)),
        "pair_ids_unique": all(len({r["id"] for r in rows}) == len(rows) for rows in (easy_test, hard_test, calibration)),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise AssertionError("Freeze checks failed: " + ", ".join(failed))

    hashes = {
        "easy-test": ctx.publish_json(EASY_TEST, easy_test),
        "hard-test": ctx.publish_json(HARD_TEST, hard_test),
        "calibration-easy": ctx.publish_json(CALIBRATION, calibration),
    }
    ctx.publish_json(REPORT, {
        "provisional": adjudicated["provisional"], "review_policy": adjudicated["policy"],
        "hard_candidates": adjudicated["candidates"], "hard_accepted": len(accepted),
        "final_test_nei_claims_left_out": sum(1 for r in final if r["label"] == "NEI") - len(easy_nei),
        "counts": {name: dict(Counter(r["label"] for r in rows), total=len(rows))
                   for name, rows in (("easy-test", easy_test), ("hard-test", hard_test), ("calibration-easy", calibration))},
        "checks": checks, "sha256": hashes})
    return f"easy and hard tests of {len(easy_test)} pairs, {len(hard_nei)} matched NEI claims"
