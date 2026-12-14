"""P02 - Assign claim groups to the fit, validation, calibration and final-test splits."""
from collections import Counter, defaultdict
import random

from ..common import TOKEN
from . import p01_import

ID = "P02"
NAME = "Grouped data splits"
DEPENDS = ["P01"]
CONFIG_KEYS = ["seed", "splits"]

MANIFEST = "data/split-manifest.json"
REPORT = "data/stages/p02-split-report.json"
RNG_STATE = "data/stages/p02-rng-state.json"


def inputs(config):
    return [p01_import.CLAIMS]


def run(ctx):
    claims = ctx.read(p01_import.CLAIMS)

    # Claims that cite the same paper, or have the same wording, form one group.
    # A whole group goes to one split, so related claims never straddle two splits.
    parent = {c["claim_id"]: c["claim_id"] for c in claims}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        parent[find(a)] = find(b)

    owner, seen_text = {}, {}
    for claim in claims:
        claim_id = claim["claim_id"]
        canonical = " ".join(TOKEN.findall(claim["claim"].lower()))
        if canonical in seen_text:
            union(claim_id, seen_text[canonical])
        seen_text[canonical] = claim_id
        for doc in claim["cited_doc_ids"]:
            if doc in owner:
                union(claim_id, owner[doc])
            owner[doc] = claim_id

    groups = defaultdict(list)
    for claim in claims:
        groups[find(claim["claim_id"])].append(claim["claim_id"])

    rng = random.Random(ctx.config["seed"])
    group_ids = sorted(groups)
    rng.shuffle(group_ids)
    names = ctx.config["splits"]["names"]
    borders = [int(len(group_ids) * b) for b in ctx.config["splits"]["borders"][:-1]] + [len(group_ids)]
    group_split, start = {}, 0
    for name, end in zip(names, borders):
        for group_id in group_ids[start:end]:
            group_split[group_id] = name
        start = end

    manifest = [{"claim_id": c["claim_id"], "group_id": find(c["claim_id"]), "split": group_split[find(c["claim_id"])]}
                for c in claims]

    seen = {}
    for row in manifest:
        if seen.setdefault(row["group_id"], row["split"]) != row["split"]:
            raise AssertionError(f"Group {row['group_id']} was assigned to two splits")

    version, internal, gauss = rng.getstate()
    report = {
        "groups": len(groups),
        "largest_group": max(len(g) for g in groups.values()),
        "single_claim_groups": sum(1 for g in groups.values() if len(g) == 1),
        "groups_per_split": dict(Counter(group_split.values())),
        "claims_per_split": dict(Counter(r["split"] for r in manifest)),
        "group_overlap_between_splits": 0,
    }
    ctx.publish_json(MANIFEST, manifest)
    ctx.publish_json(REPORT, report)
    # P03 continues the same seeded random stream, so it is saved with the split.
    ctx.publish_json(RNG_STATE, {"version": version, "state": list(internal), "gauss_next": gauss})
    return f"{report['groups']} groups in {len(names)} splits"
