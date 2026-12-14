"""Constants, file helpers and text features shared by every pipeline stage."""
from pathlib import Path
import hashlib
import json
import os
import re

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_ROOT = PACKAGE_DIR.parent

LABELS = ["SUPPORT", "REFUTE", "NEI"]
SPLITS = ["fit", "model-validation", "calibration", "final-test"]

TOKEN = re.compile(r"[a-z0-9]{2,}")
NUMBER = re.compile(r"\d+(?:\.\d+)?")
NEG = {"not", "no", "without", "never", "lack", "lacks", "neither"}
STOP = set("the a an of to and in is are was were for with by on as at from that this it be has have can may we our these those than or which".split())


def workspace_root():
    """Folder that holds data/ and artifacts/. NEI_ROOT redirects it for isolated test runs."""
    return Path(os.environ.get("NEI_ROOT") or DEFAULT_ROOT).resolve()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_lines(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def compact(value):
    """The single JSON encoding used for every published artifact."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value):
    return sha256_bytes(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def words(text):
    return set(TOKEN.findall(text.lower())) - STOP


def auxiliary(claim, evidence):
    """Six lexical features: two overlap ratios, three negation flags and shared numbers."""
    c, e = words(claim), words(evidence)
    shared = len(c & e)
    claim_numbers = set(NUMBER.findall(claim))
    evidence_numbers = set(NUMBER.findall(evidence))
    return [shared / max(len(c | e), 1), shared / max(len(c), 1),
            float(bool(c & NEG)), float(bool(e & NEG)),
            float(bool(c & NEG) != bool(e & NEG)),
            len(claim_numbers & evidence_numbers) / max(len(claim_numbers), 1)]


def features(vectorizer, rows):
    """Claim vector, evidence vector, absolute difference, product and the lexical features."""
    from scipy.sparse import csr_matrix, hstack
    c = vectorizer.transform([r["claim"] for r in rows])
    e = vectorizer.transform([r["evidence"] for r in rows])
    extra = csr_matrix([auxiliary(r["claim"], r["evidence"]) for r in rows])
    return hstack([c, e, abs(c - e), c.multiply(e), extra], format="csr")
