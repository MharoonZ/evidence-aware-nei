"""Pipeline tests. Every test runs in a temporary workspace; project data is only read.

Run with:  python -m unittest discover -s tests -p "test_*.py"
"""
from pathlib import Path
import json
import shutil
import sys
import tempfile
import unittest
import zipfile

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from pipeline import evaluator  # noqa: E402
from pipeline.controller import PipelineController  # noqa: E402
from pipeline.recovery import run_recovery_test  # noqa: E402
from pipeline.stages import p05_review, p07_train, p11_release  # noqa: E402
from pipeline.validator import replay  # noqa: E402

ALL = [f"P{n:02d}" for n in range(1, 12)]
quiet = lambda line: None  # noqa: E731


def new_workspace():
    root = Path(tempfile.mkdtemp(prefix="nei-test-"))
    shutil.copytree(PROJECT / "data/raw", root / "data/raw")
    return root


def read(root, relative):
    return json.loads((root / relative).read_text(encoding="utf-8"))


def write_reviews(root, decide):
    """Fixture reviews from two test reviewers. decide(candidate) -> (answer_a, answer_b)."""
    reviews = []
    for candidate in read(root, "data/hard/candidates.json"):
        first, second = decide(candidate)
        reviews.append({"candidate_id": candidate["id"], "reviewer": "Fixture A", "decision": first})
        reviews.append({"candidate_id": candidate["id"], "reviewer": "Fixture B", "decision": second})
    (root / "data/hard/reviews.json").write_text(json.dumps({"schema_version": 1, "reviews": reviews}), encoding="utf-8")


def fixture_rule(candidate):
    related = candidate["claim_coverage"] >= 0.2
    return ("insufficient" if related else "unrelated", "insufficient" if candidate["claim_coverage"] >= 0.3 else "unrelated")


class ProvisionalRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = new_workspace()
        cls.first = PipelineController(cls.root, "provisional-unreviewed").run(echo=quiet)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root, ignore_errors=True)

    def test_all_stages_complete_in_order(self):
        self.assertEqual(self.first["executed"], ALL)
        self.assertTrue(self.first["complete"])

    def test_second_run_executes_nothing(self):
        again = PipelineController(self.root, "provisional-unreviewed").run(echo=quiet)
        self.assertEqual(again["executed"], [])
        self.assertEqual(again["skipped"], ALL)

    def test_prepared_data_matches_the_project_copy(self):
        for relative in ("data/pairs.json", "data/split-manifest.json"):
            self.assertEqual((self.root / relative).read_bytes(), (PROJECT / relative).read_bytes(), relative)

    def test_splits_do_not_share_claims_or_groups(self):
        claims, groups = {}, {}
        for row in read(self.root, "data/split-manifest.json"):
            self.assertEqual(claims.setdefault(row["claim_id"], row["split"]), row["split"])
            self.assertEqual(groups.setdefault(row["group_id"], row["split"]), row["split"])

    def test_training_reads_only_fit_and_validation(self):
        self.assertEqual(p07_train.inputs({}), ["data/splits/fit.json", "data/splits/model-validation.json"])

    def test_hard_candidates_avoid_annotated_evidence(self):
        claims = {c["claim_id"]: c for c in read(self.root, "data/stages/p01-claims.json")}
        manifest = {r["claim_id"]: r["split"] for r in read(self.root, "data/split-manifest.json")}
        candidates = read(self.root, "data/hard/candidates.json")
        self.assertEqual(len(candidates), sum(1 for s in manifest.values() if s == "final-test"))
        for candidate in candidates:
            self.assertEqual(manifest[candidate["claim_id"]], "final-test")
            claim = claims[candidate["claim_id"]]
            self.assertIn(candidate["evidence_id"], claim["cited_doc_ids"] + claim["evidence_doc_ids"])
            for evidence in claim["evidence"]:
                if evidence["doc_id"] == candidate["evidence_id"]:
                    self.assertFalse(set(candidate["sentence_ids"]) & set(evidence["all_rationale_sentence_ids"]))

    def test_frozen_tests_are_matched(self):
        easy, hard = read(self.root, "data/frozen/easy-test.json"), read(self.root, "data/frozen/hard-test.json")
        self.assertEqual([r for r in easy if r["label"] != "NEI"], [r for r in hard if r["label"] != "NEI"])
        self.assertEqual(sorted(r["claim_id"] for r in easy if r["label"] == "NEI"),
                         sorted(r["claim_id"] for r in hard if r["label"] == "NEI"))
        self.assertTrue(all(r["construction"] == "hard-related" for r in hard if r["label"] == "NEI"))
        self.assertTrue(all(r["construction"] == "easy-unrelated" for r in easy if r["label"] == "NEI"))
        report = read(self.root, "data/frozen/freeze-report.json")
        self.assertTrue(all(report["checks"].values()))
        self.assertTrue(report["provisional"])

    def test_hard_nei_never_reaches_training_or_calibration(self):
        hard_ids = {r["id"] for r in read(self.root, "data/frozen/hard-test.json") if r["construction"] == "hard-related"}
        for relative in ("data/splits/fit.json", "data/splits/model-validation.json", "data/frozen/calibration-easy.json"):
            self.assertFalse(hard_ids & {r["id"] for r in read(self.root, relative)}, relative)
        self.assertTrue(all(r["split"] == "calibration" for r in read(self.root, "data/frozen/calibration-easy.json")))

    def test_temperature_minimises_calibration_nll(self):
        saved = read(self.root, "artifacts/calibration/temperature.json")
        logits, labels = evaluator.unpack(read(self.root, "artifacts/scores/calibration-easy.json"))
        t = saved["temperature"]
        self.assertGreater(t, 0)
        best = evaluator.nll(logits, labels, t)
        self.assertAlmostEqual(best, saved["nll_after"], places=12)
        for other in (t * 0.9, t * 1.1, 1.0):
            self.assertLessEqual(best, evaluator.nll(logits, labels, other) + 1e-12)

    def test_sixteen_metrics_with_unchanged_predictions(self):
        metrics = read(self.root, "artifacts/evaluation/metrics.json")
        keys = {(m["test"], m["calibration"], m["metric"]) for m in metrics["metrics"]}
        self.assertEqual(len(metrics["metrics"]), 16)
        self.assertEqual(len(keys), 16)
        value = {(m["test"], m["calibration"], m["metric"]): m["value"] for m in metrics["metrics"]}
        for test in ("easy", "hard"):
            for metric in ("nei_f1", "macro_f1"):
                self.assertEqual(value[(test, "uncalibrated", metric)], value[(test, "calibrated", metric)])
        self.assertTrue(metrics["provisional"])
        for name in ("reliability", "confidence-histogram", "metric-comparison"):
            svg = (self.root / f"artifacts/evaluation/plots/{name}.svg").read_text(encoding="utf-8")
            self.assertTrue(svg.startswith("<svg") and svg.rstrip().endswith("</svg>"))

    def test_error_table_is_traceable(self):
        errors = read(self.root, "artifacts/evaluation/hard-nei-errors.json")
        hard = {r["id"]: r for r in read(self.root, "data/frozen/hard-test.json")}
        self.assertEqual(errors["errors"], len(errors["rows"]))
        for row in errors["rows"]:
            self.assertEqual(hard[row["id"]]["label"], "NEI")
            self.assertIn(row["predicted"], ("SUPPORT", "REFUTE"))
            self.assertEqual(hard[row["id"]]["evidence"], row["evidence"])

    def test_replay_passes_and_detects_a_changed_score(self):
        bundle = read(self.root, "artifacts/release/replay-bundle.json")
        report = replay(bundle)
        self.assertTrue(report["passed"])
        self.assertEqual((report["compared"], report["values_passed"]), (16, 16))
        self.assertLessEqual(report["max_difference"], 1e-6)
        for row in bundle["scores"]["hard"]:
            row["logits"] = [row["logits"][2], row["logits"][0], row["logits"][1]]
        self.assertFalse(replay(bundle)["passed"])
        bundle = read(self.root, "artifacts/release/replay-bundle.json")
        bundle["temperature"] *= 3
        self.assertFalse(replay(bundle)["passed"])

    def test_package_contents(self):
        with zipfile.ZipFile(self.root / "artifacts/release/research-package.zip") as package:
            names = package.namelist()
            self.assertIsNone(package.testzip())
        self.assertIn("research-package/artifacts/release/replay-bundle.json", names)
        self.assertIn("research-package/README.txt", names)
        self.assertFalse([n for n in names if n.endswith(("reviews.json", "workbench-history.json", ".joblib"))])
        self.assertTrue(read(self.root, "artifacts/release/package-scan.json")["passed"])

    def test_throughput_within_limit(self):
        throughput = read(self.root, "artifacts/scores/throughput.json")
        self.assertEqual(throughput["pairs"], 1000)
        self.assertTrue(throughput["passed"])
        self.assertLessEqual(throughput["seconds"], 60)

    def test_z_changed_output_is_detected_and_rebuilt(self):
        target = self.root / "artifacts/calibration/temperature.json"
        original = target.read_bytes()
        target.write_text('{"temperature": 5.0}', encoding="utf-8")
        result = PipelineController(self.root, "provisional-unreviewed").run(echo=quiet)
        # P09 is rebuilt. Its output is the same as before, so P10 and P11 stay valid.
        self.assertEqual(result["executed"], ["P09"])
        self.assertEqual(result["skipped"], ALL[:8] + ["P10", "P11"])
        self.assertEqual(target.read_bytes(), original)


class HumanReview(unittest.TestCase):
    def setUp(self):
        self.root = new_workspace()

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_waits_for_two_reviews_then_uses_them(self):
        first = PipelineController(self.root, "two-reviewer").run(echo=quiet)
        self.assertEqual(first["waiting"], ["P05"])
        self.assertEqual(first["executed"], ["P01", "P02", "P03", "P04", "P07"])
        self.assertFalse((self.root / "data/frozen/hard-test.json").exists())

        # One reviewer is not enough.
        candidates = read(self.root, "data/hard/candidates.json")
        single = [{"candidate_id": c["id"], "reviewer": "Fixture A", "decision": "insufficient"} for c in candidates]
        (self.root / "data/hard/reviews.json").write_text(json.dumps({"reviews": single}), encoding="utf-8")
        self.assertEqual(PipelineController(self.root, "two-reviewer").run(echo=quiet)["waiting"], ["P05"])

        write_reviews(self.root, fixture_rule)
        second = PipelineController(self.root, "two-reviewer").run(echo=quiet)
        self.assertTrue(second["complete"])
        self.assertEqual(second["skipped"], ["P01", "P02", "P03", "P04", "P07"])
        adjudicated = read(self.root, "data/hard/adjudicated.json")
        expected = sum(1 for c in candidates if fixture_rule(c) == ("insufficient", "insufficient"))
        self.assertFalse(adjudicated["provisional"])
        self.assertEqual(adjudicated["accepted"], expected)
        self.assertEqual(adjudicated["reviewers"], 2)
        self.assertTrue(0 < adjudicated["agreement"]["percent_agreement"] < 1)
        self.assertEqual({r["reviewer"] for d in adjudicated["decisions"] for r in d["reviews"]}, {"R1", "R2"})
        self.assertNotIn("Fixture", (self.root / "data/hard/adjudicated.json").read_text(encoding="utf-8"))
        self.assertFalse(read(self.root, "artifacts/evaluation/metrics.json")["provisional"])
        hard_nei = [r for r in read(self.root, "data/frozen/hard-test.json") if r["label"] == "NEI"]
        self.assertEqual(len(hard_nei), expected)

        # A changed decision reruns the review and what depends on it, not the data preparation or training.
        write_reviews(self.root, lambda c: ("insufficient", "sufficient") if c["id"] == hard_nei[0]["id"] else fixture_rule(c))
        third = PipelineController(self.root, "two-reviewer").run(echo=quiet)
        # P09 is skipped too: the calibration scores it reads did not change.
        self.assertEqual(third["skipped"], ["P01", "P02", "P03", "P04", "P07", "P09"])
        self.assertEqual(third["executed"], ["P05", "P06", "P08", "P10", "P11"])
        self.assertEqual(read(self.root, "data/hard/adjudicated.json")["accepted"], expected - 1)

    def test_cohen_kappa(self):
        categories = ["insufficient", "sufficient", "unrelated"]
        self.assertEqual(p05_review.cohen_kappa([("insufficient", "insufficient"), ("sufficient", "sufficient")], categories), 1.0)
        mixed = [("insufficient", "insufficient"), ("insufficient", "sufficient"), ("sufficient", "sufficient"), ("sufficient", "insufficient")]
        self.assertAlmostEqual(p05_review.cohen_kappa(mixed, categories), 0.0)


class Recovery(unittest.TestCase):
    def test_interrupted_run_resumes_without_repeating_completed_stages(self):
        root = new_workspace()
        try:
            report = run_recovery_test(root, echo=quiet)
            self.assertTrue(report["passed"], report["checks"])
            self.assertEqual(report["completed_stages_reexecuted"], 0)
            self.assertEqual(report["execution_counts"]["P09"], 2)
            self.assertTrue(all(report["execution_counts"][s] == 1 for s in ALL if s != "P09"))
            self.assertTrue((root / "artifacts/release/recovery-report.json").is_file())
        finally:
            shutil.rmtree(root, ignore_errors=True)


class EvaluatorMaths(unittest.TestCase):
    def test_softmax_and_temperature(self):
        logits = np.array([[2.0, 1.0, 0.0]])
        p = evaluator.softmax(logits)
        self.assertAlmostEqual(float(p.sum()), 1.0)
        self.assertAlmostEqual(float(p[0, 0]), np.exp(2) / (np.exp(2) + np.exp(1) + 1))
        self.assertLess(float(evaluator.softmax(logits, 2.0)[0, 0]), float(p[0, 0]))
        self.assertTrue(np.all(np.isfinite(evaluator.softmax(np.array([[1000.0, -1000.0, 0.0]])))))

    def test_brier_and_ece_by_hand(self):
        # Pair 1: confident and right. Pair 2: 0.6 confident and wrong.
        probabilities = np.array([[0.9, 0.05, 0.05], [0.6, 0.3, 0.1]])
        labels = np.array([0, 1])
        expected_brier = ((0.1 ** 2 + 0.05 ** 2 + 0.05 ** 2) + (0.6 ** 2 + 0.7 ** 2 + 0.1 ** 2)) / 2
        self.assertAlmostEqual(evaluator.brier_score(probabilities, labels), expected_brier)
        bins = evaluator.reliability_bins(np.array([0.9, 0.6]), np.array([1.0, 0.0]), 10)
        self.assertEqual([b["count"] for b in bins], [0, 0, 0, 0, 0, 1, 0, 0, 1, 0])
        self.assertAlmostEqual(evaluator.expected_calibration_error(bins, 2), 0.5 * 0.6 + 0.5 * 0.1)

    def test_bin_edges_are_right_closed(self):
        bins = evaluator.reliability_bins(np.array([0.5, 1.0, 0.500001]), np.array([1.0, 1.0, 1.0]), 10)
        self.assertEqual(bins[4]["count"], 1)   # 0.5 belongs to (0.4, 0.5]
        self.assertEqual(bins[5]["count"], 1)
        self.assertEqual(bins[9]["count"], 1)

    def test_f1_scores(self):
        logits = np.array([[5, 0, 0], [0, 5, 0], [0, 0, 5], [5, 0, 0]], dtype=float)
        result = evaluator.evaluate(logits, [0, 1, 2, 2])
        self.assertAlmostEqual(result["metrics"]["nei_f1"], 2 / 3)       # precision 1, recall 0.5
        self.assertAlmostEqual(result["metrics"]["macro_f1"], (2 / 3 + 1 + 2 / 3) / 3)
        self.assertEqual(result["confusion_matrix"], [[1, 0, 0], [0, 1, 0], [1, 0, 1]])


class PrivacyScan(unittest.TestCase):
    def test_finds_credentials_and_private_records(self):
        files = {
            "clean.json": b'{"claim": "Aspirin reduces risk by 10%."}',
            "key.json": b'{"api_key": "abcd1234efgh5678"}',
            "mail.json": b'{"note": "ask someone@example.org"}',
            "path.json": b'{"file": "C:\\\\Users\\\\somebody\\\\data.json"}',
            "data/hard/reviews.json": b"{}",
            "public.json": b'{"evidence": "CONTACT author@university.edu"}',
        }
        findings, public = p11_release.scan(files, frozenset({"author@university.edu"}))
        problems = {(f["file"], f["problem"]) for f in findings}
        self.assertEqual(problems, {("key.json", "credential assignment"), ("mail.json", "email address"),
                                    ("path.json", "personal folder path"),
                                    ("data/hard/reviews.json", "file is not permitted in the package")})
        self.assertEqual([p["file"] for p in public], ["public.json"])


if __name__ == "__main__":
    unittest.main()
