import tempfile
import unittest
from pathlib import Path

from src.contract_intel.evaluation import compare_model_summaries, score_outputs, write_comparison_report
from src.contract_intel.local import load_jsonl, validate_benchmark_splits


class BenchmarkV2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path("data/benchmarks/v2")
        cls.cases = load_jsonl(cls.root / "heldout.jsonl")

    @staticmethod
    def output_for(case):
        return {
            "case_id": case["case_id"],
            "category": case["category"],
            "risk": case["risk"],
            "deviation": case["deviation"],
            "obligation_status": case["obligation_status"],
            "obligation": case["obligation"],
            "evidence": case["evidence"],
            "policy_evidence": case["policy_evidence"],
            "explanation": case["expected_explanation"],
            "recommended_language": case["recommended_language"],
            "human_review": case["human_review"],
            "confidence_band": case["confidence_band"],
            "abstain": case["abstain"],
        }

    def test_splits_are_complete_isolated_and_policy_grounded(self):
        result = validate_benchmark_splits(self.root)
        self.assertTrue(result["valid"])
        self.assertEqual(result["total_cases"], 160)
        self.assertEqual(result["split_counts"], {"alignment_train": 80, "validation": 32, "heldout": 48})
        self.assertTrue(result["legacy_cases_kept_separate"])
        self.assertEqual(result["near_duplicate_pairs"], 0)
        self.assertEqual(result["explicit_label_leakage_hits"], 0)
        self.assertEqual(
            set(result["category_counts"]["heldout"]),
            set(result["category_counts"]["validation"]),
        )

    def test_perfect_predictions_cover_all_required_metrics(self):
        outputs = [self.output_for(case) for case in self.cases]
        result = score_outputs(self.cases, outputs)
        self.assertEqual(result["coverage"], 1.0)
        self.assertEqual(result["category"]["accuracy"], 1.0)
        self.assertEqual(result["risk"]["accuracy"], 1.0)
        self.assertEqual(result["deviation"]["false_positive_rate"], 0.0)
        self.assertEqual(result["deviation"]["false_negative_rate"], 0.0)
        self.assertEqual(result["evidence_citation_correctness"], 1.0)
        self.assertEqual(result["policy_citation_exact_match_rate"], 1.0)
        self.assertEqual(result["groundedness_proxy"], 1.0)
        self.assertEqual(result["hallucination_rate_proxy"], 0.0)
        self.assertEqual(result["human_review"]["accuracy"], 1.0)
        self.assertIn("out_of_domain", result["per_category"])
        self.assertIn("uncertain", result["per_risk_severity"])

    def test_unsupported_quotes_are_counted_as_hallucination_proxy(self):
        outputs = [self.output_for(case) for case in self.cases]
        outputs[0]["evidence"] = ["This phrase is not in the supplied clause."]
        outputs[0]["policy_evidence"] = [{
            "document_id": "ORG-001",
            "section_id": "ORG-001-S02",
            "quote": "Invented policy text.",
        }]
        result = score_outputs(self.cases, outputs)
        in_scope_cases = sum(case["category"] != "out_of_domain" for case in self.cases)
        self.assertEqual(result["groundedness_proxy"], (in_scope_cases - 1) / in_scope_cases)
        self.assertGreater(result["hallucination_rate_proxy"], 0.0)

    def test_absence_of_claims_is_unavailable_not_a_zero_hallucination_rate(self):
        outputs = [self.output_for(case) for case in self.cases]
        for output in outputs:
            output["evidence"] = []
            output["policy_evidence"] = []
        result = score_outputs(self.cases, outputs)
        self.assertIsNone(result["groundedness_proxy"])
        self.assertIsNone(result["hallucination_rate_proxy"])

    def test_missing_and_malformed_outputs_fail_instead_of_claiming_metrics(self):
        outputs = [self.output_for(case) for case in self.cases[:-1]]
        with self.assertRaisesRegex(ValueError, "full benchmark"):
            score_outputs(self.cases, outputs)
        malformed = [self.output_for(case) for case in self.cases]
        del malformed[0]["policy_evidence"]
        with self.assertRaisesRegex(ValueError, "missing fields"):
            score_outputs(self.cases, malformed)

    def test_comparison_requires_paired_case_ids_and_reports_examples(self):
        outputs = [self.output_for(case) for case in self.cases]
        base = score_outputs(self.cases, outputs)
        aligned = score_outputs(self.cases, outputs)
        comparison = compare_model_summaries(base, aligned)
        self.assertEqual(comparison["n_cases"], len(self.cases))
        self.assertEqual(len(comparison["representative_case_ids"]["equal"]), 5)
        example = comparison["representative_examples"]["equal"][0]
        self.assertIn(example["input"], {case["input"] for case in self.cases})
        self.assertEqual(example["base_correct_dimensions"], 10)
        self.assertEqual(example["aligned_correct_dimensions"], 10)
        with self.assertRaisesRegex(ValueError, "exactly the same"):
            compare_model_summaries(base, score_outputs(self.cases[:-1], outputs[:-1], require_complete=False))

    def test_not_run_report_does_not_invent_performance(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "report.md"
            write_comparison_report(None, None, path)
            report = path.read_text(encoding="utf-8")
        self.assertIn("Not run", report)
        self.assertIn("no performance results are claimed", report.casefold())
        self.assertNotIn("Accuracy: base", report)


if __name__ == "__main__":
    unittest.main()
