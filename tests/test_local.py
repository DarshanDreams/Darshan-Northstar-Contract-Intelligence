import json
import tempfile
import unittest
from pathlib import Path
from src.contract_intel.local import classification_metrics, dry_run_plan, estimate_cost, load_jsonl, validate_cases, validate_outputs, write_report, validate_knowledge_files, compare_summaries, validate_corpus, validate_evidence_references, exact_evidence_metrics, obligation_metrics


class LocalPipelineTests(unittest.TestCase):
    def test_heldout_benchmark_validates(self):
        cases = load_jsonl("data/benchmarks/heldout.jsonl")
        validate_cases(cases)
        self.assertGreaterEqual(len(cases), 40)
        self.assertTrue({"termination", "indemnity", "liability", "confidentiality", "payment", "intellectual_property", "ambiguity", "missing_information", "out_of_domain"}.issubset({c["category"] for c in cases}))

    def test_duplicate_ids_rejected(self):
        row = {"case_id":"x", "input":"clause", "policy_ref":"p", "category":"payment", "risk":"low", "deviation":False, "obligation":None, "evidence":[], "reasoning_criteria":[]}
        with self.assertRaises(ValueError):
            validate_cases([row, row])

    def test_metrics_and_cost(self):
        m = classification_metrics(["a", "b"], ["a", "a"])
        self.assertEqual(m["accuracy"], 0.5)
        self.assertAlmostEqual(estimate_cost(1_000_000, 924), 924)

    def test_dry_run_is_network_free(self):
        plan = dry_run_plan(knowledge_files=2, alignment=True)
        self.assertEqual(plan["network_requests"], 0)

    def test_malformed_jsonl_and_missing_evidence_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "bad.jsonl"
            path.write_text("{broken", encoding="utf-8")
            with self.assertRaises(ValueError): load_jsonl(path)
        row = {"case_id":"x", "input":"clause", "policy_ref":"p", "category":"payment", "risk":"low", "deviation":False, "obligation":None, "evidence":[""], "reasoning_criteria":[]}
        with self.assertRaises(ValueError): validate_cases([row])

    def test_conflicting_case_and_invalid_output(self):
        cases = load_jsonl("data/benchmarks/heldout.jsonl")
        conflict = next(c for c in cases if c["case_id"] == "H004")
        self.assertEqual(conflict["category"], "liability")
        outputs = [{"case_id":"H004", "category":"liability", "risk":"high", "deviation":True, "evidence":[], "abstain":False}, {"case_id":"bad"}]
        result = validate_outputs([conflict], outputs)
        self.assertEqual(result["structured_validity_rate"], 0.5)
        self.assertEqual(result["invalid_case_ids"], ["bad"])

    def test_evaluation_reports_are_reproducible(self):
        case = load_jsonl("data/benchmarks/heldout.jsonl")[0]
        out = {"case_id":case["case_id"], "category":case["category"], "risk":case["risk"], "deviation":case["deviation"], "evidence":case["evidence"], "abstain":False}
        summary = validate_outputs([case], [out])
        with tempfile.TemporaryDirectory() as td:
            jp, mp = Path(td)/"summary.json", Path(td)/"report.md"
            write_report(summary, jp, mp)
            self.assertEqual(json.loads(jp.read_text(encoding="utf-8")), summary)
            self.assertIn("Local Evaluation Report", mp.read_text(encoding="utf-8"))

    def test_knowledge_upload_readiness_local_only(self):
        result=validate_knowledge_files(["data/knowledge/policies/fictional_policy.md","data/knowledge/contracts/synthetic_clauses.md"])
        self.assertTrue(result["ready"])
        self.assertEqual(len(result["files"]),2)
        with self.assertRaises(ValueError): validate_knowledge_files(["missing.pdf"])

    def test_base_aligned_comparison_does_not_fill_missing_values(self):
        result=compare_summaries({"accuracy":0.5},{"accuracy":0.6})
        self.assertAlmostEqual(result["accuracy"]["difference"],0.1)
        self.assertIsNone(result["macro_f1"]["difference"])
        with self.assertRaises(ValueError): compare_summaries({"evaluated_case_ids":["a"]},{"evaluated_case_ids":["b"]})

    def test_corpus_and_evidence_references_validate(self):
        result=validate_corpus("data/knowledge/manifest.json")
        self.assertEqual(result["document_count"],29)
        refs=validate_evidence_references("data/benchmarks/evidence_references.json","data/knowledge/manifest.json")
        self.assertEqual(refs["case_count"],52)

    def test_evidence_reference_unknown_section_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"refs.json"
            p.write_text(json.dumps({"cases":[{"case_id":"H001","expected_evidence_refs":[{"document_id":"LIA-001","section_id":"missing"}]}]}),encoding="utf-8")
            with self.assertRaises(ValueError): validate_evidence_references(p,"data/knowledge/manifest.json")

    def test_exact_evidence_and_obligation_field_metrics(self):
        m=exact_evidence_metrics(["Due net 30"],[" due   NET 30 "])
        self.assertTrue(m["exact_set_match"]); self.assertFalse(m["semantic_entailment_measured"])
        expected=[{"case_id":"x","expected":{"party":"supplier","obligation":"Delete data","deadline":"30 days","source_evidence":["within 30 days"]}}]
        predicted=[{"case_id":"x","obligation":{"party":"supplier","obligation":"Delete data","deadline":"30 days","source_evidence":["within 30 days"]}}]
        self.assertEqual(obligation_metrics(expected,predicted)["fields"]["deadline"]["exact_match_rate"],1.0)

    def test_knowledge_documents_do_not_contain_benchmark_ids_or_answers(self):
        corpus="\n".join(p.read_text(encoding="utf-8") for p in Path("data/knowledge").rglob("*.md"))
        for i in range(1,53): self.assertNotIn(f'H{i:03d}',corpus)


if __name__ == "__main__":
    unittest.main()
