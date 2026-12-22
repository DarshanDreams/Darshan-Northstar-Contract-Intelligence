import unittest

from src.contract_intel.review import analyze_clause, analyze_contract, extract_clauses


class LocalReviewTests(unittest.TestCase):
    def test_high_risk_clause_is_cited_and_escalated(self):
        result = analyze_clause("Vendor accepts uncapped liability for all losses.")
        self.assertEqual(result["category"], "liability")
        self.assertEqual(result["risk"], "high")
        self.assertTrue(result["deviation"])
        self.assertTrue(result["human_review"])
        citation = result["policy_evidence"][0]
        self.assertEqual(citation["section_id"], "ORG-001-S02")
        self.assertIn(citation["quote"], result["policy_section_text"])
        self.assertTrue(result["recommended_language"])
        self.assertIn("not legal advice", result["disclaimer"])

    def test_preferred_terms_are_lower_risk_but_keep_policy_citation(self):
        result = analyze_clause(
            "The parties have mutual aggregate liability for amounts paid in the preceding 12 months."
        )
        self.assertEqual(result["category"], "liability")
        self.assertEqual(result["risk"], "low")
        self.assertFalse(result["deviation"])
        self.assertTrue(result["policy_evidence"])

    def test_obligation_extraction_and_missing_obligation_escalation(self):
        explicit = analyze_clause(
            "Vendor shall protect confidential information only to perform the agreement using reasonable safeguards."
        )
        self.assertIn("Vendor shall protect confidential information", explicit["obligation"])
        self.assertEqual(explicit["obligation_status"], "present")

        missing = analyze_clause("The agreement contains confidentiality terms.")
        self.assertEqual(missing["obligation_status"], "missing")
        self.assertTrue(missing["human_review"])
        self.assertIn("No explicit shall/must/will/may obligation phrase", missing["explanation"])

    def test_ambiguous_topic_and_out_of_domain_are_not_overstated(self):
        ambiguous = analyze_clause("Liability applies to confidential information.")
        self.assertEqual(ambiguous["category"], "ambiguity")
        self.assertEqual(ambiguous["risk"], "uncertain")
        self.assertTrue(ambiguous["human_review"])
        self.assertEqual(len(ambiguous["policy_evidence"]), 2)

        out_of_domain = analyze_clause("What is the capital of France?")
        self.assertTrue(out_of_domain["abstain"])
        self.assertFalse(out_of_domain["policy_evidence"])
        self.assertTrue(out_of_domain["human_review"])

    def test_contract_text_is_split_and_empty_input_is_rejected(self):
        self.assertEqual(extract_clauses("First clause.\nSecond clause."), ["First clause.", "Second clause."])
        self.assertEqual(len(analyze_contract("Payment is due net 30.\nConfidential information is protected.")), 2)
        with self.assertRaises(ValueError):
            analyze_contract(" \n ")


if __name__ == "__main__":
    unittest.main()
