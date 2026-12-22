import unittest

from scripts.run_nugen_heldout_experiment import (
    embedding_ranking,
    load_policy_sections,
    parse_json_object,
)


class NugenHeldoutExperimentTests(unittest.TestCase):
    def test_extracts_json_from_model_prose_or_code_fence(self):
        self.assertEqual(parse_json_object('Result: {"risk":"high"}'), {"risk": "high"})
        self.assertEqual(parse_json_object('```json\n{"risk":"low"}\n```'), {"risk": "low"})
        self.assertIsNone(parse_json_object("no structured result"))

    def test_embedding_ranking_orders_relevant_policy_sections(self):
        sections = [
            {"document_id": "ORG-001", "section_id": "ORG-001-S02", "text": "liability"},
            {"document_id": "ORG-001", "section_id": "ORG-001-S03", "text": "indemnity"},
        ]
        ranked = embedding_ranking([1.0, 0.0], [[0.0, 1.0], [1.0, 0.0]], sections, top_n=1)
        self.assertEqual(ranked[0]["section_id"], "ORG-001-S03")
        self.assertEqual(ranked[0]["score"], 1.0)

    def test_policy_section_ids_are_stable_and_unique(self):
        sections = load_policy_sections()
        ids = [section["section_id"] for section in sections]
        self.assertGreaterEqual(len(ids), 13)
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(section["document_id"] == "ORG-001" for section in sections))


if __name__ == "__main__":
    unittest.main()
