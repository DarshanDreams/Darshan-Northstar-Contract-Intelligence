import json
import unittest
from pathlib import Path

from scripts.prepare_nugen_alignment_dataset import build_training_rows


class NugenAlignmentDatasetTests(unittest.TestCase):
    def test_training_projection_is_split_safe_and_keeps_gold_out_of_prompts(self):
        source = Path("data/benchmarks/v2/alignment_train.jsonl")
        cases = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
        rows = build_training_rows(cases)

        self.assertEqual(len(rows), 80)
        self.assertEqual(len({row["case_id"] for row in rows}), 80)
        self.assertEqual(len({row["prompt"] for row in rows}), 80)
        for case, row in zip(cases, rows):
            answer = json.loads(row["answer"])
            self.assertEqual(row["split"], "train")
            self.assertIn(case["input"], row["prompt"])
            self.assertNotIn(case["case_id"], row["prompt"])
            self.assertNotIn("expected_explanation", row["prompt"])
            self.assertEqual(answer["risk"], case["risk"])
            self.assertEqual(answer["evidence"], case["evidence"])
            self.assertEqual(answer["policy_evidence"], case["policy_evidence"])
            if not case["policy_evidence"]:
                self.assertIn("No applicable policy evidence", row["prompt"])
                self.assertTrue(answer["abstain"])

    def test_projection_rejects_validation_or_heldout_data(self):
        with self.assertRaisesRegex(ValueError, "not a training-split"):
            build_training_rows([{"case_id": "H008", "split": "heldout"}])


if __name__ == "__main__":
    unittest.main()
