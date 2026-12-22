import json
import unittest
from pathlib import Path


class NugenBenchmarkExportTests(unittest.TestCase):
    def test_export_shape_and_count(self):
        data=json.loads(Path("outputs/nugen_benchmark.json").read_text(encoding="utf-8"))
        self.assertIsInstance(data,list)
        self.assertEqual(len(data),52)
        self.assertEqual([x["sample_num"] for x in data],list(range(1,53)))
        for row in data:
            self.assertEqual(set(row),{"sample_num","instruction","response"})
            self.assertTrue(row["instruction"].strip())
            self.assertTrue(row["response"].strip())

    def test_export_preserves_all_existing_expected_labels_in_responses(self):
        cases=[json.loads(x) for x in Path("data/benchmarks/heldout.jsonl").read_text(encoding="utf-8").splitlines()]
        exported=json.loads(Path("outputs/nugen_benchmark.json").read_text(encoding="utf-8"))
        for case,row in zip(cases,exported):
            self.assertIn(f"Category: {case['category']}",row["response"])
            self.assertIn(f"Risk: {case['risk']}",row["response"])
            self.assertIn(f"Policy deviation: {str(case['deviation']).lower()}",row["response"])


if __name__=="__main__": unittest.main()
