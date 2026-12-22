import unittest

from scripts.run_nugen_consistency_check import select_consistency_cases


class NugenConsistencyCheckTests(unittest.TestCase):
    def test_selects_diverse_scenarios_without_duplicate_cases(self):
        cases = [
            {"case_id": "a", "scenario_type": "ambiguity"},
            {"case_id": "b", "scenario_type": "ambiguity"},
            {"case_id": "c", "scenario_type": "conflict"},
            {"case_id": "d", "scenario_type": "missing"},
        ]
        selected = select_consistency_cases(cases, limit=4)
        self.assertEqual([case["case_id"] for case in selected], ["a", "c", "d", "b"])
        self.assertEqual(len({case["case_id"] for case in selected}), 4)


if __name__ == "__main__":
    unittest.main()
