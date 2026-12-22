import json
import tempfile
import unittest
from pathlib import Path

from scripts.build_nugen_knowledge_bundle import build_bundle


class NugenKnowledgeBundleTests(unittest.TestCase):
    def test_bundle_excludes_uploaded_policy_and_keeps_each_other_source_once(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "library").mkdir()
            (root / "library" / "a.md").write_text("# A\n\nSynthetic rule " * 300, encoding="utf-8")
            (root / "library" / "b.md").write_text("# B\n\nSynthetic example " * 300, encoding="utf-8")
            manifest = {
                "documents": [
                    {"document_id": "ORG-001", "title": "Already uploaded", "path": "library/a.md"},
                    {"document_id": "NEW-001", "title": "New policy", "path": "library/a.md"},
                    {"document_id": "NEW-002", "title": "New examples", "path": "library/b.md"},
                ]
            }
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            bundle = build_bundle(manifest_path)
        self.assertIn("Source document NEW-001", bundle)
        self.assertIn("Source document NEW-002", bundle)
        self.assertNotIn("Source document ORG-001", bundle)
        self.assertGreaterEqual(len(bundle.split()), 500)


if __name__ == "__main__":
    unittest.main()
