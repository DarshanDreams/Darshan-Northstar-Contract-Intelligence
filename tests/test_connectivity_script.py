import unittest
from pathlib import Path


class ConnectivityScriptSafetyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = Path("scripts/test_nugen_connectivity.ps1").read_text(encoding="utf-8")

    def test_single_get_target_timeout_and_tls_defaults_preserved(self):
        self.assertEqual(self.source.count("Invoke-WebRequest"), 1)
        self.assertIn("https://api.nugen.in/api/v3/models/base", self.source)
        self.assertIn("-Method Get", self.source)
        self.assertIn("-UserAgent 'contract-intelligence/1.0'", self.source)
        self.assertIn("-TimeoutSec 30", self.source)
        self.assertNotIn("-SkipCertificateCheck", self.source)
        self.assertNotIn("while (", self.source)

    def test_diagnostics_are_sanitized_and_include_requested_fields(self):
        for text in ("Exception type:", "Inner exception type:", "Socket error code:",
                     "Windows native error code:", "Sanitized error category:",
                     "local socket policy", "TLS/certificate", "connection refused"):
            self.assertIn(text, self.source)
        self.assertIn("Never print exception text", self.source)
        self.assertNotIn("$exception.Message", self.source)
        self.assertNotIn("$inner.Message", self.source)


if __name__ == "__main__":
    unittest.main()
