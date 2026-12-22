import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError, URLError
import socket
from unittest.mock import patch

from src.nugen.client import NugenClient, NugenIntegrationError, OperationUnverifiedError, load_env_file
from src.nugen.costs import preview


class NugenClientTests(unittest.TestCase):
    @staticmethod
    def alignment_response(status="READY", **extra):
        return {"alignment_id":"a1","alignment_name":"Test","base_model_id":"Qwen/model","status":status,
                "created_at":"2026-01-01T00:00:00Z","document_ids":["d1"],"document_count":1,"creator":"tester",**extra}
    def test_request_loads_dotenv_and_uses_it_over_process_environment(self):
        class MockHTTP:
            def request(self, method, url, **kwargs):
                self.headers = kwargs["headers"]
                return {"ok": True}

        with tempfile.TemporaryDirectory() as td:
            Path(td, ".env").write_text("NUGEN_API_KEY=dotenv-key\n", encoding="utf-8")
            http = MockHTTP()
            with patch("src.nugen.client.load_env_file", side_effect=lambda override: load_env_file(Path(td, ".env"), override=override)), patch.dict(
                "os.environ", {"NUGEN_API_KEY": "stale-process-key"}
            ):
                self.assertEqual(NugenClient(http=http)._request_json("GET", "/test"), {"ok": True})
            self.assertEqual(http.headers["Authorization"], "Bearer dotenv-key")
            self.assertEqual(http.headers["User-Agent"], "contract-intelligence/1.0")

    def test_default_env_path_is_project_root_not_current_directory(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_module = root / "src" / "nugen" / "client.py"
            fake_module.parent.mkdir(parents=True)
            fake_module.touch()
            (root / ".env").write_text("NUGEN_API_KEY=project-root-key\n", encoding="utf-8")
            with patch("src.nugen.client.__file__", str(fake_module)), patch.dict(
                "os.environ", {"NUGEN_API_KEY": "stale-process-key"}
            ):
                load_env_file(override=True)
                self.assertEqual(os.environ["NUGEN_API_KEY"], "project-root-key")

    def test_explicit_api_key_takes_precedence_over_dotenv(self):
        class MockHTTP:
            def request(self, method, url, **kwargs):
                self.headers = kwargs["headers"]
                return {"ok": True}

        with tempfile.TemporaryDirectory() as td:
            Path(td, ".env").write_text("NUGEN_API_KEY=dotenv-key\n", encoding="utf-8")
            http = MockHTTP()
            with patch("src.nugen.client.load_env_file", side_effect=lambda override: load_env_file(Path(td, ".env"), override=override)):
                NugenClient(api_key="explicit-key", http=http)._request_json("GET", "/test")
            self.assertEqual(http.headers["Authorization"], "Bearer explicit-key")
            self.assertEqual(http.headers["User-Agent"], "contract-intelligence/1.0")

    def test_urllib_requests_include_user_agent(self):
        class MockResponse:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return None

            def read(self):
                return b'{"ok": true}'

        with patch("src.nugen.client.urlopen", return_value=MockResponse()) as urlopen:
            NugenClient(api_key="mock")._request_json("GET", "/test")
        request = urlopen.call_args.args[0]
        self.assertEqual(request.get_header("User-agent"), "contract-intelligence/1.0")

    def test_malformed_json_is_logged_and_reported(self):
        class MockResponse:
            status = 200
            headers = {"Content-Type": "application/json"}

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return None

            def read(self):
                return b"not-json"

        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "transactions.jsonl"
            with patch("src.nugen.client.urlopen", return_value=MockResponse()):
                with self.assertRaises(NugenIntegrationError) as caught:
                    NugenClient(api_key="mock", transaction_log_path=log)._request_json("GET", "/test")
            self.assertEqual(caught.exception.error_category, "invalid_response")
            transaction = json.loads(log.read_text(encoding="utf-8"))
            self.assertEqual(transaction["status"], 200)
            self.assertEqual(transaction["response"], "not-json")
            self.assertEqual(transaction["error"], "invalid_json")

    def test_http_errors_preserve_status_and_sanitized_category(self):
        for status, category in [(401, "authentication_rejected"), (403, "access_forbidden")]:
            error = HTTPError("https://api.nugen.in/test", status, "rejected", {}, None)
            with patch("src.nugen.client.urlopen", side_effect=error):
                with self.assertRaises(NugenIntegrationError) as caught:
                    NugenClient(api_key="mock")._request_json("GET", "/test")
            self.assertEqual(caught.exception.status_code, status)
            self.assertEqual(caught.exception.error_category, category)

    def test_network_errors_report_dns_cause_without_details(self):
        with patch("src.nugen.client.urlopen", side_effect=URLError(socket.gaierror("private detail"))):
            with self.assertRaises(NugenIntegrationError) as caught:
                NugenClient(api_key="mock")._request_json("GET", "/test")
        self.assertIsNone(caught.exception.status_code)
        self.assertEqual(caught.exception.error_category, "dns_resolution_error")
        self.assertNotIn("private detail", str(caught.exception))
        self.assertEqual(caught.exception.exception_type,"URLError")
        self.assertEqual(caught.exception.reason_type,"gaierror")
        self.assertIsNotNone(caught.exception.elapsed_seconds)

    def test_network_errors_capture_refusal_timeout_tls_and_policy_metadata(self):
        cases=[(ConnectionRefusedError(10061,"secret text"),"connection_refused"),
               (TimeoutError("secret timeout"),"timeout"),
               (__import__('ssl').SSLError("secret TLS"),"tls_error"),
               (PermissionError(10013,"secret policy"),"network_permission_denied")]
        for reason,category in cases:
            with patch("src.nugen.client.urlopen",side_effect=URLError(reason)):
                with self.assertRaises(NugenIntegrationError) as caught: NugenClient(api_key="unused")._request_json("GET","/safe-test")
            self.assertEqual(caught.exception.error_category,category)
            self.assertEqual(caught.exception.reason_type,type(reason).__name__)
            self.assertNotIn("secret",str(caught.exception))
            self.assertIsNotNone(caught.exception.elapsed_seconds)

    def test_upload_dry_run_does_not_load_sdk(self):
        with tempfile.TemporaryDirectory() as td:
            f=Path(td)/"synthetic.txt"; f.write_text("fictional clause",encoding="utf-8")
            result=NugenClient().upload_knowledge([f])
            self.assertTrue(result["dry_run"])
            jsonl=Path(td)/"training.jsonl"; jsonl.write_text('{"prompt":"q","answer":"a"}\n',encoding="utf-8")
            self.assertTrue(NugenClient().upload_knowledge([jsonl])["dry_run"])

    def test_upload_uses_verified_sdk_function(self):
        with tempfile.TemporaryDirectory() as td:
            f=Path(td)/"synthetic.txt"; f.write_text("fictional clause",encoding="utf-8")
            class MockResponse:
                headers={"x-request-id":"req-1","Set-Cookie":"sensitive"}
                def __enter__(self): return self
                def __exit__(self,*args): return None
                def read(self): return b'{"document_ids":["doc-1"]}'
                def getcode(self): return 200
            log=Path(td)/"transactions.jsonl"
            client=NugenClient(api_key="secret",transaction_log_path=log)
            with patch("src.nugen.client.urlopen",return_value=MockResponse()) as urlopen:
                result=client.upload_knowledge([f],dry_run=False,approved=True)
            self.assertEqual(result["document_ids"],["doc-1"])
            request=urlopen.call_args.args[0]
            self.assertEqual(request.get_header("User-agent"),"contract-intelligence/1.0")
            self.assertIn("multipart/form-data",request.get_header("Content-type"))
            serialized=log.read_text(encoding="utf-8")
            self.assertNotIn("secret",serialized)
            self.assertNotIn("Set-Cookie",serialized)
            self.assertIn("req-1",serialized)

    def test_status_ready_failed_and_timeout(self):
        client=NugenClient(api_key="mock")
        for states, expected in [(["READY"],"READY"),(["QUEUED","READY"],"READY")]:
            with patch.object(NugenClient,"get_knowledge_status",side_effect=[{"status":state} for state in states]):
                self.assertEqual(client.wait_knowledge_ready("d",dry_run=False,approved=True,sleep=lambda _:None),expected)
        with patch.object(NugenClient,"get_knowledge_status",return_value={"status":"FAILED"}), self.assertRaises(NugenIntegrationError):
            client.wait_knowledge_ready("d",dry_run=False,approved=True)
        with patch.object(NugenClient,"get_knowledge_status",return_value={"status":"PROCESSING"}), patch("src.nugen.client.time.monotonic",side_effect=[0,0,2]), self.assertRaises(TimeoutError):
            client.wait_knowledge_ready("d",timeout_seconds=1,dry_run=False,approved=True)

    def test_unknown_ops_blocked_and_cost_preview(self):
        with self.assertRaises(OperationUnverifiedError): NugenClient().unverified("not documented")
        benchmark_plan=NugenClient().create_benchmark(document_ids=["d1"],n_samples=32)
        self.assertEqual(benchmark_plan["route"],"/api/v3/benchmarks/create")
        self.assertEqual(benchmark_plan["json"]["n_samples"],32)
        estimate=preview("alignment","candidate",1000,"training")
        self.assertEqual(estimate["estimated_cost_inr"],4.617)
        self.assertTrue(estimate["requires_approval"])

    def test_documented_benchmark_evaluation_embedding_and_rerank_requests(self):
        class MockHTTP:
            def __init__(self): self.calls=[]
            def request(self,method,url,**kwargs):
                self.calls.append((method,url,kwargs))
                if url.endswith("/benchmarks/create"): return {"benchmark_id":"b1","status":"QUEUED"}
                if url.endswith("/evaluations/create"): return {"evaluation_id":"e1","status":"PROCESSING"}
                if url.endswith("/inference/embeddings"): return {"usage":{"total_tokens":12},"data":[]}
                if url.endswith("/inference/reranker"): return {"results":[{"index":0,"relevance_score":0.9}]}
                return {"evaluation_id":"e1","status":"READY"}
        http=MockHTTP()
        client=NugenClient(api_key="mock",http=http)
        with patch("src.nugen.client.append_ledger"):
            self.assertEqual(client.create_benchmark(document_ids=["d1"],n_samples=32,dry_run=False,approved=True)["benchmark_id"],"b1")
            self.assertEqual(client.create_evaluation(model_id="m1",benchmark_id="b1",baseline_model_id="base",dry_run=False,approved=True)["evaluation_id"],"e1")
            self.assertEqual(client.embed(model="m1",input=["policy"],dry_run=False,approved=True)["usage"]["total_tokens"],12)
            self.assertEqual(client.rerank(model="m1",query="liability",documents=["policy"],method="optimal",top_n=1,dry_run=False,approved=True)["results"][0]["index"],0)
        self.assertEqual([call[1].split("api.nugen.in")[-1] for call in http.calls],[
            "/api/v3/benchmarks/create","/api/v3/evaluations/create",
            "/api/v3/inference/embeddings","/api/v3/inference/reranker",
        ])

    def test_base_model_alignment_and_status_adapters(self):
        class MockHTTP:
            def __init__(self): self.calls=[]
            def request(self, method, url, **kwargs):
                self.calls.append((method,url,kwargs))
                if url.endswith("/models/base"): return {"models":[{"model_id":"Qwen/model"}]}
                if url.endswith("/alignment-projects/create"): return {"alignment_id":"a1","status":"QUEUED"}
                return NugenClientTests.alignment_response("READY")
        http=MockHTTP(); client=NugenClient(api_key="mock",http=http)
        self.assertEqual(client.list_base_models(dry_run=False)["models"][0]["model_id"],"Qwen/model")
        self.assertEqual(client.create_alignment(alignment_name="Test",base_model_id="Qwen/model",document_ids=["d1"],workflow_id="w",benchmark_id="b",description="x",dry_run=False,approved=True)["alignment_id"],"a1")
        self.assertEqual(len(http.calls),2)
        self.assertEqual(client.get_alignment_status("a1",dry_run=False)["status"],"READY")
        self.assertEqual(client.poll_alignment_status("a1",dry_run=False,approved=True)["status"],"READY")

    def test_aligned_model_listing_uses_documented_response_shape(self):
        response={"domain_aligned_models":[{"model_id":"model-1","deployment_status":"DEPLOYED"}]}
        class MockHTTP:
            def request(self,*args,**kwargs): return response
        client=NugenClient(api_key="mock",http=MockHTTP())
        self.assertEqual(client.list_aligned_models(dry_run=False),response)
        with self.assertRaises(ValueError):
            client.list_aligned_models(limit=101)

    def test_transaction_log_captures_response_and_latency_without_secrets(self):
        class MockResponse:
            status_code=200
            headers={"X-Request-ID":"req-9","Set-Cookie":"cookie-secret","X-Auth-Token":"header-secret"}
            def json(self): return {"result":"ok","token":"body-secret","usage":{"total_tokens":8}}
        class MockHTTP:
            def request(self,*args,**kwargs):
                self.kwargs=kwargs
                return MockResponse()
        with tempfile.TemporaryDirectory() as td:
            log=Path(td)/"transactions.jsonl"
            http=MockHTTP()
            client=NugenClient(api_key="api-secret",http=http,transaction_log_path=log)
            with patch("src.nugen.client.append_ledger"):
                self.assertEqual(client._request_json("GET","/api/v3/models/aligned"),MockResponse().json())
            text=log.read_text(encoding="utf-8")
            record=json.loads(text)
            self.assertEqual(record["status"],200)
            self.assertEqual(record["response"]["token"],"[REDACTED]")
            self.assertEqual(record["response"]["usage"]["total_tokens"],8)
            self.assertGreaterEqual(record["latency_ms"],0)
            self.assertEqual(record["response_headers"],{"X-Request-ID":"req-9"})
            self.assertNotIn("api-secret",text)
            self.assertNotIn("body-secret",text)
            self.assertNotIn("header-secret",text)

    def test_alignment_required_fields_and_dry_runs(self):
        client=NugenClient()
        with self.assertRaises(ValueError): client.create_alignment(alignment_name="",base_model_id="m",document_ids=["d"])
        self.assertTrue(client.list_base_models()["dry_run"])
        self.assertTrue(client.get_alignment_status("x")["dry_run"])
        self.assertEqual(client.get_alignment_status("align-1")["route"],"/api/v3/alignment-projects/align-1")

    def test_alignment_detail_fields_and_status_states(self):
        payload=self.alignment_response("PROCESSING",progress=42,queue_position=2,performance_metrics={"accuracy_before":0.5,"accuracy_after":0.7,"uncertainty_before":0.4,"uncertainty_after":0.2,"domain_violations_before":5,"domain_violations_after":2},evaluation_id="e1",model_id="m1",error=None,is_adapter_available=False,stop_requested_at=None,early_deployable=True,completed_at=None,updated_at=None,eta_seconds=None,estimated_completion=None,gpu_training_completed=None,unrecognized="discarded")
        class MockHTTP:
            def request(self,*args,**kwargs): return payload
        result=NugenClient(api_key="mock",http=MockHTTP()).get_alignment_status("a1",dry_run=False)
        self.assertEqual(result["progress"],42)
        self.assertNotIn("unrecognized",result)
        for state in ("QUEUED","PROCESSING","READY","FAILED","STOPPED"):
            payload["status"]=state
            self.assertEqual(NugenClient(api_key="mock",http=MockHTTP()).get_alignment_status("a1",dry_run=False)["status"],state)

    def test_alignment_status_auth_timeout_and_failed_poll(self):
        error=HTTPError("https://api.nugen.in/api/v3/alignment-projects/a",401,"no",{},None)
        with patch("src.nugen.client.urlopen",side_effect=error), self.assertRaises(NugenIntegrationError) as caught:
            NugenClient(api_key="mock").get_alignment_status("a",dry_run=False)
        self.assertEqual(caught.exception.status_code,401)
        with patch("src.nugen.client.urlopen",side_effect=TimeoutError()), self.assertRaises(NugenIntegrationError):
            NugenClient(api_key="mock").get_alignment_status("a",dry_run=False)
        class MockHTTP:
            def request(self,*args,**kwargs): return NugenClientTests.alignment_response("FAILED",error="training failed")
        failed=NugenClient(api_key="mock",http=MockHTTP()).poll_alignment_status("a",dry_run=False,approved=True)
        self.assertEqual(failed["status"],"FAILED")

    def test_alignment_detail_requires_schema_fields_and_create_response_id(self):
        class MockHTTP:
            def __init__(self,payload): self.payload=payload
            def request(self,*args,**kwargs): return self.payload
        payload=self.alignment_response()
        del payload["creator"]
        with self.assertRaises(NugenIntegrationError): NugenClient(api_key="mock",http=MockHTTP(payload)).get_alignment_status("a",dry_run=False)
        with self.assertRaises(NugenIntegrationError): NugenClient(api_key="mock",http=MockHTTP({"status":"QUEUED"})).create_alignment(alignment_name="x",base_model_id="m",document_ids=["d"],dry_run=False,approved=True)

    def test_inference_request_construction_and_dry_run(self):
        client=NugenClient()
        result=client.infer(model="model_01macpvr9rxjhcc2",messages=[{"role":"system","content":"Ask your question","name":"test"}],max_tokens=200,prompt_truncate_len=123,temperature=1,stream=True)
        self.assertEqual(result["method"],"POST")
        self.assertEqual(result["url"],"https://api.nugen.in/api/v3/inference/chat/completions")
        self.assertEqual(result["json"],{"model":"model_01macpvr9rxjhcc2","messages":[{"role":"system","content":"Ask your question","name":"test"}],"max_tokens":200,"prompt_truncate_len":123,"temperature":1,"stream":True})

    def test_inference_auth_errors_timeout_and_response_passthrough(self):
        class MockHTTP:
            def __init__(self,result=None,error=None): self.result=result; self.error=error; self.calls=[]
            def request(self,*args,**kwargs):
                self.calls.append((args,kwargs))
                if self.error: raise self.error
                return self.result
        payload={"choices":[{"message":{"content":"raw response"}}],"usage":{"prompt_tokens":12,"completion_tokens":8}}
        http=MockHTTP(payload)
        with patch("src.nugen.client.append_ledger") as save_usage:
            result=NugenClient(api_key="mock",http=http).infer(model="m",messages=[{"role":"user","content":"q"}],dry_run=False,approved=True)
        self.assertEqual(result,payload)
        args,kwargs=http.calls[0]
        self.assertEqual(args[0],"POST")
        self.assertEqual(kwargs["headers"]["Authorization"],"Bearer mock")
        self.assertEqual(kwargs["headers"]["User-Agent"], "contract-intelligence/1.0")
        self.assertEqual(kwargs["timeout"],90)
        self.assertIsNone(kwargs["json"].get("prompt_truncate_len"))
        self.assertEqual(args[1],"https://api.nugen.in/api/v3/inference/chat/completions")
        entry=save_usage.call_args.args[0]
        self.assertEqual(entry["token_volume"],20)
        self.assertEqual(entry["actual_cost_inr"],"")
        notes=json.loads(entry["notes"])
        self.assertEqual((notes["prompt_tokens"],notes["completion_tokens"]), (12,8))
        self.assertEqual(notes["charge_status"],"estimate_only")
        for error in (HTTPError("https://api.nugen.in",401,"bad",{},None),TimeoutError()):
            with self.assertRaises(NugenIntegrationError): NugenClient(api_key="mock",http=MockHTTP(error=error)).infer(model="m",messages=[{"role":"user","content":"q"}],dry_run=False,approved=True)

    def test_inference_streaming_parses_documented_sse_and_records_usage(self):
        events=[
            {"id":"nugen-abc123","created":1704123600.0,"model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":"Review"},"finish_reason":None}]},
            {"id":"nugen-abc123","created":1704123600.0,"model":"m","choices":[{"index":0,"delta":{"content":" complete"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}},
        ]
        lines=[]
        for event in events:
            lines.extend([("data: "+json.dumps(event)).encode(),b""])
        lines.append(b"data: [DONE]")
        class MockStream:
            def __init__(self): self.closed=False
            def iter_lines(self,decode_unicode=True):
                self.decode_unicode=decode_unicode
                return iter(lines)
            def close(self): self.closed=True
        class MockHTTP:
            def __init__(self): self.response=MockStream(); self.calls=[]
            def request(self,*args,**kwargs):
                self.calls.append((args,kwargs))
                return self.response
        http=MockHTTP()
        with patch("src.nugen.client.append_ledger") as save_usage:
            response=list(NugenClient(api_key="mock",http=http).infer(model="m",messages=[{"role":"user","content":"Review this clause"}],stream=True,dry_run=False,approved=True))
        self.assertEqual(response,events)
        args,kwargs=http.calls[0]
        self.assertEqual(args,("POST","https://api.nugen.in/api/v3/inference/chat/completions"))
        self.assertEqual(kwargs["headers"]["Authorization"],"Bearer mock")
        self.assertEqual(kwargs["headers"]["User-Agent"], "contract-intelligence/1.0")
        self.assertEqual(kwargs["timeout"],30)
        self.assertTrue(kwargs["stream"])
        self.assertEqual(kwargs["json"],{"model":"m","messages":[{"role":"user","content":"Review this clause"}],"max_tokens":200,"temperature":1,"stream":True})
        self.assertTrue(http.response.closed)
        entry=save_usage.call_args.args[0]
        self.assertEqual(entry["token_volume"],15)
        self.assertEqual(json.loads(entry["notes"]),{"usage_source":"Nugen response","prompt_tokens":10,"completion_tokens":5,"total_tokens":15})
        self.assertEqual(entry["actual_cost_inr"],"")

    def test_inference_stream_errors_and_early_end(self):
        class MockHTTP:
            def __init__(self,error): self.error=error
            def request(self,*args,**kwargs): raise self.error
        for error, status in [
            (HTTPError("https://api.nugen.in",403,"forbidden",{},None),403),
            (TimeoutError(),None),
        ]:
            client=NugenClient(api_key="mock",http=MockHTTP(error))
            with self.assertRaises(NugenIntegrationError) as caught:
                list(client.infer(model="m",messages=[{"role":"user","content":"q"}],stream=True,dry_run=False,approved=True))
            self.assertEqual(caught.exception.status_code,status)
        class IncompleteStream:
            def iter_lines(self,decode_unicode=True): return iter([b'data: {"id":"x"}'])
            def close(self): pass
        class StreamHTTP:
            def request(self,*args,**kwargs): return IncompleteStream()
        with self.assertRaisesRegex(NugenIntegrationError,"\\[DONE\\]"):
            list(NugenClient(api_key="mock",http=StreamHTTP()).infer(model="m",messages=[{"role":"user","content":"q"}],stream=True,dry_run=False,approved=True))
        class TimedOutStream:
            def iter_lines(self,decode_unicode=True):
                raise TimeoutError()
                yield b""
            def close(self): pass
        class TimedOutHTTP:
            def request(self,*args,**kwargs): return TimedOutStream()
        with self.assertRaises(NugenIntegrationError) as caught:
            list(NugenClient(api_key="mock",http=TimedOutHTTP()).infer(model="m",messages=[{"role":"user","content":"q"}],stream=True,dry_run=False,approved=True))
        self.assertEqual(caught.exception.error_category,"timeout")

    def test_inference_live_requires_approval(self):
        client=NugenClient(api_key="mock")
        with self.assertRaises(NugenIntegrationError): client.infer(model="m",messages=[{"role":"user","content":"q"}],dry_run=False)

    def test_inference_smoke_questions_match_benchmark_cases(self):
        requests=json.loads(Path("outputs/nugen_inference_smoke_requests.json").read_text(encoding="utf-8"))
        cases={row["case_id"]:row for row in map(json.loads,Path("data/benchmarks/heldout.jsonl").read_text(encoding="utf-8").splitlines())}
        self.assertEqual([item["case_id"] for item in requests],["H004","H007","H010"])
        for item in requests:
            self.assertEqual(item["url"],"https://api.nugen.in/api/v3/inference/chat/completions")
            self.assertEqual(item["json"]["model"],"model_01macpvr9rxjhcc2")
            self.assertIn(cases[item["case_id"]]["input"],item["json"]["messages"][0]["content"])

    def test_paid_operations_require_approval(self):
        client=NugenClient(api_key="mock",http=object())
        with self.assertRaises(NugenIntegrationError): client.create_alignment(alignment_name="x",base_model_id="m",document_ids=["d"],dry_run=False,approved=False)
        with tempfile.TemporaryDirectory() as td:
            f=Path(td)/"a.txt";f.write_text("x",encoding="utf-8")
            with self.assertRaises(NugenIntegrationError): client.upload_knowledge([f],dry_run=False)


if __name__ == "__main__": unittest.main()
