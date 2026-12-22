"""Dry-run-first Nugen client for documented operations.

Live operations require explicit invocation and approval; the client never
changes inference-capture settings.
"""
from __future__ import annotations

import os
import json
import hashlib
import re
import socket
import ssl
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
from .costs import RATES, append_ledger


class NugenIntegrationError(RuntimeError):
    def __init__(self, message: str, *, status_code: int | None = None, error_category: str | None = None,
                 exception_type: str | None = None, reason_type: str | None = None,
                 native_error_code: int | None = None, socket_error_code: int | None = None,
                 elapsed_seconds: float | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.error_category = error_category
        self.exception_type=exception_type
        self.reason_type=reason_type
        self.native_error_code=native_error_code
        self.socket_error_code=socket_error_code
        self.elapsed_seconds=elapsed_seconds


class OperationUnverifiedError(NugenIntegrationError):
    pass


RESOURCE_STATUSES={"CREATED","QUEUED","PROCESSING","READY","FAILED","STOPPED"}
INFERENCE_ROUTE="/api/v3/inference/chat/completions"
USER_AGENT="contract-intelligence/1.0"


def _network_error_category(reason: Any) -> str:
    if isinstance(reason, (TimeoutError, socket.timeout)):
        return "timeout"
    if isinstance(reason, ssl.SSLCertVerificationError):
        return "tls_certificate_error"
    if isinstance(reason, ssl.SSLError):
        return "tls_error"
    if isinstance(reason, socket.gaierror):
        return "dns_resolution_error"
    if isinstance(reason, ConnectionRefusedError):
        return "connection_refused"
    if isinstance(reason, (ConnectionResetError, ConnectionAbortedError)):
        return "connection_lost"
    if isinstance(reason, PermissionError) or (
        isinstance(reason, OSError) and getattr(reason, "winerror", None) in {10013, 10101}
    ):
        return "network_permission_denied"
    return "network_or_policy"


def parse_alignment_create_response(response: Any) -> dict[str, Any]:
    if not isinstance(response,dict) or not isinstance(response.get("alignment_id"),str):
        raise NugenIntegrationError("Alignment create response omitted required alignment_id")
    if response.get("status") is not None and response["status"] not in RESOURCE_STATUSES:
        raise NugenIntegrationError("Alignment create response contained an unknown status")
    if response.get("message") is not None and not isinstance(response["message"],str):
        raise NugenIntegrationError("Alignment create response had invalid message type")
    return {k:response[k] for k in ("alignment_id","status","message") if k in response}


def load_env_file(path: str | Path | None = None, *, override: bool = False) -> None:
    """Load simple KEY=VALUE lines without printing secrets."""
    env_path = Path(path) if path is not None else Path(__file__).resolve().parents[2] / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip("\"'")
        if key and (override or key not in os.environ):
            os.environ[key] = value


class NugenClient:
    def __init__(self, api_key: str | None = None, *, sdk: Any = None, client: Any = None,
                 http: Any = None, transaction_log_path: str | Path | None = None):
        self._api_key = api_key
        self._sdk = sdk
        self._client = client
        self._http = http
        self._transaction_log_path = Path(transaction_log_path) if transaction_log_path is not None else None

    def _get_api_key(self) -> str:
        if self._api_key:
            return self._api_key
        load_env_file(override=True)
        token = os.environ.get("NUGEN_API_KEY")
        if not token:
            raise NugenIntegrationError("NUGEN_API_KEY is not configured")
        return token

    @staticmethod
    def _redact(value: Any) -> Any:
        sensitive_keys = {"authorization", "api_key", "apikey", "token", "access_token", "refresh_token", "secret", "password"}
        if isinstance(value, dict):
            return {
                key: "[REDACTED]" if str(key).casefold() in sensitive_keys else NugenClient._redact(item)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [NugenClient._redact(item) for item in value]
        if isinstance(value, str):
            text = re.sub(r"(?i)(bearer\s+)[^\s\"'<>]+", r"\1[REDACTED]", value)
            return re.sub(r"(?i)((?:nugen_)?api[_ -]?key\s*[:=]\s*)[^\s,;]+", r"\1[REDACTED]", text)
        return value

    @staticmethod
    def _safe_response_headers(headers: Any) -> dict[str, str]:
        if not hasattr(headers, "items"):
            return {}
        blocked = {"authorization", "proxy-authorization", "cookie", "set-cookie", "x-api-key", "api-key"}
        return {
            str(key): str(value)
            for key, value in headers.items()
            if str(key).casefold() not in blocked and not any(part in str(key).casefold() for part in ("token", "secret"))
        }

    def _record_transaction(self, *, method: str, route: str, request: Any, status: int | None,
                            headers: Any, response: Any, started: float, error: str | None = None,
                            context: dict[str, Any] | None = None) -> None:
        if self._transaction_log_path is None:
            return
        safe_request = self._redact(request)
        safe_response = self._redact(response)
        # Contract prompts and generated findings can contain confidential text.
        # Keep operational metadata for inference, but never persist prompt or answer bodies.
        if route == INFERENCE_ROUTE and isinstance(request, dict):
            safe_request = {
                key: value for key, value in request.items()
                if key not in {"messages", "input"}
            }
            safe_request["messages"] = [
                {
                    "role": item.get("role"),
                    "content_chars": len(item.get("content", "")) if isinstance(item, dict) and isinstance(item.get("content"), str) else None,
                    "content_sha256": hashlib.sha256(item.get("content", "").encode("utf-8")).hexdigest()
                    if isinstance(item, dict) and isinstance(item.get("content"), str) else None,
                }
                for item in request.get("messages", [])
                if isinstance(item, dict)
            ]
        if route == INFERENCE_ROUTE and isinstance(response, dict):
            safe_response = {
                key: value for key, value in response.items()
                if key not in {"choices", "data", "output", "content"}
            }
            if isinstance(response.get("choices"), list):
                safe_response["choice_count"] = len(response["choices"])
        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "method": method,
            "route": route,
            "request": safe_request,
            "status": status,
            "response_headers": self._safe_response_headers(headers),
            "response": safe_response,
            "latency_ms": round((time.monotonic() - started) * 1000, 3),
        }
        if context:
            record["context"] = self._redact(context)
        if error:
            record["error"] = error
        try:
            self._transaction_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self._transaction_log_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=True, separators=(",", ":")) + "\n")
        except OSError as exc:
            raise NugenIntegrationError(
                "Nugen response could not be saved to the transaction log; do not retry automatically"
            ) from exc

    def _record_api_usage(self, route: str, payload: dict[str, Any] | None, response: Any) -> None:
        if not isinstance(response, dict) or "usage" not in response:
            return
        usage = response["usage"]
        if not isinstance(usage, dict):
            raise NugenIntegrationError("Nugen returned malformed token usage")
        counts: dict[str, int] = {}
        for field in ("prompt_tokens", "completion_tokens", "input_tokens", "output_tokens", "total_tokens"):
            if field in usage:
                value = usage[field]
                if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                    raise NugenIntegrationError("Nugen returned invalid token usage")
                counts[field] = value
        token_volume = counts.get("total_tokens")
        if token_volume is None and {"prompt_tokens", "completion_tokens"}.issubset(counts):
            token_volume = counts["prompt_tokens"] + counts["completion_tokens"]
        if token_volume is None and {"input_tokens", "output_tokens"}.issubset(counts):
            token_volume = counts["input_tokens"] + counts["output_tokens"]
        if token_volume is None:
            raise NugenIntegrationError("Nugen usage response omitted a total token count")
        model = payload.get("model", "") if isinstance(payload, dict) else ""
        rate_key = "aligned_inference" if str(model).startswith("model_") else "general_inference"
        rate_application = (
            "endpoint-specific pricing not confirmed"
            if route.endswith(("/inference/embeddings", "/inference/reranker"))
            else "model-size tier from Nugen Pricing UI"
        )
        # Only apply the configured inference rates to the chat-completions
        # endpoint. Embedding/reranker pricing is not confirmed by this client,
        # so leave the estimate blank rather than misstate spend.
        is_chat_inference = route == INFERENCE_ROUTE
        estimated = token_volume * RATES[rate_key] / 1_000_000 if is_chat_inference else None
        entry = {
            "operation": route.rsplit("/", 1)[-1],
            "model": model,
            "token_volume": token_volume,
            "estimated_cost_inr": f"{estimated:.6f}" if estimated is not None else "",
            "actual_cost_inr": "",
            "notes": json.dumps({
                "usage_source": "Nugen response",
                "charge_status": "estimate_only" if estimated is not None else "unpriced_endpoint",
                "rate_source": "Nugen Pricing UI approximate INR conversion; billing processed in USD"
                    if estimated is not None else "Endpoint-specific pricing not confirmed",
                "rate_application": rate_application,
                "rate_key": rate_key if estimated is not None else None,
                **counts
            }, sort_keys=True),
        }
        ledger_path = Path(__file__).resolve().parents[2] / "costs" / "usage_ledger.csv"
        try:
            append_ledger(entry, path=ledger_path)
        except OSError as exc:
            raise NugenIntegrationError(
                "Nugen returned usage, but the local ledger could not be updated; do not retry automatically"
            ) from exc

    def _request_json(self, method: str, route: str, payload: dict[str, Any] | None = None,
                      *, transaction_context: dict[str, Any] | None = None,
                      timeout_seconds: int = 30) -> Any:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        started = time.monotonic()
        token = self._get_api_key()
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
        }
        if self._http is not None:
            try:
                response = self._http.request(method, "https://api.nugen.in" + route, headers=headers, json=payload, timeout=timeout_seconds)
                status = getattr(response, "status_code", None)
                response_headers = getattr(response, "headers", {})
                try:
                    response_body = response.json() if hasattr(response, "json") else response
                except ValueError as exc:
                    response_text = getattr(response, "text", "")
                    self._record_transaction(method=method, route=route, request=payload, status=status,
                                             headers=response_headers, response=response_text, started=started,
                                             error="invalid_json", context=transaction_context)
                    raise NugenIntegrationError("Nugen returned a malformed JSON response",
                                                status_code=status, error_category="invalid_response") from exc
                self._record_transaction(method=method, route=route, request=payload, status=status,
                                         headers=response_headers, response=response_body, started=started,
                                         context=transaction_context)
                if hasattr(response, "raise_for_status"):
                    response.raise_for_status()
                self._record_api_usage(route, payload, response_body)
                return response_body
            except HTTPError as exc:
                self._record_transaction(method=method, route=route, request=payload, status=exc.code,
                                         headers=exc.headers, response=exc.read().decode("utf-8", errors="replace"),
                                         started=started, error="http_error", context=transaction_context)
                category={401:"authentication_rejected",403:"access_forbidden"}.get(exc.code,"http_error")
                raise NugenIntegrationError(f"Nugen request failed ({method} {route}; HTTP {exc.code})",status_code=exc.code,error_category=category) from exc
            except TimeoutError as exc:
                self._record_transaction(method=method, route=route, request=payload, status=None,
                                         headers={}, response=None, started=started, error="timeout",
                                         context=transaction_context)
                raise NugenIntegrationError(f"Nugen request failed ({method} {route}; timeout)",error_category="timeout") from exc
        req = Request("https://api.nugen.in" + route, data=body, method=method, headers=headers)
        try:
            with urlopen(req, timeout=timeout_seconds) as response:
                raw_response = response.read()
                status = getattr(response, "status", None)
                if status is None and callable(getattr(response, "getcode", None)):
                    status = response.getcode()
                try:
                    response_body = json.loads(raw_response.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    self._record_transaction(method=method, route=route, request=payload, status=status,
                                             headers=getattr(response, "headers", {}),
                                             response=raw_response.decode("utf-8", errors="replace"),
                                             started=started, error="invalid_json", context=transaction_context)
                    raise NugenIntegrationError("Nugen returned a malformed JSON response",
                                                status_code=status, error_category="invalid_response") from exc
                self._record_transaction(method=method, route=route, request=payload,
                                         status=status,
                                         headers=getattr(response, "headers", {}),
                                         response=response_body, started=started,
                                         context=transaction_context)
                self._record_api_usage(route, payload, response_body)
                return response_body
        except HTTPError as exc:
            self._record_transaction(method=method, route=route, request=payload, status=exc.code,
                                     headers=exc.headers, response=exc.read().decode("utf-8", errors="replace"),
                                     started=started, error="http_error", context=transaction_context)
            category = {401: "authentication_rejected", 403: "access_forbidden"}.get(exc.code, "http_error")
            raise NugenIntegrationError(
                f"Nugen request failed ({method} {route}; HTTP {exc.code})",
                status_code=exc.code,
                error_category=category,
                exception_type=type(exc).__name__,elapsed_seconds=time.monotonic()-started,
            ) from exc
        except URLError as exc:
            reason = exc.reason
            category = _network_error_category(reason)
            self._record_transaction(method=method, route=route, request=payload, status=None,
                                     headers={}, response=None, started=started, error=category,
                                     context=transaction_context)
            native=getattr(reason,"winerror",None)
            if native is None: native=getattr(reason,"errno",None)
            socket_code=getattr(reason,"errno",None) if isinstance(reason,OSError) else None
            raise NugenIntegrationError(
                f"Nugen request failed ({method} {route}; {category})",
                error_category=category,
                exception_type=type(exc).__name__,reason_type=type(reason).__name__,
                native_error_code=native,socket_error_code=socket_code,
                elapsed_seconds=time.monotonic()-started,
            ) from exc
        except TimeoutError as exc:
            self._record_transaction(method=method, route=route, request=payload, status=None,
                                     headers={}, response=None, started=started, error="timeout",
                                     context=transaction_context)
            raise NugenIntegrationError(
                f"Nugen request failed ({method} {route}; timeout)",
                error_category="timeout",
                exception_type=type(exc).__name__,reason_type=type(exc).__name__,elapsed_seconds=time.monotonic()-started,
            ) from exc

    def _record_inference_usage(self, model: str, usage: Any) -> None:
        if not isinstance(usage, dict):
            raise NugenIntegrationError("Inference response had invalid documented usage data")
        counts: dict[str, int] = {}
        for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
            if field not in usage:
                continue
            value = usage[field]
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise NugenIntegrationError("Inference response had invalid documented token usage")
            counts[field] = value
        if not counts:
            return
        entry = {
            "operation": "inference",
            "model": model,
            "token_volume": counts.get("total_tokens", ""),
            "actual_cost_inr": "",
            "notes": json.dumps({"usage_source": "Nugen response", **counts}, sort_keys=True),
        }
        ledger_path = Path(__file__).resolve().parents[2] / "costs" / "usage_ledger.csv"
        try:
            append_ledger(entry, path=ledger_path)
        except OSError as exc:
            raise NugenIntegrationError(
                "Inference completed, but usage could not be saved to the local ledger; do not retry automatically"
            ) from exc

    @staticmethod
    def _parse_sse_event(data: str) -> dict[str, Any] | None:
        if data == "[DONE]":
            return None
        try:
            event = json.loads(data)
        except json.JSONDecodeError as exc:
            raise NugenIntegrationError("Nugen returned an invalid streaming event") from exc
        if not isinstance(event, dict):
            raise NugenIntegrationError("Nugen returned a non-object streaming event")
        return event

    def _iter_inference_stream(self, response: Any, model: str) -> Iterator[dict[str, Any]]:
        usage: Any = None
        completed = False
        data_lines: list[str] = []
        lines = response.iter_lines(decode_unicode=True) if hasattr(response, "iter_lines") else response
        try:
            for raw_line in lines:
                line = raw_line.decode("utf-8") if isinstance(raw_line, bytes) else str(raw_line)
                line = line.rstrip("\r\n")
                if not line:
                    if not data_lines:
                        continue
                    event = self._parse_sse_event("\n".join(data_lines))
                    data_lines.clear()
                    if event is None:
                        completed = True
                        if usage is not None:
                            self._record_inference_usage(model, usage)
                        return
                    if "usage" in event:
                        usage = event["usage"]
                    yield event
                elif line.startswith("data:"):
                    data_lines.append(line[5:].lstrip(" "))
            if data_lines:
                event = self._parse_sse_event("\n".join(data_lines))
                if event is None:
                    completed = True
                    if usage is not None:
                        self._record_inference_usage(model, usage)
                    return
                if "usage" in event:
                    usage = event["usage"]
                yield event
            if not completed:
                raise NugenIntegrationError("Nugen streaming response ended before the documented [DONE] marker")
        except (TimeoutError, socket.timeout) as exc:
            raise NugenIntegrationError("Nugen inference stream timed out", error_category="timeout") from exc
        except URLError as exc:
            category = _network_error_category(exc.reason)
            raise NugenIntegrationError(
                f"Nugen inference stream failed ({category})", error_category=category,
                exception_type=type(exc).__name__, reason_type=type(exc.reason).__name__,
            ) from exc
        except ssl.SSLError as exc:
            category = _network_error_category(exc)
            raise NugenIntegrationError(
                f"Nugen inference stream failed ({category})", error_category=category,
                exception_type=type(exc).__name__,
            ) from exc
        except OSError as exc:
            category = _network_error_category(exc)
            raise NugenIntegrationError(
                f"Nugen inference stream failed ({category})", error_category=category,
                exception_type=type(exc).__name__,
            ) from exc
        finally:
            close = getattr(response, "close", None)
            if callable(close):
                close()

    def _request_inference_stream(self, payload: dict[str, Any]) -> Iterator[dict[str, Any]]:
        route = INFERENCE_ROUTE
        started = time.monotonic()
        token = self._get_api_key()
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
        }
        if self._http is not None:
            try:
                response = self._http.request(
                    "POST", "https://api.nugen.in" + route, headers=headers,
                    json=payload, timeout=30, stream=True,
                )
            except HTTPError as exc:
                category = {401: "authentication_rejected", 403: "access_forbidden"}.get(exc.code, "http_error")
                raise NugenIntegrationError(
                    f"Nugen request failed (POST {route}; HTTP {exc.code})",
                    status_code=exc.code, error_category=category,
                ) from exc
            except TimeoutError as exc:
                raise NugenIntegrationError(
                    f"Nugen request failed (POST {route}; timeout)", error_category="timeout",
                ) from exc
            except URLError as exc:
                category = _network_error_category(exc.reason)
                raise NugenIntegrationError(
                    f"Nugen request failed (POST {route}; {category})",
                    error_category=category, exception_type=type(exc).__name__,
                    reason_type=type(exc.reason).__name__,
                ) from exc
            status = getattr(response, "status_code", None)
            if isinstance(status, int) and not 200 <= status < 300:
                close = getattr(response, "close", None)
                if callable(close):
                    close()
                category = {401: "authentication_rejected", 403: "access_forbidden"}.get(status, "http_error")
                raise NugenIntegrationError(
                    f"Nugen request failed (POST {route}; HTTP {status})",
                    status_code=status, error_category=category,
                )
            if hasattr(response, "raise_for_status"):
                response.raise_for_status()
            return self._iter_inference_stream(response, payload["model"])
        request = Request(
            "https://api.nugen.in" + route,
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers=headers,
        )
        try:
            response = urlopen(request, timeout=30)
        except HTTPError as exc:
            category = {401: "authentication_rejected", 403: "access_forbidden"}.get(exc.code, "http_error")
            raise NugenIntegrationError(
                f"Nugen request failed (POST {route}; HTTP {exc.code})",
                status_code=exc.code, error_category=category,
                exception_type=type(exc).__name__, elapsed_seconds=time.monotonic() - started,
            ) from exc
        except URLError as exc:
            reason = exc.reason
            category = _network_error_category(reason)
            raise NugenIntegrationError(
                f"Nugen request failed (POST {route}; {category})",
                error_category=category, exception_type=type(exc).__name__,
                reason_type=type(reason).__name__, elapsed_seconds=time.monotonic() - started,
            ) from exc
        except TimeoutError as exc:
            raise NugenIntegrationError(
                f"Nugen request failed (POST {route}; timeout)",
                error_category="timeout", exception_type=type(exc).__name__,
                elapsed_seconds=time.monotonic() - started,
            ) from exc
        return self._iter_inference_stream(response, payload["model"])

    def list_base_models(self, *, dry_run: bool = True) -> Any:
        if dry_run: return {"method":"GET", "route":"/api/v3/models/base", "dry_run":True}
        response = self._request_json("GET", "/api/v3/models/base")
        if not isinstance(response, dict) or not isinstance(response.get("models"), list):
            raise NugenIntegrationError("Base model listing response omitted the documented models array")
        return response

    def list_aligned_models(self, *, limit: int = 100, offset: int = 0, dry_run: bool = True) -> Any:
        if not 1 <= limit <= 100 or offset < 0:
            raise ValueError("limit must be 1-100 and offset must be non-negative")
        route = f"/api/v3/models/aligned?limit={limit}&offset={offset}"
        if dry_run:
            return {"method": "GET", "route": route, "dry_run": True}
        response = self._request_json("GET", route)
        if not isinstance(response, dict) or not isinstance(response.get("domain_aligned_models"), list):
            raise NugenIntegrationError("Aligned model listing response omitted the documented domain_aligned_models array")
        return response

    def create_alignment(self, *, alignment_name: str, base_model_id: str, document_ids: list[str],
                         workflow_id: str | None = None, benchmark_id: str | None = None,
                         description: str | None = None, dry_run: bool = True, approved: bool = False) -> Any:
        if not alignment_name or not base_model_id or not document_ids:
            raise ValueError("alignment_name, base_model_id and non-empty document_ids are required")
        payload = {"alignment_name":alignment_name, "base_model_id":base_model_id, "document_ids":document_ids}
        if workflow_id is not None: payload["workflow_id"] = workflow_id
        if benchmark_id is not None: payload["benchmark_id"] = benchmark_id
        if description is not None: payload["description"] = description
        if dry_run: return {"method":"POST", "route":"/api/v3/alignment-projects/create", "json":payload, "dry_run":True}
        if not approved:
            raise NugenIntegrationError("Alignment creation is a paid operation; explicit approved=True is required after cost review")
        return parse_alignment_create_response(self._request_json("POST", "/api/v3/alignment-projects/create", payload))

    def get_alignment_status(self, alignment_id: str, *, dry_run: bool = True) -> Any:
        if not alignment_id: raise ValueError("alignment_id is required")
        route=f"/api/v3/alignment-projects/{alignment_id}"
        if dry_run: return {"method":"GET", "route":route, "dry_run":True}
        response=self._request_json("GET", route)
        if not isinstance(response,dict):
            raise NugenIntegrationError("Alignment detail response was not a JSON object")
        status=response.get("status")
        if status not in RESOURCE_STATUSES:
            raise NugenIntegrationError("Alignment response contained an unknown status")
        fields=("alignment_id","alignment_name","base_model_id","status","queue_position","stop_requested_at",
                "early_deployable","created_at","completed_at","updated_at","eta_seconds","document_ids",
                "document_count","creator","performance_metrics","progress","estimated_completion","error",
                "evaluation_id","model_id","gpu_training_completed","is_adapter_available")
        missing={"alignment_id","alignment_name","base_model_id","status","created_at","document_ids","document_count","creator"}-response.keys()
        if missing: raise NugenIntegrationError("Alignment detail response omitted required documented fields")
        if (not all(isinstance(response[k],str) for k in ("alignment_id","alignment_name","base_model_id","creator"))
                or not isinstance(response["document_ids"],list) or not all(isinstance(x,str) for x in response["document_ids"])
                or not isinstance(response["document_count"],int) or isinstance(response["document_count"],bool)
                or not isinstance(response["created_at"],(str,type(None)))):
            raise NugenIntegrationError("Alignment detail response had invalid documented field types")
        if "progress" in response:
            progress=response["progress"]
            if progress is not None and (not isinstance(progress,int) or not 0 <= progress <= 100):
                raise NugenIntegrationError("Alignment detail response had invalid progress")
        if "queue_position" in response and response["queue_position"] is not None and (not isinstance(response["queue_position"],int) or isinstance(response["queue_position"],bool)):
            raise NugenIntegrationError("Alignment detail response had invalid queue_position")
        if "early_deployable" in response and not isinstance(response["early_deployable"],bool):
            raise NugenIntegrationError("Alignment detail response had invalid early_deployable")
        if "is_adapter_available" in response and response["is_adapter_available"] is not None and not isinstance(response["is_adapter_available"],bool):
            raise NugenIntegrationError("Alignment detail response had invalid is_adapter_available")
        return {key:response[key] for key in fields if key in response}

    def poll_alignment_status(self, alignment_id: str, *, timeout_seconds: int = 3600, poll_seconds: int = 15,
                              dry_run: bool = True, approved: bool = False, sleep: Callable[[float], None] = time.sleep) -> dict[str, Any]:
        if dry_run: return {"alignment_id":alignment_id, "dry_run":True, "network_requests":0}
        if not approved: raise NugenIntegrationError("Live alignment polling requires explicit approved=True")
        if timeout_seconds <= 0 or poll_seconds <= 0: raise ValueError("timeout_seconds and poll_seconds must be positive")
        deadline=time.monotonic()+timeout_seconds
        while time.monotonic() < deadline:
            result=self.get_alignment_status(alignment_id,dry_run=False)
            # The status field is the documented lifecycle enum; other response fields
            # are passed through when present.
            state=result.get("status") if isinstance(result,dict) else None
            if state in {"READY","FAILED","STOPPED"}: return result
            sleep(poll_seconds)
        raise TimeoutError(f"Timed out waiting for alignment {alignment_id}")

    def _request_multipart(self, route: str, *, files: list[Path], fields: dict[str, list[str]],
                           request_metadata: dict[str, Any]) -> Any:
        boundary = "----NugenBoundary" + uuid.uuid4().hex
        parts: list[bytes] = []
        for field, values in fields.items():
            for value in values:
                parts.extend([
                    f"--{boundary}\r\n".encode(),
                    f'Content-Disposition: form-data; name="{field}"\r\n\r\n'.encode(),
                    value.encode("utf-8"),
                    b"\r\n",
                ])
        for path in files:
            mime_type = "application/json" if path.suffix.lower() in {".json", ".jsonl"} else "text/plain"
            filename = path.name.replace('"', "_")
            parts.extend([
                f"--{boundary}\r\n".encode(),
                f'Content-Disposition: form-data; name="files"; filename="{filename}"\r\n'.encode(),
                f"Content-Type: {mime_type}\r\n\r\n".encode(),
                path.read_bytes(),
                b"\r\n",
            ])
        parts.append(f"--{boundary}--\r\n".encode())
        body = b"".join(parts)
        started = time.monotonic()
        headers = {
            "Authorization": f"Bearer {self._get_api_key()}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "User-Agent": USER_AGENT,
        }
        req = Request("https://api.nugen.in" + route, data=body, method="POST", headers=headers)
        try:
            with urlopen(req, timeout=60) as response:
                raw_response = response.read()
                status = getattr(response, "status", None)
                if status is None and callable(getattr(response, "getcode", None)):
                    status = response.getcode()
                try:
                    response_body = json.loads(raw_response.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    self._record_transaction(method="POST", route=route, request=request_metadata,
                                             status=status, headers=getattr(response, "headers", {}),
                                             response=raw_response.decode("utf-8", errors="replace"),
                                             started=started, error="invalid_json")
                    raise NugenIntegrationError("Nugen returned a malformed JSON upload response",
                                                status_code=status, error_category="invalid_response") from exc
                self._record_transaction(method="POST", route=route, request=request_metadata,
                                         status=status,
                                         headers=getattr(response, "headers", {}),
                                         response=response_body, started=started)
                return response_body
        except HTTPError as exc:
            self._record_transaction(method="POST", route=route, request=request_metadata, status=exc.code,
                                     headers=exc.headers, response=exc.read().decode("utf-8", errors="replace"),
                                     started=started, error="http_error")
            category = {401: "authentication_rejected", 403: "access_forbidden"}.get(exc.code, "http_error")
            raise NugenIntegrationError(
                f"Nugen request failed (POST {route}; HTTP {exc.code})",
                status_code=exc.code, error_category=category, elapsed_seconds=time.monotonic() - started,
            ) from exc
        except (URLError, TimeoutError) as exc:
            reason = exc.reason if isinstance(exc, URLError) else exc
            category = _network_error_category(reason)
            self._record_transaction(method="POST", route=route, request=request_metadata, status=None,
                                     headers={}, response=None, started=started, error=category)
            raise NugenIntegrationError(
                f"Nugen request failed (POST {route}; {category})",
                error_category=category, exception_type=type(exc).__name__,
                reason_type=type(reason).__name__, elapsed_seconds=time.monotonic() - started,
            ) from exc

    def upload_knowledge(self, paths: list[str | Path], *, categories: list[str] | None = None,
                         names: list[str] | None = None, dry_run: bool = True,
                         approved: bool = False) -> dict[str, Any]:
        files = [Path(p) for p in paths]
        if not files:
            raise ValueError("At least one knowledge file is required")
        for path in files:
            if path.suffix.lower() not in {".md", ".txt", ".json", ".jsonl", ".csv"}:
                raise ValueError(f"Unsupported documented knowledge upload type: {path.suffix}")
            if path.stat().st_size > 100 * 1024 * 1024:
                raise ValueError(f"File exceeds the documented 100 MB per-file limit: {path.name}")
        if categories is not None and len(categories) != len(files):
            raise ValueError("categories must contain one entry per file")
        if names is not None and len(names) != len(files):
            raise ValueError("names must contain one entry per file")
        plan = {"operation": "knowledge_upload", "files": [p.name for p in files],
                "bytes": sum(p.stat().st_size for p in files), "dry_run": dry_run}
        if dry_run:
            return plan
        if not approved: raise NugenIntegrationError("Knowledge upload requires explicit approved=True after review")
        metadata = {
            "files": [{"name": p.name, "bytes": p.stat().st_size,
                       "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in files],
            "categories": categories or [],
            "names": names or [],
        }
        fields: dict[str, list[str]] = {}
        if categories is not None: fields["categories"] = categories
        if names is not None: fields["names"] = names
        response = self._request_multipart("/api/v3/knowledge/upload", files=files, fields=fields,
                                            request_metadata=metadata)
        if not isinstance(response, dict) or not isinstance(response.get("document_ids"), list):
            raise NugenIntegrationError("Knowledge upload response omitted documented document_ids")
        return response

    def wait_knowledge_ready(self, document_id: str, *, timeout_seconds: int = 1800, poll_seconds: int = 10,
                             dry_run: bool = True, approved: bool = False, sleep: Callable[[float], None] = time.sleep) -> str:
        if dry_run:
            return "DRY_RUN"
        if not approved: raise NugenIntegrationError("Live knowledge polling requires explicit approved=True")
        if timeout_seconds <= 0 or poll_seconds <= 0: raise ValueError("timeout_seconds and poll_seconds must be positive")
        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            response = self.get_knowledge_status(document_id, dry_run=False)
            status = response["status"]
            if status == "READY":
                return status
            if status == "FAILED":
                raise NugenIntegrationError(f"Knowledge processing failed for document {document_id}")
            sleep(poll_seconds)
        raise TimeoutError(f"Timed out waiting for knowledge document {document_id}")

    def list_knowledge(self, *, limit: int = 100, offset: int = 0, dry_run: bool = True) -> Any:
        if not 1 <= limit <= 100 or offset < 0:
            raise ValueError("limit must be 1-100 and offset must be non-negative")
        route = f"/api/v3/knowledge/list?limit={limit}&offset={offset}"
        if dry_run:
            return {"method": "GET", "route": route, "dry_run": True}
        response = self._request_json("GET", route)
        if not isinstance(response, dict) or not isinstance(response.get("knowledge"), list):
            raise NugenIntegrationError("Knowledge listing response omitted the documented knowledge array")
        return response

    def get_knowledge_status(self, document_id: str, *, dry_run: bool = True) -> Any:
        if not document_id:
            raise ValueError("document_id is required")
        route = f"/api/v3/knowledge/{document_id}/status"
        if dry_run:
            return {"method": "GET", "route": route, "dry_run": True}
        response = self._request_json("GET", route)
        if not isinstance(response, dict) or response.get("status") not in {"QUEUED", "PROCESSING", "READY", "FAILED"}:
            raise NugenIntegrationError("Knowledge status response contained an unknown or missing status")
        return response

    def get_knowledge(self, document_id: str, *, dry_run: bool = True) -> Any:
        if not document_id:
            raise ValueError("document_id is required")
        route = f"/api/v3/knowledge/{document_id}"
        if dry_run:
            return {"method": "GET", "route": route, "dry_run": True}
        response = self._request_json("GET", route)
        if not isinstance(response, dict):
            raise NugenIntegrationError("Knowledge detail response was not a JSON object")
        return response

    def start_auto_align(self, alignment_id: str, *, target_score: float,
                         max_compute_hours: float | None = None, benchmark_id: str | None = None,
                         config: dict[str, Any] | None = None, dry_run: bool = True,
                         approved: bool = False) -> Any:
        if not alignment_id or not 0 <= target_score <= 99:
            raise ValueError("alignment_id is required and target_score must be between 0 and 99")
        if max_compute_hours is not None and max_compute_hours <= 0:
            raise ValueError("max_compute_hours must be positive")
        payload: dict[str, Any] = {"target_score": target_score}
        if max_compute_hours is not None:
            payload["max_compute_hours"] = max_compute_hours
        if benchmark_id is not None:
            payload["benchmark_id"] = benchmark_id
        if config is not None:
            payload["config"] = config
        route = f"/api/v3/alignment-projects/{alignment_id}/auto-align"
        if dry_run:
            return {"method": "POST", "route": route, "json": payload, "dry_run": True}
        if not approved:
            raise NugenIntegrationError("Auto-alignment requires explicit approved=True")
        response = self._request_json("POST", route, payload)
        if not isinstance(response, dict) or not isinstance(response.get("auto_align_id"), str):
            raise NugenIntegrationError("Auto-align response omitted required auto_align_id")
        return response

    def deploy_model(self, model_id: str, *, dry_run: bool = True, approved: bool = False) -> Any:
        if not model_id:
            raise ValueError("model_id is required")
        route = f"/api/v3/models/{model_id}/deployment"
        if dry_run:
            return {"method": "POST", "route": route, "dry_run": True}
        if not approved:
            raise NugenIntegrationError("Model deployment requires explicit approved=True")
        response = self._request_json("POST", route)
        if not isinstance(response, dict) or response.get("model_id") != model_id:
            raise NugenIntegrationError("Deployment response omitted or changed the requested model_id")
        return response

    def get_model(self, model_id: str, *, dry_run: bool = True) -> Any:
        if not model_id:
            raise ValueError("model_id is required")
        route = f"/api/v3/models/{model_id}"
        if dry_run:
            return {"method": "GET", "route": route, "dry_run": True}
        response = self._request_json("GET", route)
        if not isinstance(response, dict) or response.get("model_id") != model_id:
            raise NugenIntegrationError("Model response omitted or changed the requested model_id")
        return response

    def get_deployment_status(self, model_id: str, *, dry_run: bool = True) -> Any:
        if not model_id:
            raise ValueError("model_id is required")
        route = f"/api/v3/models/{model_id}/deployment/status"
        if dry_run:
            return {"method": "GET", "route": route, "dry_run": True}
        response = self._request_json("GET", route)
        if not isinstance(response, dict):
            raise NugenIntegrationError("Deployment status response was not a JSON object")
        return response

    def unverified(self, operation: str) -> None:
        raise OperationUnverifiedError(f"{operation} is blocked until its official SDK/OpenAPI method and schema are inspected")

    def create_benchmark(self, *, document_ids: list[str], n_samples: int,
                         benchmark_name: str | None = None, dry_run: bool = True,
                         approved: bool = False) -> Any:
        if not document_ids or not all(isinstance(item, str) and item for item in document_ids):
            raise ValueError("document_ids must contain non-empty strings")
        if n_samples <= 0:
            raise ValueError("n_samples must be positive")
        payload: dict[str, Any] = {"document_ids": document_ids, "n_samples": n_samples}
        if benchmark_name:
            payload["benchmark_name"] = benchmark_name
        route = "/api/v3/benchmarks/create"
        if dry_run:
            return {"method": "POST", "route": route, "json": payload, "dry_run": True}
        if not approved:
            raise NugenIntegrationError("Benchmark generation requires explicit approved=True")
        response = self._request_json("POST", route, payload)
        if not isinstance(response, dict) or not isinstance(response.get("benchmark_id"), str):
            raise NugenIntegrationError("Benchmark creation response omitted required benchmark_id")
        return response

    def create_evaluation(self, *, model_id: str, benchmark_id: str,
                          baseline_model_id: str | None = None,
                          custom_metrics: dict[str, Any] | None = None,
                          evaluation_name: str | None = None, dry_run: bool = True,
                          approved: bool = False) -> Any:
        if not model_id or not benchmark_id:
            raise ValueError("model_id and benchmark_id are required")
        payload: dict[str, Any] = {"model_id": model_id, "benchmark_id": benchmark_id}
        if baseline_model_id:
            payload["baseline_model_id"] = baseline_model_id
        if custom_metrics is not None:
            payload["custom_metrics"] = custom_metrics
        if evaluation_name:
            payload["evaluation_name"] = evaluation_name
        route = "/api/v3/evaluations/create"
        if dry_run:
            return {"method": "POST", "route": route, "json": payload, "dry_run": True}
        if not approved:
            raise NugenIntegrationError("Model evaluation requires explicit approved=True")
        response = self._request_json("POST", route, payload)
        if not isinstance(response, dict) or not isinstance(response.get("evaluation_id"), str):
            raise NugenIntegrationError("Evaluation creation response omitted required evaluation_id")
        return response

    def get_evaluation(self, evaluation_id: str, *, results: bool = False, dry_run: bool = True) -> Any:
        if not evaluation_id:
            raise ValueError("evaluation_id is required")
        suffix = "/results" if results else ""
        route = f"/api/v3/evaluations/{evaluation_id}{suffix}"
        if dry_run:
            return {"method": "GET", "route": route, "dry_run": True}
        response = self._request_json("GET", route)
        if not isinstance(response, dict) or response.get("evaluation_id") != evaluation_id:
            raise NugenIntegrationError("Evaluation response omitted or changed the requested evaluation_id")
        return response

    def embed(self, *, model: str, input: str | list[str], dimensions: int | None = None,
              dry_run: bool = True, approved: bool = False,
              transaction_context: dict[str, Any] | None = None) -> Any:
        if not model or (not isinstance(input, str) and not isinstance(input, list)):
            raise ValueError("model and string/list input are required")
        texts = [input] if isinstance(input, str) else input
        if not texts or any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("embedding input must contain non-empty text")
        payload: dict[str, Any] = {"model": model, "input": input}
        if dimensions is not None:
            if dimensions <= 0:
                raise ValueError("dimensions must be positive")
            payload["dimensions"] = dimensions
        route = "/api/v3/inference/embeddings"
        if dry_run:
            return {"method": "POST", "route": route, "json": payload, "dry_run": True}
        if not approved:
            raise NugenIntegrationError("Embedding generation requires explicit approved=True")
        return self._request_json("POST", route, payload, transaction_context=transaction_context)

    def rerank(self, *, model: str, query: str, documents: list[str | dict[str, Any]],
               method: str | None = None, top_n: int | None = None, dry_run: bool = True,
               approved: bool = False, transaction_context: dict[str, Any] | None = None) -> Any:
        if not model or not query.strip() or not documents:
            raise ValueError("model, query, and non-empty documents are required")
        payload: dict[str, Any] = {"model": model, "query": query, "documents": documents}
        if method is not None:
            payload["method"] = method
        if top_n is not None:
            if top_n <= 0:
                raise ValueError("top_n must be positive")
            payload["top_n"] = top_n
        route = "/api/v3/inference/reranker"
        if dry_run:
            return {"method": "POST", "route": route, "json": payload, "dry_run": True}
        if not approved:
            raise NugenIntegrationError("Reranking requires explicit approved=True")
        return self._request_json("POST", route, payload, transaction_context=transaction_context)

    def infer(self, *, model: str, messages: list[dict[str, str]], max_tokens: int = 200,
              prompt_truncate_len: int | None = None, temperature: float = 1,
              stream: bool = False, dry_run: bool = True, approved: bool = False,
              transaction_context: dict[str, Any] | None = None) -> Any:
        """Call the documented chat completions endpoint; live calls require approval."""
        if not model or not isinstance(messages,list) or not messages:
            raise ValueError("model and non-empty messages are required")
        for message in messages:
            if not isinstance(message,dict) or not {"role","content"}.issubset(message):
                raise ValueError("Each message requires role and content")
            if set(message)-{"role","content","name"}:
                raise ValueError("Unsupported message field")
        payload={"model":model,"messages":messages,"max_tokens":max_tokens,"temperature":temperature,"stream":stream}
        if prompt_truncate_len is not None: payload["prompt_truncate_len"]=prompt_truncate_len
        route=INFERENCE_ROUTE
        if dry_run: return {"method":"POST","url":"https://api.nugen.in"+route,"json":payload,"dry_run":True}
        if not approved: raise NugenIntegrationError("Inference requires explicit approval after request and cost review")
        if stream:
            return self._request_inference_stream(payload)
        response = self._request_json("POST", route, payload, transaction_context=transaction_context,
                                      timeout_seconds=90)
        return response
