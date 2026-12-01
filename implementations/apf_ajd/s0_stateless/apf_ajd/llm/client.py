"""Native Ollama chat client with explicit context and reasoning settings."""

from __future__ import annotations

import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from datetime import datetime, timezone
from typing import Any


class LocalLLMClient:
    def __init__(
        self,
        model: str,
        reasoning_effort: str,
        context_length: int,
        *,
        base_url: str = "http://localhost:11434",
        temperature: float = 0.0,
        timeout_seconds: int = 300,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.reasoning_effort = reasoning_effort.lower()
        self.context_length = int(context_length)
        self.temperature = float(temperature)
        self.timeout_seconds = int(timeout_seconds)
        if self.reasoning_effort not in {"none", "low", "medium", "high"}:
            raise ValueError("reasoning_effort must be none, low, medium, or high")
        if self.context_length < 1024:
            raise ValueError("context_length must be at least 1024 tokens")
        self.calls = 0
        self.last_call: dict[str, Any] = {}

    def complete(self, request: dict[str, Any], response_schema: dict[str, Any] | None = None) -> dict[str, Any]:
        self.calls += 1
        self.last_call = {
            "call_number": self.calls,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "base_url": self.base_url,
            "endpoint": f"{self.base_url}/api/chat",
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            "context_length": self.context_length,
            "temperature": self.temperature,
            "structured_output": response_schema is not None,
            "status": "running",
        }
        try:
            messages = [
                {"role": "system", "content": "Return exactly one JSON object that conforms to the requested output schema."},
                {"role": "user", "content": json.dumps(request, ensure_ascii=False)},
            ]
            payload: dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "stream": False,
                "think": False if self.reasoning_effort == "none" else self.reasoning_effort,
                "options": {"temperature": self.temperature, "num_ctx": self.context_length},
            }
            if response_schema is not None:
                payload["format"] = {
                    key: value for key, value in response_schema.items()
                    if key not in {"$schema", "$id", "title"}
                }
                messages[0]["content"] += " Output JSON Schema: " + json.dumps(response_schema, ensure_ascii=False)
            request_data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            http_request = Request(
                f"{self.base_url}/api/chat",
                data=request_data,
                headers={"Content-Type": "application/json", "Accept": "application/json"},
                method="POST",
            )
            with urlopen(http_request, timeout=self.timeout_seconds) as http_response:
                response_data = json.loads(http_response.read().decode("utf-8"))
        except HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            self.last_call.update({"status": "transport_error", "error_type": type(exc).__name__, "error": f"HTTP {exc.code}: {body}", "finished_at": datetime.now(timezone.utc).isoformat()})
            raise RuntimeError(f"Ollama returned HTTP {exc.code}: {body}") from exc
        except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            self.last_call.update({"status": "transport_error", "error_type": type(exc).__name__, "error": str(exc), "finished_at": datetime.now(timezone.utc).isoformat()})
            raise RuntimeError(f"Ollama request failed: {exc}") from exc
        except Exception as exc:
            self.last_call.update({"status": "transport_error", "error_type": type(exc).__name__, "error": str(exc), "finished_at": datetime.now(timezone.utc).isoformat()})
            raise
        message = response_data.get("message") or {}
        content = message.get("content") or ""
        self.last_call["ollama_response"] = {
            "model": response_data.get("model"),
            "prompt_eval_count": response_data.get("prompt_eval_count"),
            "eval_count": response_data.get("eval_count"),
            "done": response_data.get("done"),
        }
        self.last_call.update({"status": "response_received", "raw_response": content, "finished_at": datetime.now(timezone.utc).isoformat()})
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as exc:
            self.last_call.update({"status": "invalid_json", "error_type": type(exc).__name__, "error": str(exc)})
            raise ValueError(f"LLM response was not valid JSON: {content[:500]}") from exc
        if not isinstance(parsed, dict):
            self.last_call.update({"status": "invalid_type", "error_type": "ValueError", "error": "LLM response must be a JSON object"})
            raise ValueError("LLM response must be a JSON object")
        self.last_call["status"] = "parsed_json"
        return parsed
