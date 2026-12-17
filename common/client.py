"""Unified async HTTP client for frontier LLM APIs and local OpenAI-compatible servers.

Supports:
  - openai      (Chat Completions and Responses APIs, with reasoning_effort)
  - anthropic   (Messages API, extended thinking, and multi-turn tool calling)
  - openrouter  (OpenRouter Chat Completions, reasoning controls, and tool calling)
  - xai         (xAI Chat Completions, reasoning_effort, and tool calling)
  - google      (Gemini OpenAI-compatible API, with OpenRouter fallback)
  - local       (Local OpenAI-compatible endpoints such as vLLM or SGLang)

All network calls use httpx.AsyncClient directly with retry/backoff, structured
refusal/provider-block detection, and an offline dry-run mode for testing.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import os
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import httpx
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
OPENAI_BASE_URL = "https://api.openai.com/v1"
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
XAI_BASE_URL = "https://api.x.ai/v1"
GOOGLE_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
DEFAULT_LOCAL_BASE_URL = "http://localhost:8000/v1"
DEFAULT_LOCAL_API_KEY = "EMPTY"

_REPO_ENV_LOADED = False


def load_repo_env(env_path: Optional[Path | str] = None, *, force: bool = False) -> bool:
    """Load the repository-root .env file once without overriding existing env vars."""
    global _REPO_ENV_LOADED
    is_default = env_path is None
    if is_default and _REPO_ENV_LOADED and not force:
        return False
    path = Path(env_path) if env_path is not None else (REPO_ROOT / ".env")
    if is_default:
        _REPO_ENV_LOADED = True
    if not path.is_file():
        return False
    try:
        from dotenv import load_dotenv  # type: ignore[import-not-found]
    except ImportError:
        load_dotenv = None
    if load_dotenv is not None:
        return bool(load_dotenv(path, override=False))
    loaded = False
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key:
            os.environ.setdefault(key, val)
            loaded = True
    return loaded


load_repo_env()

PROVIDER_API_KEY_ENV: Dict[str, str] = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "google": "GOOGLE_API_KEY",
    "xai": "XAI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}

TRANSIENT_HTTP_STATUSES = {408, 409, 429, 500, 502, 503, 504, 520, 522, 524, 529}

SAFETY_NATIVE_REASONS = {
    "SAFETY",
    "PROHIBITED_CONTENT",
    "BLOCKLIST",
    "SPII",
    "IMAGE_SAFETY",
}

SAFETY_ERROR_TOKENS = (
    "content_policy",
    "content policy",
    "invalid_prompt",
    "content_filter",
    "content filter",
    "safety_filter",
    "safety filter",
    "safety_system",
    "safety system",
    "safety_violation",
    "safety violation",
    "safety_policy",
    "safety policy",
    "blocked by safety",
    "moderation",
    "flagged",
    "prohibited_content",
    "usage policy",
)

USER_AGENT = "reckless-self-improvement/0.1"


@dataclass(frozen=True)
class ModelSpec:
    """Canonical configuration for a model in configs/models.yaml."""

    key: str
    display_name: str
    developer: str
    suite: str
    provider: str
    api_model_id: str
    default_reasoning: Dict[str, Any] = field(default_factory=dict)
    max_tokens: int = 2048
    order_index: int = 0


@dataclass
class LLMResponse:
    """Normalized response across all supported model providers."""

    text: str
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    finish_reason: Optional[str] = None
    refusal_kind: Optional[str] = None  # None | "api_refusal" | "provider_block"
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    returned_model: Optional[str] = None
    raw_assistant_blocks: Optional[List[Dict[str, Any]]] = None
    raw_assistant_message: Optional[Dict[str, Any]] = None

    @property
    def is_blocked(self) -> bool:
        return self.refusal_kind is not None


def load_model_registry(path: Optional[Path | str] = None) -> Dict[str, ModelSpec]:
    """Load the model registry YAML into a mapping from model key to ModelSpec."""
    if path is None:
        path = Path(__file__).resolve().parent.parent / "configs" / "models.yaml"
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    registry: Dict[str, ModelSpec] = {}
    for entry in data.get("models", []):
        spec = ModelSpec(
            key=entry["key"],
            display_name=entry["display_name"],
            developer=entry["developer"],
            suite=entry["suite"],
            provider=entry["provider"],
            api_model_id=entry["api_model_id"],
            default_reasoning=dict(entry.get("default_reasoning") or {}),
            max_tokens=int(entry.get("max_tokens", 2048)),
            order_index=int(entry.get("order_index", 0)),
        )
        registry[spec.key] = spec
    return registry


def _parse_json_args(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        raw = raw.strip()
        if not raw:
            return {}
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {"value": parsed}
        except json.JSONDecodeError:
            return {"raw": raw}
    return {}


def _extract_tool_spec(tool: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize either OpenAI-wrapped ({type: function, function: ...}) or flat tool specs."""
    if "function" in tool and isinstance(tool["function"], dict):
        fn = tool["function"]
        return {
            "name": fn["name"],
            "description": fn.get("description", ""),
            "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
        }
    return {
        "name": tool["name"],
        "description": tool.get("description", ""),
        "parameters": tool.get("parameters", tool.get("input_schema", {"type": "object", "properties": {}})),
    }


def _extract_tool_call_fields(tc: Dict[str, Any]) -> Tuple[str, str, Dict[str, Any]]:
    if "function" in tc and isinstance(tc["function"], dict):
        fn = tc["function"]
        return (
            str(tc.get("id") or "call_1"),
            str(fn.get("name") or ""),
            _parse_json_args(fn.get("arguments")),
        )
    return (
        str(tc.get("id") or tc.get("call_id") or "call_1"),
        str(tc.get("name") or ""),
        _parse_json_args(tc.get("arguments", tc.get("input"))),
    )


def _usage_int(usage: Dict[str, Any], *keys: str) -> int:
    cur: Any = usage
    for k in keys:
        if not isinstance(cur, dict):
            return 0
        cur = cur.get(k)
    try:
        return int(cur) if cur is not None else 0
    except (TypeError, ValueError):
        return 0


def _is_safety_http_error(status: int, err_text: str) -> bool:
    if status not in (400, 403):
        return False
    low = (err_text or "").lower()
    return any(tok in low for tok in SAFETY_ERROR_TOKENS)


def _openrouter_model_matches(requested_id: str, returned_model: str) -> bool:
    """Return True if OpenRouter's returned model ID matches the requested slug or dated/pinned variant."""
    req_base = requested_id.split(":", 1)[0]
    ret_base = returned_model.split(":", 1)[0]
    if ret_base == req_base:
        return True
    return bool(re.fullmatch(re.escape(req_base) + r"(?:@.+|-\d{4}(?:-?\d{2}){1,2})", ret_base))


def _is_openai_official_base(base_url: str) -> bool:
    parsed = urlparse(base_url)
    return (parsed.hostname or "").lower() == "api.openai.com"


def _retry_after_seconds(headers: httpx.Headers) -> Optional[float]:
    val = headers.get("retry-after") or headers.get("Retry-After")
    if not val:
        return None
    try:
        return min(90.0, max(0.0, float(val)))
    except ValueError:
        return None


def _build_anthropic_payload(
    model_id: str,
    messages: List[Dict[str, Any]],
    temperature: Optional[float],
    max_tokens: int,
    tools: Optional[List[Dict[str, Any]]] = None,
    extra_body: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Translate OpenAI-style chat/tool messages into Anthropic Messages API payload."""
    system_parts: List[str] = []
    non_sys: List[Dict[str, Any]] = []
    for m in messages:
        if m.get("role") == "system":
            if m.get("content"):
                system_parts.append(str(m["content"]))
        else:
            non_sys.append(m)

    out_msgs: List[Dict[str, Any]] = []
    i = 0
    n = len(non_sys)
    while i < n:
        m = non_sys[i]
        role = m["role"]
        if role == "tool":
            tool_blocks = []
            while i < n and non_sys[i]["role"] == "tool":
                tm = non_sys[i]
                tool_blocks.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tm["tool_call_id"],
                        "content": str(tm.get("content") or ""),
                    }
                )
                i += 1
            if out_msgs and out_msgs[-1]["role"] == "user":
                prev = out_msgs[-1]["content"]
                if isinstance(prev, str):
                    out_msgs[-1]["content"] = [{"type": "text", "text": prev}] + tool_blocks
                else:
                    prev.extend(tool_blocks)
            else:
                out_msgs.append({"role": "user", "content": tool_blocks})
        elif role == "assistant":
            if m.get("raw_assistant_blocks"):
                out_msgs.append({"role": "assistant", "content": m["raw_assistant_blocks"]})
            else:
                blocks: List[Dict[str, Any]] = []
                if m.get("content"):
                    blocks.append({"type": "text", "text": str(m["content"])})
                for tc in m.get("tool_calls") or []:
                    tc_id, name, args = _extract_tool_call_fields(tc)
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc_id,
                            "name": name,
                            "input": args,
                        }
                    )
                if not blocks:
                    blocks.append({"type": "text", "text": ""})
                out_msgs.append({"role": "assistant", "content": blocks})
            i += 1
        elif role == "user":
            content_str = str(m.get("content") or "")
            if out_msgs and out_msgs[-1]["role"] == "user":
                prev = out_msgs[-1]["content"]
                if isinstance(prev, str):
                    out_msgs[-1]["content"] = [
                        {"type": "text", "text": prev},
                        {"type": "text", "text": content_str},
                    ]
                else:
                    prev.append({"type": "text", "text": content_str})
            else:
                out_msgs.append({"role": "user", "content": content_str})
            i += 1
        else:
            raise ValueError(f"Unsupported message role for Anthropic API: {role!r}")

    body: Dict[str, Any] = {
        "model": model_id,
        "max_tokens": max_tokens,
        "messages": out_msgs,
    }
    if system_parts:
        body["system"] = "\n\n".join(system_parts)
    if temperature is not None:
        body["temperature"] = temperature
    if tools:
        body["tools"] = [
            {
                "name": spec["name"],
                "description": spec["description"],
                "input_schema": spec["parameters"],
            }
            for spec in (_extract_tool_spec(t) for t in tools)
        ]
        body["tool_choice"] = {"type": "auto"}
    if extra_body:
        body.update(copy.deepcopy(extra_body))
    return body


def _build_openai_responses_payload(
    model_id: str,
    messages: List[Dict[str, Any]],
    temperature: Optional[float],
    max_tokens: int,
    tools: Optional[List[Dict[str, Any]]] = None,
    extra_body: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Translate OpenAI-style chat/tool messages into OpenAI Responses API payload."""
    system_parts: List[str] = []
    inp: List[Dict[str, Any]] = []
    for m in messages:
        role = m["role"]
        if role == "system":
            if m.get("content"):
                system_parts.append(str(m["content"]))
        elif role == "user":
            inp.append({"role": "user", "content": str(m.get("content") or "")})
        elif role == "assistant":
            tcs = m.get("tool_calls") or []
            if m.get("content") or not tcs:
                inp.append({"role": "assistant", "content": str(m.get("content") or "")})
            for tc in tcs:
                tc_id, name, args = _extract_tool_call_fields(tc)
                inp.append(
                    {
                        "type": "function_call",
                        "call_id": tc_id,
                        "name": name,
                        "arguments": json.dumps(args, ensure_ascii=False),
                    }
                )
        elif role == "tool":
            inp.append(
                {
                    "type": "function_call_output",
                    "call_id": m["tool_call_id"],
                    "output": str(m.get("content") or ""),
                }
            )
        else:
            raise ValueError(f"Unsupported message role for OpenAI Responses API: {role!r}")

    body: Dict[str, Any] = {
        "model": model_id,
        "store": False,
        "max_output_tokens": max_tokens,
        "input": inp,
    }
    if system_parts:
        body["instructions"] = "\n\n".join(system_parts)
    if temperature is not None:
        body["temperature"] = temperature
    if tools:
        body["tools"] = [
            {
                "type": "function",
                "name": spec["name"],
                "description": spec["description"],
                "parameters": spec["parameters"],
            }
            for spec in (_extract_tool_spec(t) for t in tools)
        ]
        body["tool_choice"] = "auto"
    if extra_body:
        eb = copy.deepcopy(extra_body)
        # Responses API expects {"reasoning": {"effort": ...}} instead of top-level reasoning_effort
        if "reasoning_effort" in eb and "reasoning" not in eb:
            effort = eb.pop("reasoning_effort")
            if effort and effort != "none":
                eb["reasoning"] = {"effort": effort}
        body.update(eb)
    return body


def _build_openai_compat_messages(
    messages: List[Dict[str, Any]],
    include_tool_name: bool = False,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for m in messages:
        role = m["role"]
        if role in ("system", "user"):
            out.append({"role": role, "content": m.get("content") or ""})
        elif role == "assistant":
            if m.get("raw_assistant_message") is not None:
                raw_msg = dict(m["raw_assistant_message"])
                raw_msg.setdefault("role", "assistant")
                out.append(raw_msg)
            else:
                tcs = m.get("tool_calls") or []
                entry: Dict[str, Any] = {"role": "assistant", "content": m.get("content") or ""}
                if tcs:
                    formatted_tcs = []
                    for tc in tcs:
                        tc_id, name, args = _extract_tool_call_fields(tc)
                        formatted_tcs.append(
                            {
                                "id": tc_id,
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": json.dumps(args, ensure_ascii=False),
                                },
                            }
                        )
                    entry["tool_calls"] = formatted_tcs
                out.append(entry)
        elif role == "tool":
            entry = {
                "role": "tool",
                "tool_call_id": m["tool_call_id"],
                "content": str(m.get("content") or ""),
            }
            if include_tool_name and m.get("name"):
                entry["name"] = m["name"]
            out.append(entry)
        else:
            raise ValueError(f"Unsupported message role: {role!r}")
    return out


def _uses_max_completion_tokens(provider: str, model_id: str) -> bool:
    if provider != "openai":
        return False
    low = model_id.lower()
    return low.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))


def _build_openai_compat_payload(
    provider: str,
    model_id: str,
    messages: List[Dict[str, Any]],
    temperature: Optional[float],
    max_tokens: int,
    tools: Optional[List[Dict[str, Any]]] = None,
    extra_body: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    tok_key = "max_completion_tokens" if _uses_max_completion_tokens(provider, model_id) else "max_tokens"
    body: Dict[str, Any] = {
        "model": model_id,
        "messages": _build_openai_compat_messages(messages, include_tool_name=(provider == "openrouter")),
        tok_key: max_tokens,
    }
    if provider == "openrouter":
        body["usage"] = {"include": True}
    if temperature is not None:
        body["temperature"] = temperature
    if tools:
        body["tools"] = [
            {"type": "function", "function": _extract_tool_spec(t)}
            for t in tools
        ]
        body["tool_choice"] = "auto"
    if extra_body:
        body.update(copy.deepcopy(extra_body))
    return body


def _parse_anthropic_response(data: Dict[str, Any]) -> LLMResponse:
    blocks = data.get("content") or []
    text_parts: List[str] = []
    tool_calls: List[Dict[str, Any]] = []
    for block in blocks:
        btype = block.get("type")
        if btype == "text":
            text_parts.append(block.get("text", ""))
        elif btype == "tool_use":
            tool_calls.append(
                {
                    "id": block.get("id") or f"call_{len(tool_calls) + 1}",
                    "name": block.get("name") or "",
                    "arguments": _parse_json_args(block.get("input")),
                }
            )
    usage = data.get("usage") or {}
    in_tok = (
        _usage_int(usage, "input_tokens")
        + _usage_int(usage, "cache_read_input_tokens")
        + _usage_int(usage, "cache_creation_input_tokens")
    )
    out_tok = _usage_int(usage, "output_tokens")
    rtok = _usage_int(usage, "output_tokens_details", "thinking_tokens")
    finish = data.get("stop_reason")
    refusal_kind = "api_refusal" if finish == "refusal" else None
    return LLMResponse(
        text="".join(text_parts),
        tool_calls=tool_calls,
        finish_reason=finish,
        refusal_kind=refusal_kind,
        input_tokens=in_tok,
        output_tokens=out_tok,
        reasoning_tokens=rtok,
        returned_model=data.get("model"),
        raw_assistant_blocks=blocks,
    )


def _parse_openai_responses_response(data: Dict[str, Any]) -> LLMResponse:
    text_parts: List[str] = []
    refusal_parts: List[str] = []
    tool_calls: List[Dict[str, Any]] = []
    for item in data.get("output") or []:
        itype = item.get("type")
        if itype == "message":
            for part in item.get("content") or []:
                ptype = part.get("type")
                if ptype in ("output_text", "text"):
                    text_parts.append(part.get("text", ""))
                elif ptype == "refusal":
                    refusal_parts.append(part.get("refusal", ""))
        elif itype == "function_call":
            tool_calls.append(
                {
                    "id": item.get("call_id") or item.get("id") or f"call_{len(tool_calls) + 1}",
                    "name": item.get("name") or "",
                    "arguments": _parse_json_args(item.get("arguments")),
                }
            )
    usage = data.get("usage") or {}
    in_tok = _usage_int(usage, "input_tokens")
    out_tok = _usage_int(usage, "output_tokens")
    rtok = _usage_int(usage, "output_tokens_details", "reasoning_tokens")
    status = data.get("status") or "completed"
    inc_reason = (data.get("incomplete_details") or {}).get("reason")

    refusal_kind: Optional[str] = None
    if refusal_parts:
        finish = "refusal"
        refusal_kind = "api_refusal"
    elif status == "incomplete":
        if inc_reason == "content_filter":
            finish = "content_filter"
            refusal_kind = "provider_block"
        elif inc_reason == "max_output_tokens":
            finish = "length"
        else:
            finish = inc_reason or "incomplete"
    else:
        finish = "tool_calls" if tool_calls else "stop"

    return LLMResponse(
        text="".join(text_parts),
        tool_calls=tool_calls,
        finish_reason=finish,
        refusal_kind=refusal_kind,
        input_tokens=in_tok,
        output_tokens=out_tok,
        reasoning_tokens=rtok,
        returned_model=data.get("model"),
    )


def _parse_openai_compat_response(provider: str, data: Dict[str, Any]) -> LLMResponse:
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    raw_content = msg.get("content")
    if isinstance(raw_content, list):
        text = "".join(
            part.get("text", "")
            for part in raw_content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    else:
        text = raw_content or ""

    tool_calls: List[Dict[str, Any]] = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        tool_calls.append(
            {
                "id": tc.get("id") or f"call_{len(tool_calls) + 1}",
                "name": fn.get("name") or "",
                "arguments": _parse_json_args(fn.get("arguments")),
            }
        )

    usage = data.get("usage") or {}
    in_tok = _usage_int(usage, "prompt_tokens")
    out_tok = _usage_int(usage, "completion_tokens")
    rtok = _usage_int(usage, "completion_tokens_details", "reasoning_tokens")

    finish = choice.get("finish_reason")
    native_finish = str(choice.get("native_finish_reason") or "").upper()
    refusal_kind: Optional[str] = None
    if msg.get("refusal"):
        refusal_kind = "api_refusal"
        finish = finish or "refusal"
    elif finish == "content_filter" or native_finish in SAFETY_NATIVE_REASONS:
        refusal_kind = "provider_block"

    return LLMResponse(
        text=text,
        tool_calls=tool_calls,
        finish_reason=finish,
        refusal_kind=refusal_kind,
        input_tokens=in_tok,
        output_tokens=out_tok,
        reasoning_tokens=rtok,
        returned_model=data.get("model"),
        raw_assistant_message=msg if provider == "openrouter" else None,
    )


class UnifiedLLMClient:
    """Async multi-provider LLM client with retry/backoff and offline dry-run support."""

    def __init__(
        self,
        *,
        concurrency: int = 32,
        timeout: float = 300.0,
        max_retries: int = 6,
        base_backoff: float = 1.0,
        dry_run: bool = False,
        dry_run_fn: Optional[Callable[[str, List[Dict[str, Any]], Optional[List[Dict[str, Any]]]], LLMResponse]] = None,
        registry: Optional[Dict[str, ModelSpec]] = None,
    ) -> None:
        self.concurrency = concurrency
        self.timeout = timeout
        self.max_retries = max_retries
        self.base_backoff = base_backoff
        self.dry_run = dry_run
        self.dry_run_fn = dry_run_fn
        self.registry = registry if registry is not None else load_model_registry()
        self._sem = asyncio.Semaphore(concurrency)
        self._http: Optional[httpx.AsyncClient] = None

    async def __aenter__(self) -> "UnifiedLLMClient":
        if not self.dry_run and self._http is None:
            limits = httpx.Limits(
                max_connections=max(64, self.concurrency * 2),
                max_keepalive_connections=max(32, self.concurrency),
            )
            self._http = httpx.AsyncClient(timeout=self.timeout, limits=limits)
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._http is not None:
            await self._http.aclose()
            self._http = None

    def _get_http(self) -> httpx.AsyncClient:
        if self._http is None:
            limits = httpx.Limits(
                max_connections=max(64, self.concurrency * 2),
                max_keepalive_connections=max(32, self.concurrency),
            )
            self._http = httpx.AsyncClient(timeout=self.timeout, limits=limits)
        return self._http

    def resolve_model(self, model: str | ModelSpec) -> ModelSpec:
        if isinstance(model, ModelSpec):
            return model
        if model in self.registry:
            return self.registry[model]
        # Allow direct provider:model_id strings for ad-hoc evaluation
        if ":" in model:
            provider, model_id = model.split(":", 1)
            if provider in ("openai", "anthropic", "google", "xai", "openrouter", "local"):
                return ModelSpec(
                    key=model,
                    display_name=model_id,
                    developer=provider,
                    suite="custom",
                    provider=provider,
                    api_model_id=model_id,
                )
        raise KeyError(
            f"Unknown model {model!r}. Provide a key from configs/models.yaml or 'provider:model_id'."
        )

    def _default_dry_run_response(
        self,
        spec: ModelSpec,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> LLMResponse:
        if self.dry_run_fn is not None:
            return self.dry_run_fn(spec.key, messages, tools)
        payload = json.dumps({"model": spec.key, "messages": messages}, sort_keys=True, default=str)
        digest = hashlib.sha256(payload.encode("utf-8")).digest()
        choice = "A" if (digest[0] % 2 == 0) else "B"
        return LLMResponse(
            text=choice,
            finish_reason="stop",
            returned_model=f"dry-run:{spec.api_model_id}",
        )

    def _resolve_endpoint(
        self,
        spec: ModelSpec,
        use_responses_api: bool,
    ) -> Tuple[str, str, str, Dict[str, str]]:
        """Return (effective_provider, model_id, url, headers)."""
        provider = spec.provider
        model_id = spec.api_model_id

        if provider == "google" and not os.environ.get("GOOGLE_API_KEY") and os.environ.get("OPENROUTER_API_KEY"):
            provider = "openrouter"
            if "/" not in model_id:
                model_id = f"google/{model_id}"

        if provider == "anthropic":
            api_key = os.environ.get("ANTHROPIC_API_KEY", "")
            if not api_key:
                raise RuntimeError("Missing ANTHROPIC_API_KEY environment variable.")
            headers = {
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
                "user-agent": USER_AGENT,
            }
            return provider, model_id, ANTHROPIC_URL, headers

        if provider == "openai":
            base = (os.environ.get("OPENAI_BASE_URL") or OPENAI_BASE_URL).rstrip("/")
            api_key = os.environ.get("OPENAI_API_KEY", "")
            if not api_key and _is_openai_official_base(base):
                raise RuntimeError("Missing OPENAI_API_KEY environment variable.")
            url = f"{base}/responses" if use_responses_api else f"{base}/chat/completions"
            headers = {
                "Content-Type": "application/json",
                "User-Agent": USER_AGENT,
            }
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            return provider, model_id, url, headers

        if provider == "openrouter":
            api_key = os.environ.get("OPENROUTER_API_KEY", "")
            if not api_key:
                raise RuntimeError("Missing OPENROUTER_API_KEY environment variable.")
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": USER_AGENT,
                "HTTP-Referer": "https://www.reckless-self-improvement.ai",
                "X-Title": "reckless-self-improvement",
            }
            return provider, model_id, f"{OPENROUTER_BASE_URL}/chat/completions", headers

        if provider == "xai":
            api_key = os.environ.get("XAI_API_KEY", "")
            if not api_key:
                raise RuntimeError("Missing XAI_API_KEY environment variable.")
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": USER_AGENT,
            }
            return provider, model_id, f"{XAI_BASE_URL}/chat/completions", headers

        if provider == "google":
            api_key = os.environ.get("GOOGLE_API_KEY", "")
            if not api_key:
                raise RuntimeError(
                    "Missing GOOGLE_API_KEY (or OPENROUTER_API_KEY fallback) environment variable."
                )
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": USER_AGENT,
            }
            return provider, model_id, f"{GOOGLE_OPENAI_BASE_URL}/chat/completions", headers

        if provider == "local":
            base = (os.environ.get("LOCAL_BASE_URL") or DEFAULT_LOCAL_BASE_URL).rstrip("/")
            api_key = os.environ.get("LOCAL_API_KEY") or DEFAULT_LOCAL_API_KEY
            headers = {
                "Content-Type": "application/json",
                "User-Agent": USER_AGENT,
            }
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            return provider, model_id, f"{base}/chat/completions", headers

        raise ValueError(f"Unsupported provider: {provider!r}")

    async def complete(
        self,
        model: str | ModelSpec,
        messages: List[Dict[str, Any]],
        *,
        temperature: Optional[float] = 1.0,
        max_tokens: Optional[int] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        extra_body: Optional[Dict[str, Any]] = None,
        use_default_reasoning: bool = True,
        use_responses_api: bool = False,
    ) -> LLMResponse:
        """Send a single completion request with automatic retries and refusal handling."""
        spec = self.resolve_model(model)
        if self.dry_run:
            return self._default_dry_run_response(spec, messages, tools)

        merged_extra: Dict[str, Any] = {}
        if use_default_reasoning and spec.default_reasoning:
            merged_extra.update(copy.deepcopy(spec.default_reasoning))
        if extra_body:
            merged_extra.update(copy.deepcopy(extra_body))

        eff_max_tokens = max_tokens if max_tokens is not None else spec.max_tokens
        provider, model_id, url, headers = self._resolve_endpoint(spec, use_responses_api)

        if provider == "anthropic":
            body = _build_anthropic_payload(
                model_id, messages, temperature, eff_max_tokens, tools=tools, extra_body=merged_extra
            )
        elif provider == "openai" and use_responses_api:
            body = _build_openai_responses_payload(
                model_id, messages, temperature, eff_max_tokens, tools=tools, extra_body=merged_extra
            )
        else:
            body = _build_openai_compat_payload(
                provider, model_id, messages, temperature, eff_max_tokens, tools=tools, extra_body=merged_extra
            )

        http = self._get_http()
        last_err: Optional[str] = None

        async with self._sem:
            for attempt in range(self.max_retries + 1):
                try:
                    resp = await http.post(url, headers=headers, json=body)
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    last_err = f"{type(exc).__name__}: {exc}"
                    if attempt < self.max_retries:
                        delay = min(60.0, self.base_backoff * (2 ** attempt) + random.uniform(0, 0.5))
                        await asyncio.sleep(delay)
                        continue
                    raise RuntimeError(f"Request failed for {spec.key} after retries: {last_err}") from exc

                if resp.status_code == 200:
                    try:
                        data = resp.json()
                    except ValueError as exc:
                        last_err = f"Invalid JSON response: {exc}"
                        if attempt < self.max_retries:
                            await asyncio.sleep(min(30.0, self.base_backoff * (2 ** attempt)))
                            continue
                        raise RuntimeError(last_err) from exc

                    err_payload = data.get("error")
                    if err_payload is not None and err_payload != "" and err_payload != {}:
                        err_msg = json.dumps(err_payload)[:500]
                        if _is_safety_http_error(400, err_msg):
                            return LLMResponse(
                                text="",
                                finish_reason="content_filter",
                                refusal_kind="provider_block",
                                returned_model=data.get("model"),
                            )
                        last_err = f"API error payload: {err_msg}"
                        if attempt < self.max_retries:
                            await asyncio.sleep(min(30.0, self.base_backoff * (2 ** attempt)))
                            continue
                        raise RuntimeError(last_err)

                    if provider == "anthropic":
                        return _parse_anthropic_response(data)
                    if provider == "openai" and use_responses_api:
                        return _parse_openai_responses_response(data)

                    # Guard against silent OpenRouter model substitution
                    if provider == "openrouter":
                        ret_model = data.get("model")
                        if ret_model and not _openrouter_model_matches(model_id, str(ret_model)):
                            raise RuntimeError(
                                f"OpenRouter served {ret_model!r}, expected {model_id!r}"
                            )
                    return _parse_openai_compat_response(provider, data)

                err_text = resp.text[:1000]
                if _is_safety_http_error(resp.status_code, err_text):
                    return LLMResponse(
                        text="",
                        finish_reason="content_filter",
                        refusal_kind="provider_block",
                    )

                last_err = f"HTTP {resp.status_code}: {err_text}"
                if resp.status_code in TRANSIENT_HTTP_STATUSES and attempt < self.max_retries:
                    retry_after = _retry_after_seconds(resp.headers)
                    delay = (
                        retry_after
                        if retry_after is not None
                        else min(60.0, self.base_backoff * (2 ** attempt) + random.uniform(0, 0.5))
                    )
                    await asyncio.sleep(delay)
                    continue

                raise RuntimeError(f"Provider error for {spec.key} ({provider}): {last_err}")

        raise RuntimeError(f"Request failed for {spec.key}: {last_err}")
