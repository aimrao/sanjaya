"""OpenAI-compatible client for the local llama.cpp router (llama-server)."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import random
import re
import time
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

import httpx
from PIL import Image
from pydantic import BaseModel, ValidationError

from .config import LLMCfg, ModelCfg
from .util import log

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    pass


@dataclass
class ChatResult:
    content: str
    reasoning: str | None = None
    parsed: Any = None
    usage: dict = field(default_factory=dict)
    attempts: int = 1
    elapsed_s: float = 0.0


# --------------------------------------------------------------------------------------------
# JSON schema helpers (grammar friendly for llama.cpp json-schema-to-grammar)
# --------------------------------------------------------------------------------------------
def grammar_schema(model: type[BaseModel]) -> dict:
    """Pydantic schema -> inlined, title-free schema with every property required."""
    raw = model.model_json_schema()
    defs = raw.pop("$defs", {})

    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node:
                ref = node["$ref"].split("/")[-1]
                return walk(dict(defs[ref]))
            out = {}
            for k, v in node.items():
                if k in ("title", "default", "examples"):
                    continue
                out[k] = walk(v)
            if out.get("type") == "number":
                out.pop("minimum", None)
                out.pop("maximum", None)
                out.pop("exclusiveMinimum", None)
                out.pop("exclusiveMaximum", None)
            if out.get("type") == "object" and "properties" in out:
                out["required"] = list(out["properties"].keys())
                out.setdefault("additionalProperties", False)
            return out
        if isinstance(node, list):
            return [walk(x) for x in node]
        return node

    return walk(raw)


def extract_json(text: str) -> Any:
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.S).strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    # strip a leaked <think> block, then take the outermost object
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.S)
    start, end = t.find("{"), t.rfind("}")
    if start >= 0 and end > start:
        return json.loads(t[start : end + 1])
    raise json.JSONDecodeError("no JSON object found", t, 0)


def image_part(img: Image.Image | Path | bytes, max_px: int = 1024, quality: int = 88) -> dict:
    if isinstance(img, (str, Path)):
        img = Image.open(img)
    elif isinstance(img, bytes):
        img = Image.open(io.BytesIO(img))
    img = img.convert("RGB")
    if max(img.size) > max_px:
        img.thumbnail((max_px, max_px), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}


def user_message(text: str, images: Sequence[Image.Image | Path] = (), max_px: int = 1024) -> dict:
    if not images:
        return {"role": "user", "content": text}
    parts: list[dict] = [image_part(im, max_px) for im in images]
    parts.append({"type": "text", "text": text})
    return {"role": "user", "content": parts}


# --------------------------------------------------------------------------------------------
# Client
# --------------------------------------------------------------------------------------------
class LLMClient:
    def __init__(self, cfg: LLMCfg, transport: httpx.AsyncBaseTransport | None = None,
                 sync_transport: httpx.BaseTransport | None = None):
        self.cfg = cfg
        self._transport = transport
        self._sync_transport = sync_transport

    # -- helpers ----------------------------------------------------------------------------
    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.cfg.api_key}", "Content-Type": "application/json"}

    def _timeout(self) -> httpx.Timeout:
        return httpx.Timeout(self.cfg.timeout_s, connect=self.cfg.connect_timeout_s)

    def _sync(self) -> httpx.Client:
        return httpx.Client(headers=self._headers(), timeout=self._timeout(), transport=self._sync_transport)

    # -- router management ------------------------------------------------------------------
    def health(self) -> bool:
        try:
            with self._sync() as c:
                r = c.get(f"{self.cfg.server_root}/health")
                return r.status_code == 200
        except httpx.HTTPError:
            return False

    def list_models(self) -> list[dict]:
        with self._sync() as c:
            for url in (f"{self.cfg.server_root}/models", f"{self.cfg.base_url.rstrip('/')}/models"):
                try:
                    r = c.get(url)
                    if r.status_code == 200:
                        return r.json().get("data", [])
                except (httpx.HTTPError, ValueError):
                    continue
        return []

    @staticmethod
    def _status(m: dict) -> str:
        st = m.get("status")
        if isinstance(st, dict):
            return str(st.get("value", ""))
        return str(st or "")

    def loaded_models(self) -> list[str]:
        return [m["id"] for m in self.list_models() if self._status(m) in ("loaded", "loading")]

    def load(self, model: str) -> bool:
        with self._sync() as c:
            r = c.post(f"{self.cfg.server_root}/models/load", json={"model": model})
            return r.status_code == 200

    def unload(self, model: str) -> bool:
        with self._sync() as c:
            r = c.post(f"{self.cfg.server_root}/models/unload", json={"model": model})
            return r.status_code == 200

    def unload_all(self) -> list[str]:
        done = []
        try:
            for mid in self.loaded_models():
                if self.unload(mid):
                    done.append(mid)
        except httpx.HTTPError as e:
            log.warning("could not unload router models: %s", e)
        if done:
            log.info("unloaded LLM models to free VRAM: %s", ", ".join(done))
        return done

    # -- chat -------------------------------------------------------------------------------
    def _payload(self, mc: ModelCfg, messages: list[dict], schema: type[BaseModel] | None,
                 thinking: bool | None, max_tokens: int | None, temperature: float | None) -> dict:
        think = mc.thinking if thinking is None else thinking
        p: dict[str, Any] = {
            "model": mc.model,
            "messages": messages,
            "temperature": mc.temperature if temperature is None else temperature,
            "max_tokens": max_tokens or mc.max_tokens,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": bool(think)},
        }
        if schema is not None:
            p["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": schema.__name__, "strict": True, "schema": grammar_schema(schema)},
            }
        return p

    async def achat(self, mc: ModelCfg, messages: list[dict], schema: type[T] | None = None, *,
                    thinking: bool | None = None, max_tokens: int | None = None,
                    temperature: float | None = None,
                    validate: Callable[[Any], Any] | None = None,
                    client: httpx.AsyncClient | None = None) -> ChatResult:
        """Chat with retries. With ``schema`` the reply is parsed + validated; validation
        failures are fed back to the model (bounded by ``max_retries``)."""
        own = client is None
        client = client or httpx.AsyncClient(headers=self._headers(), timeout=self._timeout(),
                                             transport=self._transport)
        msgs = list(messages)
        t0 = time.monotonic()
        last_err: Exception | None = None
        try:
            for attempt in range(1, self.cfg.max_retries + 2):
                payload = self._payload(mc, msgs, schema, thinking, max_tokens, temperature)
                try:
                    r = await client.post(f"{self.cfg.base_url.rstrip('/')}/chat/completions", json=payload)
                    if r.status_code >= 500 or r.status_code == 429:
                        raise LLMError(f"server error {r.status_code}: {r.text[:300]}")
                    if r.status_code >= 400:
                        raise LLMError(f"request rejected {r.status_code}: {r.text[:500]}")
                    data = r.json()
                    msg = data["choices"][0]["message"]
                    content = msg.get("content") or ""
                    reasoning = msg.get("reasoning_content")
                    res = ChatResult(content=content, reasoning=reasoning, usage=data.get("usage", {}),
                                     attempts=attempt, elapsed_s=time.monotonic() - t0)
                    if schema is None:
                        return res
                    try:
                        obj = schema.model_validate(extract_json(content))
                        if validate:
                            obj = validate(obj)
                        res.parsed = obj
                        return res
                    except (json.JSONDecodeError, ValidationError, ValueError) as e:
                        last_err = e
                        log.debug("%s: invalid structured output (attempt %d): %s", mc.model, attempt, e)
                        msgs = list(messages) + [
                            {"role": "assistant", "content": content[:6000]},
                            {"role": "user", "content": "Your previous reply was invalid: "
                             f"{_short_err(e)}\nReturn ONLY the corrected JSON object."},
                        ]
                        continue
                except (httpx.TransportError, httpx.TimeoutException, LLMError) as e:
                    last_err = e
                    if isinstance(e, LLMError) and "rejected" in str(e):
                        raise
                    delay = min(30.0, 1.5 ** attempt + random.random())
                    log.warning("%s: request failed (attempt %d): %s; retrying in %.1fs", mc.model, attempt, e, delay)
                    await asyncio.sleep(delay)
            raise LLMError(f"{mc.model}: giving up after {self.cfg.max_retries + 1} attempts: {last_err}")
        finally:
            if own:
                await client.aclose()

    def chat(self, mc: ModelCfg, messages: list[dict], schema: type[T] | None = None, **kw) -> ChatResult:
        return asyncio.run(self.achat(mc, messages, schema, **kw))

    def map(self, mc: ModelCfg, items: Iterable[Any],
            fn: Callable[[Any, httpx.AsyncClient], Awaitable[Any]],
            on_done: Callable[[Any, Any, Exception | None], None] | None = None) -> list[Any]:
        """Run ``fn(item, client)`` concurrently (bounded by the model's concurrency)."""

        async def runner():
            async with httpx.AsyncClient(headers=self._headers(), timeout=self._timeout(),
                                         transport=self._transport,
                                         limits=httpx.Limits(max_connections=max(4, mc.concurrency * 2))) as client:
                sem = asyncio.Semaphore(max(1, mc.concurrency))

                async def one(item):
                    async with sem:
                        try:
                            out = await fn(item, client)
                            err = None
                        except Exception as e:
                            out, err = None, e
                    if on_done:
                        on_done(item, out, err)
                    return out

                return await asyncio.gather(*(one(it) for it in items))

        return asyncio.run(runner())


def _short_err(e: Exception) -> str:
    if isinstance(e, ValidationError):
        errs = e.errors()[:8]
        return "; ".join(f"{'.'.join(str(x) for x in er['loc'])}: {er['msg']}" for er in errs)
    return str(e)[:800]
