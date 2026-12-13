"""Thin wrapper around the Claude API (official ``anthropic`` SDK).

Two model roles, following the article's advice to keep the expensive model
for the hard parts:

* ``main``: Cypher generation, answer synthesis, the agent's reasoning loop.
* ``fast``: routing, entity extraction, formatting database rows.

Every call reports its token usage to the active :class:`~graphrag_demo.trace.Tracer`
so the UI can show cost and latency per pipeline step.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, AsyncIterator, Literal, TypeVar

import anthropic
from pydantic import BaseModel

from .config import get_settings
from .trace import current_tracer

Role = Literal["main", "fast"]
T = TypeVar("T", bound=BaseModel)

FALLBACK_BETA = "server-side-fallback-2026-07-01"


class LLMError(RuntimeError):
    """A Claude API problem, phrased for display in the UI."""


@lru_cache(maxsize=1)
def client() -> anthropic.AsyncAnthropic:
    settings = get_settings()
    if not settings.api_key_configured:
        raise LLMError("No Claude API key configured. Set anthropic.api_key in config.yaml.")
    return anthropic.AsyncAnthropic(api_key=settings.anthropic.api_key, max_retries=3)


def model_for(role: Role) -> str:
    s = get_settings().anthropic
    return s.main_model if role == "main" else s.fast_model


def _request_kwargs(role: Role, effort: str | None) -> dict[str, Any]:
    """Model, effort and (for the main model) server-side refusal fallbacks."""
    s = get_settings().anthropic
    kwargs: dict[str, Any] = {
        "model": model_for(role),
        "output_config": {"effort": effort or (s.main_effort if role == "main" else s.fast_effort)},
    }
    # Server-side fallbacks retry a declined request on another model inside the
    # same call. Available for the main model family; Haiku has none.
    if role == "main" and s.refusal_fallbacks:
        kwargs["betas"] = [FALLBACK_BETA]
        kwargs["fallbacks"] = "default"
    return kwargs


def _messages_api(kwargs: dict[str, Any]):
    """Beta endpoint when a beta feature is requested, the regular one otherwise."""
    c = client()
    return c.beta.messages if "betas" in kwargs else c.messages


# Process-wide token usage per model: {model: {"input", "cache_write", "cache_read", "output", "calls"}}.
USAGE: dict[str, dict[str, int]] = {}


def _record(usage: Any, model: str = "") -> None:
    if usage is None:
        return
    cache_write = getattr(usage, "cache_creation_input_tokens", 0) or 0
    cache_read = getattr(usage, "cache_read_input_tokens", 0) or 0
    totals = USAGE.setdefault(model or "unknown", dict.fromkeys(("input", "cache_write", "cache_read", "output", "calls"), 0))
    totals["input"] += usage.input_tokens or 0
    totals["cache_write"] += cache_write
    totals["cache_read"] += cache_read
    totals["output"] += usage.output_tokens or 0
    totals["calls"] += 1
    tracer = current_tracer()
    if tracer is not None:
        tracer.record_usage((usage.input_tokens or 0) + cache_write + cache_read, usage.output_tokens or 0)


def _check_stop(message: Any) -> None:
    if message.stop_reason == "refusal":
        details = getattr(message, "stop_details", None)
        category = getattr(details, "category", None) if details else None
        raise LLMError(f"Claude declined this request (category: {category or 'unspecified'}).")


def _wrap_api_error(exc: Exception) -> LLMError:
    if isinstance(exc, anthropic.AuthenticationError):
        return LLMError("The Claude API rejected the API key. Check anthropic.api_key in config.yaml.")
    if isinstance(exc, anthropic.NotFoundError):
        return LLMError(f"Model not found. Check the model names in config.yaml. ({exc.message})")
    if isinstance(exc, anthropic.RateLimitError):
        return LLMError("Rate limited by the Claude API. Wait a moment and try again.")
    if isinstance(exc, anthropic.APIStatusError):
        return LLMError(f"Claude API error {exc.status_code}: {exc.message}")
    if isinstance(exc, anthropic.APIConnectionError):
        return LLMError("Could not reach the Claude API. Check your network connection.")
    return LLMError(str(exc))


def _system_blocks(system: str | None, cache: bool) -> list[dict[str, Any]] | anthropic.NotGiven:
    if not system:
        return anthropic.NOT_GIVEN
    block: dict[str, Any] = {"type": "text", "text": system}
    if cache:
        # Long, stable system prompts (schema + few-shot examples) are cached.
        block["cache_control"] = {"type": "ephemeral"}
    return [block]


async def complete(
    prompt: str,
    *,
    system: str | None = None,
    role: Role = "fast",
    max_tokens: int = 4000,
    effort: str | None = None,
    cache_system: bool = False,
) -> str:
    """One request, plain text back."""
    kwargs = _request_kwargs(role, effort)
    try:
        async with _messages_api(kwargs).stream(
            max_tokens=max_tokens,
            system=_system_blocks(system, cache_system),
            messages=[{"role": "user", "content": prompt}],
            **kwargs,
        ) as stream:
            message = await stream.get_final_message()
    except anthropic.APIError as exc:
        raise _wrap_api_error(exc) from exc
    _record(message.usage, message.model)
    _check_stop(message)
    return "".join(b.text for b in message.content if b.type == "text").strip()


async def structured(
    prompt: str,
    schema: type[T],
    *,
    system: str | None = None,
    role: Role = "fast",
    max_tokens: int = 4000,
    effort: str | None = None,
    cache_system: bool = False,
    messages: list[dict[str, Any]] | None = None,
) -> T:
    """One request whose answer is validated against a Pydantic model
    (structured outputs: the response is guaranteed to match the schema)."""
    kwargs = _request_kwargs(role, effort)
    try:
        response = await _messages_api(kwargs).parse(
            max_tokens=max_tokens,
            system=_system_blocks(system, cache_system),
            messages=messages or [{"role": "user", "content": prompt}],
            output_format=schema,
            **kwargs,
        )
    except anthropic.APIError as exc:
        raise _wrap_api_error(exc) from exc
    _record(response.usage, response.model)
    _check_stop(response)
    if response.parsed_output is None:
        raise LLMError("Claude returned no structured output (the response may have hit max_tokens).")
    return response.parsed_output


async def stream_answer(
    prompt: str,
    *,
    system: str | None = None,
    role: Role = "main",
    max_tokens: int = 8000,
    effort: str | None = None,
) -> str:
    """Stream the final answer to the UI token by token; returns the full text."""
    tracer = current_tracer()
    kwargs = _request_kwargs(role, effort)
    parts: list[str] = []
    try:
        async with _messages_api(kwargs).stream(
            max_tokens=max_tokens,
            system=_system_blocks(system, False),
            messages=[{"role": "user", "content": prompt}],
            **kwargs,
        ) as stream:
            async for text in stream.text_stream:
                parts.append(text)
                if tracer:
                    await tracer.answer_delta(text)
            message = await stream.get_final_message()
    except anthropic.APIError as exc:
        raise _wrap_api_error(exc) from exc
    _record(message.usage, message.model)
    _check_stop(message)
    return "".join(parts)


async def agent_turn(
    *,
    system: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    max_tokens: int = 16000,
    effort: str | None = None,
    tool_choice: dict[str, Any] | None = None,
) -> AsyncIterator[tuple[str, Any]]:
    """One turn of a tool-using agent, streamed.

    Yields ``("thinking", text)`` for summarized reasoning, ``("text", delta)``
    for visible text, and finally ``("message", final_message)``.
    """
    kwargs = _request_kwargs("main", effort)
    try:
        async with _messages_api(kwargs).stream(
            max_tokens=max_tokens,
            system=_system_blocks(system, True),
            messages=messages,
            tools=tools,
            tool_choice=tool_choice or anthropic.NOT_GIVEN,
            thinking={"type": "adaptive", "display": "summarized"},
            **kwargs,
        ) as stream:
            async for event in stream:
                if event.type == "content_block_delta":
                    if event.delta.type == "thinking_delta" and event.delta.thinking:
                        yield "thinking", event.delta.thinking
                    elif event.delta.type == "text_delta":
                        yield "text", event.delta.text
            message = await stream.get_final_message()
    except anthropic.APIError as exc:
        raise _wrap_api_error(exc) from exc
    _record(message.usage, message.model)
    _check_stop(message)
    yield "message", message
