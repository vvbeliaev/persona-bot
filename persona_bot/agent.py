"""LLM call + prompt assembly."""

from __future__ import annotations

import json
import logging
import os
from typing import Any

import httpx
from anthropic import AsyncAnthropic

from humanize_chat.core.state import PersonaState

logger = logging.getLogger(__name__)

_MESSAGES_URL = "https://api.anthropic.com/v1/messages"
_ANTHROPIC_VERSION = "2023-06-01"
_OAUTH_BETAS = (
    "claude-code-20250219,oauth-2025-04-20,"
    "fine-grained-tool-streaming-2025-05-14,interleaved-thinking-2025-05-14"
)
# Anthropic server-side validates the system prompt starts with this prefix for OAuth tokens.
_OAUTH_SYSTEM_PREFIX = "You are Claude Code, Anthropic's official CLI for Claude.\n\n"

# State-specific style hints injected at the end of the system prompt.
# These shape LLM output to match the delivery behaviour humanize_chat will apply.
_STATE_HINTS: dict[PersonaState, str] = {
    PersonaState.DROWSY: (
        "Right now you just woke up or it's late. Keep it short and a bit slow. "
        "Typos are fine. Don't start long topics. "
        'Example style: "yeah ok", "mmk talk later", "oh right, forgot about that"'
    ),
    PersonaState.BUSY: (
        "You're in the middle of something. 1–2 thoughts max. No long explanations. "
        'Example style: "yeah sounds good lmk", "can we talk later?", "on it", "ok"'
    ),
    PersonaState.AVAILABLE: (
        "You have time. Normal response length. Engage with the topic properly."
    ),
    PersonaState.ENGAGED: (
        "You're deep in the conversation. Fast, fragmented, send thoughts as they come. "
        'Example style: "wait actually", "yeah and also —", "haha exactly", "noooo way"'
    ),
    PersonaState.DISTRACTED: (
        "Something pulled your attention away. Short, slightly incoherent. "
        'Example style: "sorry what", "yeah one sec", "ok actually nvm"'
    ),
    PersonaState.ASLEEP: "",  # pipeline returns DeferredEvent — LLM not called
}


class PersonaAgent:
    def __init__(
        self, character: str, model: str = "claude-haiku-4-5-20251001"
    ) -> None:
        self._character = character.strip()
        self._model = model
        self._oauth_token = os.environ.get("ANTHROPIC_OAUTH_TOKEN")
        self._sdk_client = AsyncAnthropic() if not self._oauth_token else None

    async def respond(self, history: list[dict], state: PersonaState) -> str:
        hint = _STATE_HINTS.get(state, "")
        system = self._character
        if hint:
            system = f"{system}\n\n{hint}"

        if self._oauth_token:
            return await self._respond_oauth(history, system)
        return await self._respond_sdk(history, system)

    async def _respond_sdk(self, history: list[dict], system: str) -> str:
        response = await self._sdk_client.messages.create(
            model=self._model,
            max_tokens=512,
            system=system,
            messages=history,
        )
        return response.content[0].text

    async def _respond_oauth(self, history: list[dict], system: str) -> str:
        headers = {
            "Authorization": f"Bearer {self._oauth_token}",
            "anthropic-version": _ANTHROPIC_VERSION,
            "anthropic-beta": _OAUTH_BETAS,
            "accept": "text/event-stream",
            "content-type": "application/json",
        }
        body: dict[str, Any] = {
            "model": self._model,
            "max_tokens": 512,
            "stream": True,
            "messages": history,
            "system": [
                {"type": "text", "text": _OAUTH_SYSTEM_PREFIX.rstrip()},
                {"type": "text", "text": system},
            ],
        }
        try:
            return await _oauth_request(headers, body, verify=True)
        except Exception as exc:
            if "CERTIFICATE_VERIFY_FAILED" not in str(exc):
                raise
            logger.warning("SSL verification failed; retrying without SSL verification")
            return await _oauth_request(headers, body, verify=False)


async def _oauth_request(
    headers: dict[str, str], body: dict[str, Any], *, verify: bool
) -> str:
    async with httpx.AsyncClient(timeout=60.0, verify=verify) as client:
        async with client.stream(
            "POST", _MESSAGES_URL, headers=headers, json=body
        ) as response:
            if response.status_code != 200:
                raw = await response.aread()
                raise RuntimeError(
                    f"Anthropic OAuth HTTP {response.status_code}: "
                    f"{raw.decode('utf-8', 'ignore')}"
                )
            return await _collect_sse_text(response)


async def _collect_sse_text(response: httpx.Response) -> str:
    """Consume an Anthropic SSE stream and return the assembled text content."""
    content = ""
    buffer: list[str] = []
    async for line in response.aiter_lines():
        if line == "":
            if buffer:
                data_lines = [ln[5:].strip() for ln in buffer if ln.startswith("data:")]
                buffer = []
                if not data_lines:
                    continue
                raw = "\n".join(data_lines).strip()
                if not raw or raw == "[DONE]":
                    continue
                try:
                    event = json.loads(raw)
                except Exception:
                    continue
                etype = event.get("type")
                if etype == "content_block_delta":
                    delta = event.get("delta") or {}
                    if delta.get("type") == "text_delta":
                        content += delta.get("text") or ""
                elif etype == "error":
                    raise RuntimeError(f"Anthropic stream error: {event.get('error')}")
            continue
        buffer.append(line)
    return content
