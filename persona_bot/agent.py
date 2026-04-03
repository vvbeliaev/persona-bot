"""LLM call + prompt assembly."""

from __future__ import annotations

import logging

from anthropic import AsyncAnthropic

from humanize_chat.core.state import PersonaState

logger = logging.getLogger(__name__)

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
        self._client = AsyncAnthropic()

    async def respond(self, history: list[dict], state: PersonaState) -> str:
        hint = _STATE_HINTS.get(state, "")
        system = self._character
        if hint:
            system = f"{system}\n\n{hint}"

        response = await self._client.messages.create(
            model=self._model,
            max_tokens=512,
            system=system,
            messages=history,
        )
        return response.content[0].text
