"""TelegramTransport — implements humanize_chat.Transport for python-telegram-bot."""

from __future__ import annotations

import asyncio
import logging

from telegram import Bot
from telegram.constants import ChatAction
from telegram.error import TelegramError

from humanize_chat.adapters.base import Transport
from humanize_chat.core.events import DeferredEvent

logger = logging.getLogger(__name__)


class TelegramTransport(Transport):
    """Drives a humanize_chat event stream via Telegram Bot API.

    Typing indicator is implemented as a background loop (Telegram requires
    re-sending the action every ~5 seconds to keep it visible). The loop is
    started by ``send_typing()`` and cancelled by the next ``send_message()``.
    """

    def __init__(self, bot: Bot, chat_id: int, incoming_message_id: int) -> None:
        self._bot = bot
        self._chat_id = chat_id
        self._incoming_msg_id = incoming_message_id
        self._typing_task: asyncio.Task | None = None

    # ------------------------------------------------------------------
    # Transport ABC
    # ------------------------------------------------------------------

    async def send_typing(self) -> None:
        self._restart_typing_loop()

    async def send_message(self, text: str) -> str:
        self._stop_typing()
        try:
            msg = await self._bot.send_message(chat_id=self._chat_id, text=text)
            return str(msg.message_id)
        except TelegramError as e:
            logger.error("send_message failed: %s", e)
            return ""

    async def send_reaction(self, emoji: str) -> None:
        from telegram import ReactionTypeEmoji

        try:
            await self._bot.set_message_reaction(
                chat_id=self._chat_id,
                message_id=self._incoming_msg_id,
                reaction=[ReactionTypeEmoji(emoji=emoji)],
            )
        except TelegramError as e:
            logger.debug("send_reaction failed (non-critical): %s", e)

    async def edit_message(self, message_ref: str, new_text: str) -> None:
        try:
            await self._bot.edit_message_text(
                chat_id=self._chat_id,
                message_id=int(message_ref),
                text=new_text,
            )
        except TelegramError as e:
            logger.debug("edit_message failed: %s", e)

    async def mark_read(self) -> None:
        pass  # Telegram bot API has no read-receipt mechanism

    async def defer(self, event: DeferredEvent) -> None:
        kind = "intentional" if event.intentional else "unavailable"
        logger.info(
            "Message deferred (%s) until %s", kind, event.respond_at.isoformat()
        )
        # TODO: persist to queue and re-deliver at respond_at

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _restart_typing_loop(self) -> None:
        self._stop_typing()
        self._typing_task = asyncio.create_task(self._typing_loop())

    def _stop_typing(self) -> None:
        if self._typing_task and not self._typing_task.done():
            self._typing_task.cancel()
        self._typing_task = None

    async def _typing_loop(self) -> None:
        try:
            while True:
                await self._bot.send_chat_action(
                    chat_id=self._chat_id, action=ChatAction.TYPING
                )
                await asyncio.sleep(4)
        except asyncio.CancelledError:
            pass
        except TelegramError as e:
            logger.debug("typing loop error: %s", e)
