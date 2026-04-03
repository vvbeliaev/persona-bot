"""Telegram persona runtime."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from humanize_chat import BaseAdapter, ConversationIntent, ResponsePipeline

from .agent import PersonaAgent
from .history import InMemoryHistory
from .loader import load_persona
from .transport import TelegramTransport

load_dotenv()
logger = logging.getLogger(__name__)


class PersonaBot:
    def __init__(self, persona_path: str | Path) -> None:
        bundle = load_persona(persona_path)
        self.pipeline = ResponsePipeline(bundle.config)
        self.agent = PersonaAgent(bundle.character)
        self.history = InMemoryHistory()

    async def handle_message(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        if not update.message or not update.message.text:
            return

        user_id = update.effective_user.id
        text = update.message.text

        state = self.pipeline._clock.current_state()

        # ASLEEP: defer immediately, no LLM call
        if state.name == "ASLEEP":
            transport = TelegramTransport(
                bot=context.bot,
                chat_id=update.effective_chat.id,
                incoming_message_id=update.message.message_id,
            )
            adapter = BaseAdapter(transport)
            events = list(self.pipeline.process("", state=state))
            await adapter.deliver(events)
            return

        self.history.append(user_id, "user", text)

        try:
            reply = await self.agent.respond(self.history.get(user_id), state)
        except Exception:
            logger.exception("LLM call failed")
            await update.message.reply_text("...")
            return

        self.history.append(user_id, "assistant", reply)

        transport = TelegramTransport(
            bot=context.bot,
            chat_id=update.effective_chat.id,
            incoming_message_id=update.message.message_id,
        )
        adapter = BaseAdapter(transport)
        events = list(self.pipeline.process(reply, state=state))
        await adapter.deliver(events)

    async def handle_reset(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        """'/reset' — clear conversation history for this user."""
        self.history.clear(update.effective_user.id)
        await update.message.reply_text("History cleared.")


def run(persona_path: str | Path | None = None) -> None:
    token = os.environ["TELEGRAM_BOT_TOKEN"]
    path = persona_path or os.environ.get("PERSONA", "personas/friend.yaml")

    bot = PersonaBot(path)

    app = Application.builder().token(token).build()
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, bot.handle_message))
    app.add_handler(CommandHandler("reset", bot.handle_reset))

    logger.info("Starting persona bot with persona: %s", path)
    app.run_polling(drop_pending_updates=True)
