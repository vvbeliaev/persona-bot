"""In-memory per-user conversation history."""

from collections import defaultdict
from dataclasses import dataclass, field


@dataclass
class UserHistory:
    messages: list[dict] = field(default_factory=list)


class InMemoryHistory:
    def __init__(self, max_messages: int = 40) -> None:
        self._store: dict[int, UserHistory] = defaultdict(UserHistory)
        self._max = max_messages

    def get(self, user_id: int) -> list[dict]:
        return list(self._store[user_id].messages[-self._max :])

    def append(self, user_id: int, role: str, content: str) -> None:
        self._store[user_id].messages.append({"role": role, "content": content})

    def clear(self, user_id: int) -> None:
        self._store[user_id].messages.clear()
