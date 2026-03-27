"""Conversational history management for the Rappi Ops Intelligence bot."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


Role = Literal["system", "user", "assistant"]


@dataclass
class Message:
    """A single message in the conversation."""

    role: Role
    content: str


@dataclass
class ConversationMemory:
    """In-memory store for the full conversation history.

    Attributes:
        messages: Ordered list of messages in the conversation.
        max_messages: Maximum number of messages to retain (0 = unlimited).
    """

    messages: list[Message] = field(default_factory=list)
    max_messages: int = 50

    def add_message(self, role: Role, content: str) -> None:
        """Append a new message and trim history if needed.

        Args:
            role: Speaker role (``"system"``, ``"user"`` or ``"assistant"``).
            content: Text content of the message.
        """
        self.messages.append(Message(role=role, content=content))
        if self.max_messages > 0 and len(self.messages) > self.max_messages:
            # Always keep the system message if present at index 0
            if self.messages[0].role == "system":
                self.messages = [self.messages[0]] + self.messages[-(self.max_messages - 1):]
            else:
                self.messages = self.messages[-self.max_messages:]

    def add_user_message(self, content: str) -> None:
        """Convenience wrapper to add a user message."""
        self.add_message("user", content)

    def add_assistant_message(self, content: str) -> None:
        """Convenience wrapper to add an assistant message."""
        self.add_message("assistant", content)

    def to_dict_list(self) -> list[dict[str, str]]:
        """Return messages as a list of dicts compatible with OpenAI's API.

        Returns:
            List of ``{"role": ..., "content": ...}`` dicts.
        """
        return [{"role": m.role, "content": m.content} for m in self.messages]

    def clear(self) -> None:
        """Remove all messages from the history."""
        self.messages = []

    def __len__(self) -> int:
        return len(self.messages)
