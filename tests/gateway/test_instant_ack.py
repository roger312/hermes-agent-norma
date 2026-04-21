"""Tests for instant acknowledgement support in ``BasePlatformAdapter``."""

from __future__ import annotations

from typing import Any, Dict, Optional

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult


class DummyAckAdapter(BasePlatformAdapter):
    def __init__(self) -> None:
        super().__init__(PlatformConfig(enabled=True, extra={}), Platform.WEIXIN)
        self.sent_messages: list[dict[str, Any]] = []
        self.raise_on_send = False

    async def connect(self) -> bool:
        return True

    async def disconnect(self) -> None:
        return None

    async def send(
        self,
        chat_id: str,
        content: str,
        reply_to: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> SendResult:
        if self.raise_on_send:
            raise RuntimeError("send failed")
        self.sent_messages.append(
            {
                "chat_id": chat_id,
                "content": content,
                "reply_to": reply_to,
                "metadata": metadata,
            }
        )
        return SendResult(success=True, message_id=f"msg-{len(self.sent_messages)}")

    async def get_chat_info(self, chat_id: str) -> Dict[str, Any]:
        return {"chat_id": chat_id, "name": chat_id, "type": "dm"}


@pytest.mark.asyncio
async def test_try_send_ack_is_disabled_by_default() -> None:
    adapter = DummyAckAdapter()

    sent = await adapter.try_send_ack(session_key="s1", chat_id="chat-1")

    assert sent is False
    assert adapter.sent_messages == []


@pytest.mark.asyncio
async def test_try_send_ack_sends_template_on_first_message() -> None:
    adapter = DummyAckAdapter()
    adapter.set_ack_config(enabled=True, template="Processing...", cooldown=30.0)

    sent = await adapter.try_send_ack(
        session_key="s1",
        chat_id="chat-1",
        reply_to="user-msg-1",
    )

    assert sent is True
    assert adapter.sent_messages == [
        {
            "chat_id": "chat-1",
            "content": "Processing...",
            "reply_to": "user-msg-1",
            "metadata": None,
        }
    ]


@pytest.mark.asyncio
async def test_try_send_ack_honors_session_cooldown() -> None:
    adapter = DummyAckAdapter()
    adapter.set_ack_config(enabled=True, cooldown=60.0)

    first = await adapter.try_send_ack(session_key="same-session", chat_id="chat-1")
    second = await adapter.try_send_ack(session_key="same-session", chat_id="chat-1")
    third = await adapter.try_send_ack(session_key="other-session", chat_id="chat-1")

    assert first is True
    assert second is False
    assert third is True
    assert len(adapter.sent_messages) == 2


@pytest.mark.asyncio
async def test_try_send_ack_respects_platform_allowlist() -> None:
    adapter = DummyAckAdapter()
    adapter.set_ack_config(enabled=True, platforms={"telegram"})

    sent = await adapter.try_send_ack(session_key="s1", chat_id="chat-1")

    assert sent is False
    assert adapter.sent_messages == []


@pytest.mark.asyncio
async def test_try_send_ack_swallows_send_errors() -> None:
    adapter = DummyAckAdapter()
    adapter.set_ack_config(enabled=True, cooldown=30.0)
    adapter.raise_on_send = True

    sent = await adapter.try_send_ack(session_key="s1", chat_id="chat-1")

    assert sent is True
    assert adapter.sent_messages == []
