"""Integration tests for message aggregation and instant ack wiring."""

from __future__ import annotations

import asyncio
import time
from typing import Any, Dict, Optional

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.message_aggregator import MessageAggregator
from gateway.platforms.base import (
    BasePlatformAdapter,
    MessageEvent,
    MessageType,
    SendResult,
)
from gateway.session import SessionSource


class DummyGatewayAdapter(BasePlatformAdapter):
    def __init__(self) -> None:
        super().__init__(PlatformConfig(enabled=True, extra={}), Platform.WEIXIN)
        self.sent_messages: list[dict[str, Any]] = []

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
        self.sent_messages.append(
            {
                "chat_id": chat_id,
                "content": content,
                "reply_to": reply_to,
                "metadata": metadata,
                "sent_at": time.monotonic(),
            }
        )
        return SendResult(success=True, message_id=f"msg-{len(self.sent_messages)}")

    async def get_chat_info(self, chat_id: str) -> Dict[str, Any]:
        return {"chat_id": chat_id, "name": chat_id, "type": "dm"}


def make_event(text: str, *, chat_id: str = "chat-1", index: int = 1) -> MessageEvent:
    return MessageEvent(
        text=text,
        message_type=MessageType.TEXT,
        source=SessionSource(
            platform=Platform.WEIXIN,
            chat_id=chat_id,
            chat_type="dm",
            user_id="user-1",
        ),
        message_id=f"user-msg-{index}",
    )


@pytest.mark.asyncio
async def test_handle_message_aggregates_rapid_text_messages() -> None:
    adapter = DummyGatewayAdapter()
    adapter.set_message_aggregator(MessageAggregator(window_seconds=0.05))

    handled: list[str] = []
    handled_event = asyncio.Event()

    async def handler(event: MessageEvent) -> None:
        handled.append(event.text)
        handled_event.set()
        return None

    adapter.set_message_handler(handler)

    await adapter.handle_message(make_event("first", index=1))
    await asyncio.sleep(0.01)
    await adapter.handle_message(make_event("second", index=2))

    await asyncio.wait_for(handled_event.wait(), timeout=1.0)

    assert len(handled) == 1
    assert "<user-context>" in handled[0]
    assert "[Message 1] first" in handled[0]
    assert "[Message 2] second" in handled[0]


@pytest.mark.asyncio
async def test_instant_ack_is_sent_before_aggregated_handler_runs() -> None:
    adapter = DummyGatewayAdapter()
    adapter.set_message_aggregator(MessageAggregator(window_seconds=0.05))
    adapter.set_ack_config(enabled=True, template="Received", cooldown=30.0)

    handled_at: list[float] = []
    handled_event = asyncio.Event()

    async def handler(event: MessageEvent) -> None:
        handled_at.append(time.monotonic())
        handled_event.set()
        return None

    adapter.set_message_handler(handler)

    await adapter.handle_message(make_event("hello"))

    await asyncio.wait_for(handled_event.wait(), timeout=1.0)

    assert adapter.sent_messages, "expected an ack to be sent before the handler runs"
    assert adapter.sent_messages[0]["content"] == "Received"
    assert adapter.sent_messages[0]["sent_at"] <= handled_at[0]
