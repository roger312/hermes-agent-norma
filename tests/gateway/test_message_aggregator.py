"""Unit tests for ``gateway.message_aggregator``."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import List

import pytest

from gateway.message_aggregator import (
    DEFAULT_WINDOW_SECONDS,
    MAX_BUFFERED_MESSAGES,
    MAX_WINDOW_SECONDS,
    MessageAggregator,
)


@dataclass
class SessionSource:
    chat_id: str = "chat-1"
    user_id: str = "user-1"


@dataclass
class MockEvent:
    text: str = ""
    source: SessionSource = field(default_factory=SessionSource)
    media_urls: List[str] = field(default_factory=list)
    media_types: List[str] = field(default_factory=list)


def make_event(
    text: str,
    *,
    chat_id: str = "chat-1",
    media_urls: List[str] | None = None,
) -> MockEvent:
    return MockEvent(
        text=text,
        source=SessionSource(chat_id=chat_id),
        media_urls=list(media_urls or []),
    )


@pytest.mark.asyncio
async def test_single_message_flushes_without_wrapping() -> None:
    aggregator = MessageAggregator(window_seconds=0.05)
    results: list[MockEvent] = []

    async def capture(event: MockEvent) -> None:
        results.append(event)

    await aggregator.submit(make_event("hello"), "s1", capture)
    await asyncio.sleep(0.1)

    assert len(results) == 1
    assert results[0].text == "hello"


@pytest.mark.asyncio
async def test_rapid_messages_merge_into_structured_context() -> None:
    aggregator = MessageAggregator(window_seconds=0.05)
    results: list[MockEvent] = []

    async def capture(event: MockEvent) -> None:
        results.append(event)

    await aggregator.submit(make_event("first"), "s1", capture)
    await asyncio.sleep(0.01)
    await aggregator.submit(make_event("second"), "s1", capture)
    await asyncio.sleep(0.01)
    await aggregator.submit(make_event("third"), "s1", capture)
    await asyncio.sleep(0.1)

    assert len(results) == 1
    assert "<user-context>" in results[0].text
    assert "[Message 1] first" in results[0].text
    assert "[Message 2] second" in results[0].text
    assert "[Message 3] third" in results[0].text


@pytest.mark.asyncio
async def test_media_urls_are_merged_across_events() -> None:
    aggregator = MessageAggregator(window_seconds=0.05)
    results: list[MockEvent] = []

    async def capture(event: MockEvent) -> None:
        results.append(event)

    await aggregator.submit(make_event("caption 1", media_urls=["a.jpg"]), "s1", capture)
    await aggregator.submit(make_event("caption 2", media_urls=["b.jpg"]), "s1", capture)
    await asyncio.sleep(0.1)

    assert len(results) == 1
    assert results[0].media_urls == ["a.jpg", "b.jpg"]


@pytest.mark.asyncio
async def test_sessions_are_buffered_independently() -> None:
    aggregator = MessageAggregator(window_seconds=0.05)
    results_a: list[MockEvent] = []
    results_b: list[MockEvent] = []

    async def capture_a(event: MockEvent) -> None:
        results_a.append(event)

    async def capture_b(event: MockEvent) -> None:
        results_b.append(event)

    await aggregator.submit(make_event("a1", chat_id="chat-a"), "session-a", capture_a)
    await aggregator.submit(make_event("b1", chat_id="chat-b"), "session-b", capture_b)
    await asyncio.sleep(0.1)

    assert [event.text for event in results_a] == ["a1"]
    assert [event.text for event in results_b] == ["b1"]


@pytest.mark.asyncio
async def test_max_buffer_size_forces_immediate_flush() -> None:
    aggregator = MessageAggregator(window_seconds=10.0)
    results: list[MockEvent] = []

    async def capture(event: MockEvent) -> None:
        results.append(event)

    for index in range(MAX_BUFFERED_MESSAGES - 1):
        await aggregator.submit(make_event(f"msg-{index}"), "s1", capture)

    assert results == []

    await aggregator.submit(make_event("final"), "s1", capture)

    assert len(results) == 1
    assert "final" in results[0].text


@pytest.mark.asyncio
async def test_cancel_all_clears_pending_buffers() -> None:
    aggregator = MessageAggregator(window_seconds=10.0)

    async def capture(_event: MockEvent) -> None:
        raise AssertionError("cancel_all should prevent callbacks from firing")

    await aggregator.submit(make_event("hello"), "s1", capture)
    await aggregator.submit(make_event("world"), "s1", capture)
    assert aggregator.get_pending_count("s1") == 2

    aggregator.cancel_all()
    await asyncio.sleep(0.05)

    assert aggregator.get_pending_count("s1") == 0


def test_window_bounds_are_clamped() -> None:
    assert MessageAggregator().window_seconds == DEFAULT_WINDOW_SECONDS
    assert MessageAggregator(window_seconds=99.0).window_seconds == MAX_WINDOW_SECONDS
    assert MessageAggregator(window_seconds=-1.0).window_seconds == 0.0
