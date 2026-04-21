"""Aggregate rapid successive messages into a single structured turn."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

DEFAULT_WINDOW_SECONDS = 2.0
MAX_WINDOW_SECONDS = 10.0
MAX_BUFFERED_MESSAGES = 20


@dataclass
class _BufferedSession:
    events: List[Any] = field(default_factory=list)
    flush_task: Optional[asyncio.Task] = None
    callback: Optional[Callable[[Any], Awaitable[Any]]] = None
    created_at: float = field(default_factory=time.monotonic)


class MessageAggregator:
    """Buffer messages per session and flush them after a quiet window."""

    def __init__(self, window_seconds: float = DEFAULT_WINDOW_SECONDS):
        self._window = min(max(window_seconds, 0.0), MAX_WINDOW_SECONDS)
        self._buffers: Dict[str, _BufferedSession] = {}

    @property
    def window_seconds(self) -> float:
        return self._window

    @window_seconds.setter
    def window_seconds(self, value: float) -> None:
        self._window = min(max(value, 0.0), MAX_WINDOW_SECONDS)

    async def submit(
        self,
        event: Any,
        session_key: str,
        callback: Callable[[Any], Awaitable[Any]],
    ) -> None:
        """Buffer an event and flush it after the quiet window expires."""
        buffered = self._buffers.get(session_key)
        if buffered is None:
            buffered = _BufferedSession(callback=callback)
            self._buffers[session_key] = buffered

        buffered.events.append(event)
        buffered.callback = callback

        if len(buffered.events) >= MAX_BUFFERED_MESSAGES:
            await self._flush(session_key)
            return

        if buffered.flush_task and not buffered.flush_task.done():
            buffered.flush_task.cancel()

        buffered.flush_task = asyncio.create_task(self._delayed_flush(session_key))

    async def _delayed_flush(self, session_key: str) -> None:
        try:
            await asyncio.sleep(self._window)
            await self._flush(session_key)
        except asyncio.CancelledError:
            return

    async def _flush(self, session_key: str) -> None:
        buffered = self._buffers.pop(session_key, None)
        if not buffered or not buffered.events:
            return

        merged = self._merge_events(buffered.events)
        if buffered.callback:
            try:
                await buffered.callback(merged)
            except Exception:
                logger.exception(
                    "[MessageAggregator] callback error for session %s",
                    session_key[:30],
                )

    def _merge_events(self, events: List[Any]) -> Any:
        """Merge a batch of events into the last event while preserving metadata."""
        if len(events) == 1:
            return events[0]

        text_parts: List[str] = []
        media_urls: List[str] = []
        media_types: List[str] = []

        for index, event in enumerate(events, start=1):
            text = getattr(event, "text", "")
            if text:
                text_parts.append(f"[Message {index}] {text}")
            event_media_urls = getattr(event, "media_urls", None) or []
            event_media_types = getattr(event, "media_types", None) or []
            media_urls.extend(event_media_urls)
            media_types.extend(event_media_types)

        structured_text = (
            "<user-context>\n"
            "[System note: The following messages arrived in rapid succession "
            "from the same user. Treat them as parts of one coherent input.]\n\n"
            + "\n\n".join(text_parts)
            + "\n</user-context>"
        )

        merged = events[-1]
        if hasattr(merged, "text"):
            merged.text = structured_text
        if hasattr(merged, "media_urls"):
            merged.media_urls = media_urls
        if hasattr(merged, "media_types"):
            merged.media_types = media_types

        logger.info(
            "Aggregated %d messages (total %d chars, %d media)",
            len(events),
            len(structured_text),
            len(media_urls),
        )
        return merged

    def cancel_all(self) -> None:
        """Cancel all pending flush tasks and clear every buffer."""
        for buffered in self._buffers.values():
            if buffered.flush_task and not buffered.flush_task.done():
                buffered.flush_task.cancel()
        self._buffers.clear()

    def get_pending_count(self, session_key: str) -> int:
        buffered = self._buffers.get(session_key)
        return len(buffered.events) if buffered else 0
