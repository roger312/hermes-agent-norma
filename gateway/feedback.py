"""Channel-agnostic feedback capture for gateway conversations."""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import yaml

from hermes_constants import get_hermes_home
from utils import atomic_json_write


_STORE_LOCK = threading.Lock()


@dataclass
class FeedbackConfig:
    auto_prompt_enabled: bool = False
    prompt_template: str = (
        "\n\n---\n"
        "How useful was this response? Reply with `1-5` plus optional comments, "
        "or use `/feedback 5 your comments` anytime."
    )
    cooldown_seconds: float = 86400.0
    max_prompts_per_session: int = 1

    @classmethod
    def load(cls) -> "FeedbackConfig":
        path = get_hermes_home() / "config.yaml"
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except (FileNotFoundError, OSError, yaml.YAMLError):
            return cls()
        if not isinstance(data, dict):
            return cls()
        feedback = data.get("feedback") or {}
        if not isinstance(feedback, dict):
            return cls()
        auto_prompt = feedback.get("auto_prompt") or {}
        if not isinstance(auto_prompt, dict):
            auto_prompt = {}
        return cls(
            auto_prompt_enabled=bool(auto_prompt.get("enabled", False)),
            prompt_template=str(
                auto_prompt.get("template") or cls.prompt_template
            ),
            cooldown_seconds=float(auto_prompt.get("cooldown_seconds", 86400.0)),
            max_prompts_per_session=int(
                auto_prompt.get("max_prompts_per_session", 1)
            ),
        )


@dataclass
class FeedbackRecord:
    id: str
    timestamp: str
    platform: str
    chat_id: Optional[str]
    chat_type: Optional[str]
    user_id: Optional[str]
    user_name: Optional[str]
    thread_id: Optional[str]
    session_key: str
    session_id: str
    message_id: Optional[str]
    rating: int
    comment: str
    source: str
    raw_text: str
    user_excerpt: str = ""
    assistant_excerpt: str = ""


@dataclass
class FeedbackResult:
    recorded: bool
    message: str


class FeedbackStore:
    def __init__(self, root: Optional[Path] = None):
        self.root = root or get_hermes_home() / "feedback"
        self.records_path = self.root / "feedback.jsonl"
        self.state_path = self.root / "pending_feedback.json"

    def append(self, record: FeedbackRecord) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        line = json.dumps(asdict(record), ensure_ascii=False, sort_keys=True)
        with _STORE_LOCK:
            with self.records_path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
                f.flush()
                os.fsync(f.fileno())

    def load_state(self) -> dict[str, Any]:
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, OSError, json.JSONDecodeError):
            return {"sessions": {}}
        if not isinstance(data, dict):
            return {"sessions": {}}
        sessions = data.get("sessions")
        if not isinstance(sessions, dict):
            data["sessions"] = {}
        return data

    def save_state(self, state: dict[str, Any]) -> None:
        atomic_json_write(self.state_path, state)


class FeedbackManager:
    def __init__(self, store: Optional[FeedbackStore] = None):
        self.store = store or FeedbackStore()

    def record_command_feedback(
        self,
        *,
        event,
        source,
        session_entry,
        session_key: str,
    ) -> FeedbackResult:
        args = event.get_command_args().strip()
        parsed = self._parse_feedback_text(args)
        if parsed is None:
            return FeedbackResult(recorded=False, message=self.usage_text())
        rating, comment = parsed
        self._append_record(
            event=event,
            source=source,
            session_entry=session_entry,
            session_key=session_key,
            rating=rating,
            comment=comment,
            record_source="command",
            raw_text=args,
        )
        return FeedbackResult(
            recorded=True,
            message="Thanks for the feedback. I saved it locally for future use.",
        )

    def record_pending_reply(
        self,
        *,
        event,
        source,
        session_entry,
        session_key: str,
    ) -> Optional[FeedbackResult]:
        state = self.store.load_state()
        pending = (state.get("sessions") or {}).get(session_key, {}).get("pending")
        if not pending:
            return None
        parsed = self._parse_feedback_text((event.text or "").strip())
        if parsed is None:
            return None
        rating, comment = parsed
        self._append_record(
            event=event,
            source=source,
            session_entry=session_entry,
            session_key=session_key,
            rating=rating,
            comment=comment,
            record_source="prompt_reply",
            raw_text=event.text or "",
            user_excerpt=str(pending.get("user_excerpt") or ""),
            assistant_excerpt=str(pending.get("assistant_excerpt") or ""),
            message_id=pending.get("message_id") or event.message_id,
        )
        state["sessions"].setdefault(session_key, {})["pending"] = None
        self.store.save_state(state)
        return FeedbackResult(
            recorded=True,
            message="Thanks for the feedback. I saved it locally for future use.",
        )

    def build_post_turn_prompt(
        self,
        *,
        source,
        session_entry,
        session_key: str,
        user_excerpt: str,
        assistant_excerpt: str,
        message_id: Optional[str],
    ) -> Optional[str]:
        config = FeedbackConfig.load()
        if not config.auto_prompt_enabled:
            return None
        state = self.store.load_state()
        sessions = state.setdefault("sessions", {})
        session_state = sessions.setdefault(session_key, {})
        prompt_count = int(session_state.get("prompt_count", 0) or 0)
        if prompt_count >= config.max_prompts_per_session:
            return None
        last_prompt_at = float(session_state.get("last_prompt_at", 0) or 0)
        if last_prompt_at and time.time() - last_prompt_at < config.cooldown_seconds:
            return None
        self.mark_prompt_pending(
            source=source,
            session_entry=session_entry,
            session_key=session_key,
            user_excerpt=user_excerpt,
            assistant_excerpt=assistant_excerpt,
            message_id=message_id,
            state=state,
        )
        return config.prompt_template

    def mark_prompt_pending(
        self,
        *,
        source,
        session_entry,
        session_key: str,
        user_excerpt: str,
        assistant_excerpt: str,
        message_id: Optional[str],
        state: Optional[dict[str, Any]] = None,
    ) -> None:
        state = state or self.store.load_state()
        sessions = state.setdefault("sessions", {})
        session_state = sessions.setdefault(session_key, {})
        session_state["prompt_count"] = int(session_state.get("prompt_count", 0) or 0) + 1
        session_state["last_prompt_at"] = time.time()
        session_state["pending"] = {
            "platform": source.platform.value if source.platform else "",
            "session_id": session_entry.session_id,
            "message_id": message_id,
            "user_excerpt": self._truncate(user_excerpt),
            "assistant_excerpt": self._truncate(assistant_excerpt),
        }
        self.store.save_state(state)

    def usage_text(self) -> str:
        return (
            "Usage: `/feedback 5 your comments`.\n"
            "Use a rating from 1-5, followed by optional suggestions or error details."
        )

    def _append_record(
        self,
        *,
        event,
        source,
        session_entry,
        session_key: str,
        rating: int,
        comment: str,
        record_source: str,
        raw_text: str,
        user_excerpt: str = "",
        assistant_excerpt: str = "",
        message_id: Optional[str] = None,
    ) -> None:
        record = FeedbackRecord(
            id=uuid.uuid4().hex,
            timestamp=datetime.now().isoformat(),
            platform=source.platform.value if source.platform else "",
            chat_id=getattr(source, "chat_id", None),
            chat_type=getattr(source, "chat_type", None),
            user_id=getattr(source, "user_id", None),
            user_name=getattr(source, "user_name", None),
            thread_id=getattr(source, "thread_id", None),
            session_key=session_key,
            session_id=session_entry.session_id,
            message_id=message_id or getattr(event, "message_id", None),
            rating=rating,
            comment=comment,
            source=record_source,
            raw_text=raw_text,
            user_excerpt=self._truncate(user_excerpt),
            assistant_excerpt=self._truncate(assistant_excerpt),
        )
        self.store.append(record)

    def _parse_feedback_text(self, text: str) -> Optional[tuple[int, str]]:
        parts = (text or "").strip().split(maxsplit=1)
        if not parts:
            return None
        try:
            rating = int(parts[0])
        except ValueError:
            return None
        if rating < 1 or rating > 5:
            return None
        comment = parts[1].strip() if len(parts) > 1 else ""
        return rating, comment

    def _truncate(self, text: str, limit: int = 500) -> str:
        text = text or ""
        return text if len(text) <= limit else text[:limit]
