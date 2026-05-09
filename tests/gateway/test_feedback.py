import json
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import yaml

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import MessageEvent
from gateway.session import SessionEntry, SessionSource, build_session_key


def _make_source() -> SessionSource:
    return SessionSource(
        platform=Platform.TELEGRAM,
        user_id="u1",
        chat_id="c1",
        user_name="tester",
        chat_type="dm",
    )


def _make_event(text: str) -> MessageEvent:
    return MessageEvent(text=text, source=_make_source(), message_id="m1")


def _make_session_entry() -> SessionEntry:
    source = _make_source()
    return SessionEntry(
        session_key=build_session_key(source),
        session_id="sess-1",
        created_at=datetime.now(),
        updated_at=datetime.now(),
        platform=source.platform,
        chat_type=source.chat_type,
    )


def _make_runner(tmp_path, monkeypatch):
    from gateway.feedback import FeedbackManager
    from gateway.run import GatewayRunner

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(
        platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="***")}
    )
    runner.feedback_manager = FeedbackManager()
    adapter = MagicMock()
    adapter.send = AsyncMock()
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner._voice_mode = {}
    runner.hooks = SimpleNamespace(emit=AsyncMock(), loaded_hooks=False)

    session_entry = _make_session_entry()
    runner.session_store = MagicMock()
    runner.session_store.get_or_create_session.return_value = session_entry
    runner.session_store.load_transcript.return_value = []
    runner.session_store.has_any_sessions.return_value = True
    runner.session_store.append_to_transcript = MagicMock()
    runner.session_store.rewrite_transcript = MagicMock()
    runner.session_store.update_session = MagicMock()
    runner._running_agents = {}
    runner._running_agents_ts = {}
    runner._pending_messages = {}
    runner._pending_approvals = {}
    runner._busy_ack_ts = {}
    runner._update_prompt_pending = {}
    runner._draining = False
    runner._session_db = None
    runner._reasoning_config = None
    runner._provider_routing = {}
    runner._fallback_model = None
    runner._show_reasoning = False
    runner._is_user_authorized = lambda _source: True
    runner._set_session_env = lambda _context: None
    runner._should_send_voice_reply = lambda *_args, **_kwargs: False
    runner._send_voice_reply = AsyncMock()
    runner._capture_gateway_honcho_if_configured = lambda *args, **kwargs: None
    runner._emit_gateway_run_progress = AsyncMock()
    runner._clear_restart_failure_count = lambda *_args, **_kwargs: None
    runner._get_guild_id = lambda *_args, **_kwargs: None
    runner._prepare_inbound_message_text = AsyncMock(
        side_effect=lambda event, **_kwargs: event.text
    )
    return runner


def test_feedback_store_appends_jsonl_record(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    from gateway.feedback import FeedbackManager

    manager = FeedbackManager()
    source = _make_source()
    entry = _make_session_entry()

    result = manager.record_command_feedback(
        event=_make_event("/feedback 5 very useful"),
        source=source,
        session_entry=entry,
        session_key=entry.session_key,
    )

    assert "Thanks" in result.message
    feedback_file = tmp_path / "feedback" / "feedback.jsonl"
    records = [json.loads(line) for line in feedback_file.read_text().splitlines()]
    assert len(records) == 1
    assert records[0]["rating"] == 5
    assert records[0]["comment"] == "very useful"
    assert records[0]["source"] == "command"
    assert records[0]["platform"] == "telegram"
    assert records[0]["session_id"] == "sess-1"


@pytest.mark.asyncio
async def test_feedback_command_records_feedback_without_agent_call(tmp_path, monkeypatch):
    import gateway.run as gateway_run

    runner = _make_runner(tmp_path, monkeypatch)
    runner._run_agent = AsyncMock(
        side_effect=AssertionError("/feedback leaked through to the agent")
    )
    monkeypatch.setattr(
        gateway_run, "_resolve_runtime_agent_kwargs", lambda: {"api_key": "***"}
    )

    result = await runner._handle_message(_make_event("/feedback 5 very useful"))

    assert "Thanks" in result
    runner._run_agent.assert_not_called()
    records = [
        json.loads(line)
        for line in (tmp_path / "feedback" / "feedback.jsonl").read_text().splitlines()
    ]
    assert records[0]["rating"] == 5
    assert records[0]["comment"] == "very useful"


@pytest.mark.asyncio
async def test_feedback_command_without_args_returns_guidance(tmp_path, monkeypatch):
    import gateway.run as gateway_run

    runner = _make_runner(tmp_path, monkeypatch)
    runner._run_agent = AsyncMock(
        side_effect=AssertionError("/feedback help leaked through to the agent")
    )
    monkeypatch.setattr(
        gateway_run, "_resolve_runtime_agent_kwargs", lambda: {"api_key": "***"}
    )

    result = await runner._handle_message(_make_event("/feedback"))

    assert "Usage" in result
    assert "/feedback 5" in result
    runner._run_agent.assert_not_called()


@pytest.mark.asyncio
async def test_pending_feedback_reply_is_captured_without_agent_call(tmp_path, monkeypatch):
    import gateway.run as gateway_run

    runner = _make_runner(tmp_path, monkeypatch)
    entry = _make_session_entry()
    runner.feedback_manager.mark_prompt_pending(
        source=_make_source(),
        session_entry=entry,
        session_key=entry.session_key,
        user_excerpt="review my plan",
        assistant_excerpt="Looks good overall.",
        message_id="m0",
    )
    runner._run_agent = AsyncMock(
        side_effect=AssertionError("feedback prompt reply leaked through to agent")
    )
    monkeypatch.setattr(
        gateway_run, "_resolve_runtime_agent_kwargs", lambda: {"api_key": "***"}
    )

    result = await runner._handle_message(_make_event("4 missed one item"))

    assert "Thanks" in result
    runner._run_agent.assert_not_called()
    records = [
        json.loads(line)
        for line in (tmp_path / "feedback" / "feedback.jsonl").read_text().splitlines()
    ]
    assert records[0]["rating"] == 4
    assert records[0]["comment"] == "missed one item"
    assert records[0]["source"] == "prompt_reply"
    assert records[0]["user_excerpt"] == "review my plan"
    assert records[0]["assistant_excerpt"] == "Looks good overall."


def test_auto_prompt_is_disabled_by_default(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    from gateway.feedback import FeedbackManager

    manager = FeedbackManager()
    prompt = manager.build_post_turn_prompt(
        source=_make_source(),
        session_entry=_make_session_entry(),
        session_key=build_session_key(_make_source()),
        user_excerpt="input",
        assistant_excerpt="output",
        message_id="m1",
    )

    assert prompt is None


def test_auto_prompt_can_be_enabled_from_config(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "feedback": {
                    "auto_prompt": {
                        "enabled": True,
                        "cooldown_seconds": 0,
                        "max_prompts_per_session": 2,
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    from gateway.feedback import FeedbackManager

    manager = FeedbackManager()
    prompt = manager.build_post_turn_prompt(
        source=_make_source(),
        session_entry=_make_session_entry(),
        session_key=build_session_key(_make_source()),
        user_excerpt="input",
        assistant_excerpt="output",
        message_id="m1",
    )

    assert prompt is not None
    assert "/feedback 5" in prompt
    assert "1-5" in prompt


def test_feedback_command_appears_in_gateway_help():
    from hermes_cli.commands import gateway_help_lines

    assert "/feedback" in "\n".join(gateway_help_lines())
