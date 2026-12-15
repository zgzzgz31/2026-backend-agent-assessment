"""Unit tests for SessionManager isolation, switching, and JSON file persistence."""

from __future__ import annotations

from pathlib import Path
import pytest

from mini_agent.session import SessionManager
from mini_agent.types import ToolCall, ToolInteraction, ToolResult


def test_session_manager_lifecycle_and_isolation() -> None:
    mgr = SessionManager()
    s1 = mgr.create_session("window_1", title="天气与待办")
    s2 = mgr.create_session("window_2", title="周报与待办")

    s1.add_turn("查天气", "上海小雨")
    s1.state["todos"] = [{"id": 1, "title": "带伞", "done": False}]

    s2.add_turn("写周报", "周报草稿已完成")
    s2.state["todos"] = [{"id": 1, "title": "交周报", "done": False}]

    assert len(mgr.list_sessions()) == 2
    assert mgr.get_session("window_1").turns[0].user_input == "查天气"
    assert mgr.get_session("window_2").turns[0].user_input == "写周报"
    assert mgr.get_session("window_1").state != mgr.get_session("window_2").state

    with pytest.raises(ValueError, match="already exists"):
        mgr.create_session("window_1")

    assert mgr.delete_session("window_2") is True
    assert mgr.has_session("window_2") is False
    assert mgr.has_session("window_1") is True


def test_session_manager_json_persistence_roundtrip(tmp_path: Path) -> None:
    mgr1 = SessionManager(storage_dir=tmp_path)
    s1 = mgr1.create_session("win1", title="Weather")
    s1.summary = "Earlier user checked Beijing weather."
    s1.state["todos"] = [{"id": 1, "title": "Pack umbrella", "done": False}]
    s1.add_turn(
        "Check Shanghai weather",
        "It is raining in Shanghai.",
        tool_interactions=[
            ToolInteraction(
                call=ToolCall(id="c1", name="weather", arguments={"city": "Shanghai"}),
                result=ToolResult(tool_call_id="c1", name="weather", output='{"ok": true}'),
            )
        ],
        thoughts=["Call weather tool for Shanghai."],
    )
    mgr1.save_session(s1)

    # Write a corrupt JSON file alongside to ensure load_all skips it safely
    (tmp_path / "corrupt.json").write_text("{not valid json", encoding="utf-8")

    # Reload from disk in a brand-new SessionManager
    mgr2 = SessionManager(storage_dir=tmp_path)
    reloaded = mgr2.get_session("win1")
    assert reloaded.title == "Weather"
    assert reloaded.summary == "Earlier user checked Beijing weather."
    assert reloaded.state["todos"] == [{"id": 1, "title": "Pack umbrella", "done": False}]
    assert len(reloaded.turns) == 1
    assert reloaded.turns[0].tool_interactions[0].call.name == "weather"
    assert reloaded.turns[0].thoughts == ["Call weather tool for Shanghai."]


def test_session_id_normalization_and_blank_rejection() -> None:
    mgr = SessionManager()
    s1 = mgr.get_or_create(" win1 ")
    s2 = mgr.get_or_create(" win1 ")
    assert s1 is s2
    assert s1.session_id == "win1"
    assert mgr.has_session(" win1 ") is True
    assert mgr.get_session(" win1 ") is s1
    assert mgr.delete_session(" win1 ") is True
    assert mgr.has_session("win1") is False

    for blank in ("", "   ", "\t\n"):
        with pytest.raises(ValueError, match="non-empty"):
            mgr.create_session(session_id=blank)
        with pytest.raises(ValueError, match="non-empty"):
            mgr.get_or_create(blank)


def test_non_ascii_and_case_variant_session_files_do_not_collide(tmp_path: Path) -> None:
    mgr1 = SessionManager(storage_dir=tmp_path)
    ids = ["天气", "周报", "Win1", "win1"]
    for sid in ids:
        s = mgr1.create_session(sid)
        s.add_turn(f"prompt for {sid}", f"answer for {sid}")
        s.state["todos"] = [{"id": 1, "title": f"todo_{sid}", "done": False}]
        mgr1.save_session(s)

    saved_files = [p for p in tmp_path.glob("*.json") if not p.name.startswith(".tmp_session_")]
    assert len(saved_files) == 4

    mgr2 = SessionManager(storage_dir=tmp_path)
    for sid in ids:
        reloaded = mgr2.get_session(sid)
        assert reloaded.turns[0].user_input == f"prompt for {sid}"
        assert reloaded.state["todos"][0]["title"] == f"todo_{sid}"


def test_session_from_dict_never_reuses_turn_ids_after_compaction() -> None:
    from mini_agent.session import Session

    raw = {
        "session_id": "compacted_legacy",
        "turns": [
            {
                "turn_id": 5,
                "user_input": "u5",
                "final_answer": "a5",
                "tool_interactions": [],
                "thoughts": [],
            }
        ],
    }
    restored = Session.from_dict(raw)
    new_turn = restored.add_turn("u6", "a6")
    assert new_turn.turn_id == 6
