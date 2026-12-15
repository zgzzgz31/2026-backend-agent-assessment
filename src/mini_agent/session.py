"""Multi-session management with isolated turns, summaries, state, and optional JSON persistence."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from .types import ToolInteraction, Turn, utc_now_iso

_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_\-]")


def normalize_session_id(session_id: str) -> str:
    """Strip whitespace and reject empty session identifiers."""
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("session_id must be a non-empty string.")
    return session_id.strip()


@dataclass
class Session:
    """An isolated conversation window with independent history, summary, and tool state."""

    session_id: str
    title: str = ""
    turns: list[Turn] = field(default_factory=list)
    summary: str = ""
    state: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)
    next_turn_id: int = 1

    def draft(self) -> Session:
        """Stage history edits. Existing turns and the turn-start state are read-only."""
        return replace(self, turns=list(self.turns))

    def add_turn(
        self,
        user_input: str,
        final_answer: str,
        tool_interactions: list[ToolInteraction] | None = None,
        thoughts: list[str] | None = None,
    ) -> Turn:
        turn = Turn(
            turn_id=self.next_turn_id,
            user_input=user_input,
            final_answer=final_answer,
            tool_interactions=list(tool_interactions or []),
            thoughts=list(thoughts or []),
        )
        self.next_turn_id += 1
        self.turns.append(turn)
        self.updated_at = utc_now_iso()
        return turn

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "title": self.title,
            "turns": [t.to_dict() for t in self.turns],
            "summary": self.summary,
            "state": self.state,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "next_turn_id": self.next_turn_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Session:
        turns = [Turn.from_dict(t) for t in data.get("turns", [])]
        max_turn_id = max((t.turn_id for t in turns), default=0)
        stored_next = int(data.get("next_turn_id", max_turn_id + 1))
        return cls(
            session_id=str(data["session_id"]),
            title=str(data.get("title", "")),
            turns=turns,
            summary=str(data.get("summary", "")),
            state=dict(data.get("state", {})),
            created_at=str(data.get("created_at", utc_now_iso())),
            updated_at=str(data.get("updated_at", utc_now_iso())),
            next_turn_id=max(stored_next, max_turn_id + 1),
        )


class SessionManager:
    """Manages multiple independent Session windows with optional JSON file persistence."""

    def __init__(self, storage_dir: str | Path | None = None) -> None:
        self._sessions: dict[str, Session] = {}
        self.storage_dir = Path(storage_dir) if storage_dir else None
        if self.storage_dir is not None:
            self.load_all()

    def create_session(self, session_id: str | None = None, title: str = "") -> Session:
        if session_id is None:
            sid = f"session_{uuid.uuid4().hex[:8]}"
        else:
            sid = normalize_session_id(session_id)
        if sid in self._sessions:
            raise ValueError(f"Session '{sid}' already exists.")
        session = Session(session_id=sid, title=title)
        self.save_session(session)
        self._sessions[sid] = session
        return session

    def get_session(self, session_id: str) -> Session:
        sid = normalize_session_id(session_id)
        if sid not in self._sessions:
            raise KeyError(f"Session '{sid}' does not exist.")
        return self._sessions[sid]

    def get_or_create(self, session_id: str, title: str = "") -> Session:
        sid = normalize_session_id(session_id)
        if sid in self._sessions:
            return self._sessions[sid]
        return self.create_session(session_id=sid, title=title)

    def has_session(self, session_id: str) -> bool:
        try:
            sid = normalize_session_id(session_id)
        except ValueError:
            return False
        return sid in self._sessions

    def list_sessions(self) -> list[Session]:
        return sorted(self._sessions.values(), key=lambda s: s.created_at)

    def delete_session(self, session_id: str) -> bool:
        sid = normalize_session_id(session_id)
        removed = self._sessions.pop(sid, None)
        if removed is None:
            return False
        if self.storage_dir is not None:
            path = self._session_file(sid)
            if path.exists():
                path.unlink()
        return True

    def commit_session(self, draft: Session) -> None:
        """Publish a staged change only after the atomic file replacement succeeds."""
        current = self.get_session(draft.session_id)
        self.save_session(draft)
        current.turns = draft.turns
        current.summary = draft.summary
        current.state = draft.state
        current.next_turn_id = draft.next_turn_id
        current.updated_at = draft.updated_at

    def save_session(self, session: Session) -> None:
        if self.storage_dir is None:
            return
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        path = self._session_file(session.session_id)
        payload = json.dumps(session.to_dict(), ensure_ascii=False, indent=2)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.storage_dir,
                prefix=".tmp_session_",
                suffix=".json",
                delete=False,
            ) as fh:
                tmp_path = Path(fh.name)
                fh.write(payload)
            os.replace(tmp_path, path)
            tmp_path = None
        finally:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    def load_all(self) -> None:
        if self.storage_dir is None or not self.storage_dir.is_dir():
            return
        for file_path in sorted(self.storage_dir.glob("*.json")):
            if file_path.name.startswith(".tmp_session_"):
                continue
            try:
                raw = json.loads(file_path.read_text(encoding="utf-8"))
                session = Session.from_dict(raw)
                self._sessions[session.session_id] = session
            except Exception:
                # Skip corrupt files without breaking other sessions
                continue

    def _session_file(self, session_id: str) -> Path:
        assert self.storage_dir is not None
        sid = normalize_session_id(session_id)
        digest = hashlib.sha256(sid.encode("utf-8")).hexdigest()[:12]
        safe_prefix = _SAFE_ID_RE.sub("_", sid).strip("_")[:40] or "session"
        return self.storage_dir / f"{safe_prefix}_{digest}.json"
