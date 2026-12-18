"""Authoritative SQLite store (BEGIN IMMEDIATE, WAL for file-backed DBs) with real UNIQUE constraints & fencing tokens."""

from __future__ import annotations

import sqlite3
import threading
import time
from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class DeviceRecord:
    device_id: str
    sn: str
    device_secret: str
    enabled: bool
    key_version: int


@dataclass(slots=True)
class AcquireSlotResult:
    outcome: str  # CREATED | IDEMPOTENT_HIT | DEVICE_BUSY | PARAM_MISMATCH
    turn_id: str | None = None
    session_id: str | None = None
    owner_node: str | None = None
    owner_version: int = 0
    turn_status: str | None = None
    final_text: str | None = None
    active_turn_id: str | None = None
    reclaimed_turn_id: str | None = None


class AuthoritativeStore:
    """Single-node authoritative storage mapping production sharded DB + FOR UPDATE.

    SQLite does not support `SELECT ... FOR UPDATE`; we use `BEGIN IMMEDIATE` + WAL mode
    (guarded by an in-process RLock for single-connection thread safety) to achieve
    equivalent atomic write serialization and real UNIQUE constraints.
    """

    def __init__(self, db_path: str = ":memory:", node_id: str = "node-1") -> None:
        self.db_path = db_path
        self.node_id = node_id
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            db_path,
            check_same_thread=False,
            isolation_level=None,  # explicit BEGIN IMMEDIATE / COMMIT / ROLLBACK
        )
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            if self.db_path != ":memory:":
                cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA busy_timeout=5000;")
            cur.execute("PRAGMA foreign_keys=ON;")
            cur.executescript(
                """
                CREATE TABLE IF NOT EXISTS devices (
                    device_id TEXT PRIMARY KEY,
                    sn TEXT NOT NULL,
                    device_secret TEXT NOT NULL,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    key_version INTEGER NOT NULL DEFAULT 1
                );

                CREATE TABLE IF NOT EXISTS device_slot (
                    device_id TEXT PRIMARY KEY,
                    active_turn_id TEXT,
                    owner_node TEXT,
                    owner_version INTEGER NOT NULL DEFAULT 0,
                    hard_expire_at REAL NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS asr_turn (
                    turn_id TEXT PRIMARY KEY,
                    device_id TEXT NOT NULL,
                    request_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    codec INTEGER NOT NULL,
                    sample_rate INTEGER NOT NULL,
                    channels INTEGER NOT NULL,
                    frame_duration_ms INTEGER NOT NULL,
                    owner_node TEXT NOT NULL,
                    owner_version INTEGER NOT NULL,
                    attempt_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    error_code TEXT,
                    final_text TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    UNIQUE(device_id, request_id)
                );

                CREATE TABLE IF NOT EXISTS asr_result (
                    turn_id TEXT PRIMARY KEY,
                    device_id TEXT NOT NULL,
                    text TEXT NOT NULL,
                    attempt_id TEXT NOT NULL,
                    owner_version INTEGER NOT NULL,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS dialogue_outbox (
                    turn_id TEXT PRIMARY KEY,
                    device_id TEXT NOT NULL,
                    text TEXT NOT NULL,
                    status TEXT NOT NULL,
                    command_id TEXT,
                    reply_text TEXT,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    updated_at REAL NOT NULL
                );
                """
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def register_device(
        self,
        device_id: str,
        sn: str,
        device_secret: str,
        *,
        enabled: bool = True,
        key_version: int = 1,
    ) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                cur.execute(
                    """
                    INSERT INTO devices(device_id, sn, device_secret, enabled, key_version)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(device_id) DO UPDATE SET
                        sn=excluded.sn,
                        device_secret=excluded.device_secret,
                        enabled=excluded.enabled,
                        key_version=excluded.key_version
                    """,
                    (device_id, sn, device_secret, 1 if enabled else 0, key_version),
                )
                cur.execute(
                    """
                    INSERT OR IGNORE INTO device_slot(device_id, active_turn_id, owner_node, owner_version, hard_expire_at)
                    VALUES (?, NULL, NULL, 0, 0)
                    """,
                    (device_id,),
                )
                cur.execute("COMMIT")
            except Exception:
                cur.execute("ROLLBACK")
                raise

    def get_device(self, device_id: str) -> DeviceRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT device_id, sn, device_secret, enabled, key_version FROM devices WHERE device_id = ?",
                (device_id,),
            ).fetchone()
            if row is None:
                return None
            return DeviceRecord(
                device_id=row["device_id"],
                sn=row["sn"],
                device_secret=row["device_secret"],
                enabled=bool(row["enabled"]),
                key_version=int(row["key_version"]),
            )

    def acquire_turn_slot(
        self,
        *,
        device_id: str,
        request_id: str,
        new_turn_id: str,
        session_id: str,
        codec: int,
        sample_rate: int,
        channels: int,
        frame_duration_ms: int,
        attempt_id: str,
        hard_ttl_sec: float = 45.0,
    ) -> AcquireSlotResult:
        """Atomically acquire device slot for a new turn or return idempotent hit / DEVICE_BUSY."""
        now = time.time()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                cur.execute(
                    """
                    INSERT OR IGNORE INTO device_slot(device_id, active_turn_id, owner_node, owner_version, hard_expire_at)
                    VALUES (?, NULL, NULL, 0, 0)
                    """,
                    (device_id,),
                )
                slot = cur.execute(
                    "SELECT active_turn_id, owner_node, owner_version, hard_expire_at FROM device_slot WHERE device_id = ?",
                    (device_id,),
                ).fetchone()

                # Branch 1: idempotent check on UNIQUE(device_id, request_id)
                existing_turn = cur.execute(
                    """
                    SELECT turn_id, session_id, codec, sample_rate, channels, frame_duration_ms,
                           owner_node, owner_version, status, final_text
                    FROM asr_turn
                    WHERE device_id = ? AND request_id = ?
                    """,
                    (device_id, request_id),
                ).fetchone()
                if existing_turn is not None:
                    params_match = (
                        existing_turn["codec"] == codec
                        and existing_turn["sample_rate"] == sample_rate
                        and existing_turn["channels"] == channels
                        and existing_turn["frame_duration_ms"] == frame_duration_ms
                    )
                    cur.execute("COMMIT")
                    if not params_match:
                        return AcquireSlotResult(outcome="PARAM_MISMATCH")
                    # DB does NOT store in-memory nextSeq; caller queries owner_node for active turns
                    return AcquireSlotResult(
                        outcome="IDEMPOTENT_HIT",
                        turn_id=existing_turn["turn_id"],
                        session_id=existing_turn["session_id"],
                        owner_node=existing_turn["owner_node"],
                        owner_version=int(existing_turn["owner_version"]),
                        turn_status=existing_turn["status"],
                        final_text=existing_turn["final_text"],
                    )

                active_turn_id = slot["active_turn_id"]
                hard_expire_at = float(slot["hard_expire_at"])
                owner_version = int(slot["owner_version"])

                # Branch 2: another active turn is still valid -> STRICT mode returns DEVICE_BUSY
                if active_turn_id is not None and hard_expire_at > now:
                    cur.execute("COMMIT")
                    return AcquireSlotResult(
                        outcome="DEVICE_BUSY",
                        active_turn_id=active_turn_id,
                    )

                # Branch 3: reclaim expired stale turn if present
                reclaimed_turn_id: str | None = None
                if active_turn_id is not None:
                    reclaimed_turn_id = active_turn_id
                    cur.execute(
                        """
                        UPDATE asr_turn
                        SET status = 'EXPIRED',
                            error_code = COALESCE(error_code, 'TURN_EXPIRED'),
                            updated_at = ?
                        WHERE turn_id = ? AND status NOT IN ('COMPLETED', 'FAILED', 'EXPIRED')
                        """,
                        (now, active_turn_id),
                    )

                # Branch 4: atomically occupy slot and increment fencing token owner_version
                new_version = owner_version + 1
                cur.execute(
                    """
                    INSERT INTO asr_turn(
                        turn_id, device_id, request_id, session_id,
                        codec, sample_rate, channels, frame_duration_ms,
                        owner_node, owner_version, attempt_id, status,
                        error_code, final_text, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'CREATED', NULL, NULL, ?, ?)
                    """,
                    (
                        new_turn_id,
                        device_id,
                        request_id,
                        session_id,
                        codec,
                        sample_rate,
                        channels,
                        frame_duration_ms,
                        self.node_id,
                        new_version,
                        attempt_id,
                        now,
                        now,
                    ),
                )
                cur.execute(
                    """
                    UPDATE device_slot
                    SET active_turn_id = ?, owner_node = ?, owner_version = ?, hard_expire_at = ?
                    WHERE device_id = ?
                    """,
                    (new_turn_id, self.node_id, new_version, now + hard_ttl_sec, device_id),
                )
                cur.execute("COMMIT")
                return AcquireSlotResult(
                    outcome="CREATED",
                    turn_id=new_turn_id,
                    session_id=session_id,
                    owner_node=self.node_id,
                    owner_version=new_version,
                    turn_status="CREATED",
                    reclaimed_turn_id=reclaimed_turn_id,
                )
            except Exception:
                cur.execute("ROLLBACK")
                raise

    def finalize_turn_atomic(
        self,
        *,
        device_id: str,
        turn_id: str,
        owner_version: int,
        attempt_id: str,
        final_text: str,
    ) -> bool:
        """Single-transaction final result commit (unique turnId) + outbox insert + fenced slot release."""
        now = time.time()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                slot = cur.execute(
                    "SELECT active_turn_id, owner_version FROM device_slot WHERE device_id = ?",
                    (device_id,),
                ).fetchone()
                if (
                    slot is None
                    or slot["active_turn_id"] != turn_id
                    or int(slot["owner_version"]) != owner_version
                ):
                    cur.execute("ROLLBACK")
                    return False

                # Real PRIMARY KEY uniqueness check on turn_id
                cur.execute(
                    """
                    INSERT INTO asr_result(turn_id, device_id, text, attempt_id, owner_version, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (turn_id, device_id, final_text, attempt_id, owner_version, now),
                )

                # Only enqueue non-empty utterances to dialogue outbox
                if final_text.strip():
                    cur.execute(
                        """
                        INSERT INTO dialogue_outbox(turn_id, device_id, text, status, command_id, reply_text, attempts, updated_at)
                        VALUES (?, ?, ?, 'PENDING', NULL, NULL, 0, ?)
                        """,
                        (turn_id, device_id, final_text, now),
                    )

                cur.execute(
                    "UPDATE asr_turn SET status = 'COMPLETED', final_text = ?, updated_at = ? WHERE turn_id = ?",
                    (final_text, now, turn_id),
                )
                cur.execute(
                    """
                    UPDATE device_slot
                    SET active_turn_id = NULL, hard_expire_at = 0
                    WHERE device_id = ? AND active_turn_id = ? AND owner_version = ?
                    """,
                    (device_id, turn_id, owner_version),
                )
                cur.execute("COMMIT")
                return True
            except sqlite3.IntegrityError:
                cur.execute("ROLLBACK")
                return False
            except Exception:
                cur.execute("ROLLBACK")
                raise

    def release_slot_if_owner(
        self,
        *,
        device_id: str,
        turn_id: str,
        owner_version: int,
        new_status: str,
        error_code: str | None = None,
    ) -> bool:
        """Fenced slot release: stale owner_version can never evict a newer turn."""
        now = time.time()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                cur.execute(
                    """
                    UPDATE asr_turn
                    SET status = ?,
                        error_code = COALESCE(?, error_code),
                        updated_at = ?
                    WHERE turn_id = ? AND owner_version = ? AND status NOT IN ('COMPLETED', 'FAILED', 'EXPIRED')
                    """,
                    (new_status, error_code, now, turn_id, owner_version),
                )
                cur.execute(
                    """
                    UPDATE device_slot
                    SET active_turn_id = NULL, hard_expire_at = 0
                    WHERE device_id = ? AND active_turn_id = ? AND owner_version = ?
                    """,
                    (device_id, turn_id, owner_version),
                )
                released = cur.rowcount > 0
                cur.execute("COMMIT")
                return released
            except Exception:
                cur.execute("ROLLBACK")
                raise

    def claim_outbox_for_delivery(self, *, turn_id: str, command_id: str) -> bool:
        """Atomically claim a PENDING outbox row (PENDING -> IN_FLIGHT) before external RPC.

        Fast-Path and background compensation share this single atomic DB claim so
        non-idempotent downstreams persist IN_FLIGHT before calling out.
        """
        now = time.time()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                cur.execute(
                    """
                    UPDATE dialogue_outbox
                    SET status = 'IN_FLIGHT',
                        command_id = COALESCE(command_id, ?),
                        attempts = attempts + 1,
                        updated_at = ?
                    WHERE turn_id = ? AND status = 'PENDING'
                    """,
                    (command_id, now, turn_id),
                )
                claimed = cur.rowcount > 0
                cur.execute("COMMIT")
                return claimed
            except Exception:
                cur.execute("ROLLBACK")
                raise

    def update_outbox_status(
        self,
        *,
        turn_id: str,
        status: str,
        command_id: str | None = None,
        reply_text: str | None = None,
        expected_status: str | None = "IN_FLIGHT",
    ) -> bool:
        """Update outbox row guarded by expected_status (default IN_FLIGHT) to prevent stale overwrites."""
        now = time.time()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                if expected_status is not None:
                    cur.execute(
                        """
                        UPDATE dialogue_outbox
                        SET status = ?,
                            command_id = COALESCE(?, command_id),
                            reply_text = COALESCE(?, reply_text),
                            updated_at = ?
                        WHERE turn_id = ? AND status = ?
                        """,
                        (status, command_id, reply_text, now, turn_id, expected_status),
                    )
                else:
                    cur.execute(
                        """
                        UPDATE dialogue_outbox
                        SET status = ?,
                            command_id = COALESCE(?, command_id),
                            reply_text = COALESCE(?, reply_text),
                            updated_at = ?
                        WHERE turn_id = ?
                        """,
                        (status, command_id, reply_text, now, turn_id),
                    )
                updated = cur.rowcount > 0
                cur.execute("COMMIT")
                return updated
            except Exception:
                cur.execute("ROLLBACK")
                raise

    def get_turn(self, turn_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM asr_turn WHERE turn_id = ?", (turn_id,)).fetchone()
            return dict(row) if row is not None else None

    def get_result(self, turn_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM asr_result WHERE turn_id = ?", (turn_id,)).fetchone()
            return dict(row) if row is not None else None

    def get_outbox(self, turn_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM dialogue_outbox WHERE turn_id = ?", (turn_id,)).fetchone()
            return dict(row) if row is not None else None

    def list_slots(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM device_slot ORDER BY device_id").fetchall()
            return [dict(r) for r in rows]
