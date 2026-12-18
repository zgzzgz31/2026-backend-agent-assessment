"""Core voice turn state machine, O(1) sliding reordering, backpressure, reconnect & monitor bus."""

from __future__ import annotations

import asyncio
import secrets
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Awaitable, Callable

from voice_gateway.asr_and_dialogue import (
    DialogueDeliveryAdapter,
    MockStreamingASRSession,
    decode_mock_payload,
)
from voice_gateway.buffers import InMemoryTTLCache, PendingWindow, RingBuffer
from voice_gateway.protocol import (
    CODEC_ID_TO_NAME,
    CODEC_NAME_TO_ID,
    MAX_FRAME_BYTES,
    AudioFrame,
    uuid7,
)
from voice_gateway.store import AuthoritativeStore


class TurnState(str, Enum):
    CREATED = "CREATED"
    STREAMING = "STREAMING"
    RECONNECTING = "RECONNECTING"
    FINALIZING = "FINALIZING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    EXPIRED = "EXPIRED"


TERMINAL_STATES = {TurnState.COMPLETED, TurnState.FAILED, TurnState.EXPIRED}


@dataclass
class GatewayConfig:
    node_id: str = "node-1"
    window_size: int = 10               # Pending[W]
    queue_capacity: int = 100           # RingBuffer[B]
    ack_batch_frames: int = 5           # Delayed cumulative ACK batch size
    delayed_ack_ms: int = 100           # Delayed ACK flush interval (ms)
    low_watermark_free_ratio: float = 0.5
    max_utterance_ms: int = 30_000
    hard_slot_ttl_sec: float = 45.0
    reconnect_grace_sec: float = 5.0
    frame_idle_timeout_sec: float = 3.0  # Inter-frame stall timeout during STREAMING (<=0 disables)
    gap_nack_retry_sec: float = 0.3
    gap_timeout_sec: float = 1.5
    vad_silence_threshold_ms: int = 600
    asr_write_delay_sec: float = 0.002
    asr_connect_delay_sec: float = 0.005
    asr_finish_delay_sec: float = 0.0
    asr_connect_timeout_sec: float = 5.0
    asr_write_timeout_sec: float = 5.0
    asr_finish_timeout_sec: float = 3.0
    max_asr_history: int = 500


@dataclass
class ConnectionHandle:
    conn_id: str
    device_id: str
    send_json: Callable[[dict[str, Any]], Awaitable[None]]
    token_exp: int = 0
    key_version: int = 0
    closed: bool = False

    async def safe_send(self, payload: dict[str, Any]) -> bool:
        if self.closed:
            return False
        try:
            await self.send_json(payload)
            return True
        except Exception:
            self.closed = True
            return False


class MonitorHub:
    """Broadcasts structured internal state events to read-only /ws/monitor viewers."""

    def __init__(self, max_history: int = 200) -> None:
        self._subscribers: set[Callable[[dict[str, Any]], Awaitable[None]]] = set()
        self.history: deque[dict[str, Any]] = deque(maxlen=max_history)

    def subscribe(self, cb: Callable[[dict[str, Any]], Awaitable[None]]) -> None:
        self._subscribers.add(cb)

    def unsubscribe(self, cb: Callable[[dict[str, Any]], Awaitable[None]]) -> None:
        self._subscribers.discard(cb)

    async def emit(self, event_type: str, data: dict[str, Any]) -> None:
        event = {
            "type": "MONITOR_EVENT",
            "event": event_type,
            "ts": round(time.time(), 3),
            "data": data,
        }
        self.history.append(event)
        stale: list[Callable[[dict[str, Any]], Awaitable[None]]] = []
        for cb in list(self._subscribers):
            try:
                await cb(event)
            except Exception:
                stale.append(cb)
        for cb in stale:
            self._subscribers.discard(cb)


@dataclass
class _PlayTarget:
    """Tracks the active connection waiting for an in-flight PLAY command for a completed turn."""

    conn: ConnectionHandle
    result_sent: bool = False
    pushed: bool = False


@dataclass
class TurnContext:
    turn_id: str
    device_id: str
    request_id: str
    session_id: str
    owner_version: int
    attempt_id: str
    codec: int
    sample_rate: int
    channels: int
    frame_duration_ms: int
    active_conn: ConnectionHandle
    epoch: int
    pending: PendingWindow
    audio_queue: RingBuffer[AudioFrame]
    asr: MockStreamingASRSession

    state: TurnState = TurnState.CREATED
    next_seq: int = 0
    sent_seq: int = -1
    max_seen_seq: int = -1
    last_seq: int | None = None
    cutoff_seq: int | None = None
    finish_reason: str | None = None
    truncated: bool = False
    stop_upload_notified: bool = False
    input_complete: bool = False
    frames_since_ack: int = 0
    backpressure_active: bool = False
    vad_silence_ms: int = 0
    has_speech: bool = False
    partial_text: str = ""
    final_text: str | None = None
    error_code: str | None = None
    created_mono: float = field(default_factory=time.monotonic)
    last_frame_mono: float = field(default_factory=time.monotonic)

    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    queue_not_empty: asyncio.Event = field(default_factory=asyncio.Event)

    # Managed timers & background writer task
    writer_task: asyncio.Task[None] | None = None
    delayed_ack_task: asyncio.Task[None] | None = None
    gap_timer_task: asyncio.Task[None] | None = None
    gap_timer_seq: int | None = None
    idle_timer_task: asyncio.Task[None] | None = None
    reconnect_timer_task: asyncio.Task[None] | None = None
    max_duration_task: asyncio.Task[None] | None = None

    def snapshot(self) -> dict[str, Any]:
        return {
            "turnId": self.turn_id,
            "turnShortId": f"{self.turn_id[:6]}..{self.turn_id[-6:]}",
            "deviceId": self.device_id,
            "requestId": self.request_id,
            "sessionId": self.session_id,
            "state": self.state.value,
            "epoch": self.epoch,
            "ownerVersion": self.owner_version,
            "attemptId": self.attempt_id,
            "codec": CODEC_ID_TO_NAME.get(self.codec, str(self.codec)),
            "nextSeq": self.next_seq,
            "ackSeq": self.next_seq - 1,
            "sentSeq": self.sent_seq,
            "maxSeenSeq": self.max_seen_seq,
            "lastSeq": self.last_seq,
            "cutoffSeq": self.cutoff_seq,
            "finishReason": self.finish_reason,
            "truncated": self.truncated,
            "inputComplete": self.input_complete,
            "backpressureActive": self.backpressure_active,
            "rwnd": self.audio_queue.free_slots(),
            "queueSize": len(self.audio_queue),
            "queueCapacity": self.audio_queue.capacity,
            "queueSeqs": self.audio_queue.snapshot_seqs(),
            "pendingCount": self.pending.count,
            "pendingSlots": self.pending.snapshot(self.next_seq),
            "partialText": self.partial_text,
            "finalText": self.final_text,
            "vadSilenceMs": self.vad_silence_ms,
        }


class TurnManager:
    """Manages active turns (HashMap<turnId, TurnContext>) with per-turn serial execution."""

    def __init__(
        self,
        store: AuthoritativeStore,
        cache: InMemoryTTLCache,
        dialogue_adapter: DialogueDeliveryAdapter,
        config: GatewayConfig | None = None,
        monitor: MonitorHub | None = None,
    ) -> None:
        self.store = store
        self.cache = cache
        self.dialogue_adapter = dialogue_adapter
        self.config = config or GatewayConfig()
        self.monitor = monitor or MonitorHub()

        # HashMap<turnId, TurnContext> -> O(1) lookup/insert/delete
        self.active_turns: dict[str, TurnContext] = {}
        # Secondary lookup for disconnect handling: conn_id -> turn_id (O(1))
        self._conn_to_turn: dict[str, str] = {}
        # Bounded history of ASR sessions for test & demo inspection
        self.asr_history: OrderedDict[str, MockStreamingASRSession] = OrderedDict()
        # Dynamic PLAY routing table for completed turns whose dialogue delivery is still in-flight
        self._play_targets: OrderedDict[str, _PlayTarget] = OrderedDict()
        self._max_play_targets: int = 10_000

    async def shutdown(self) -> None:
        for turn in list(self.active_turns.values()):
            self._cancel_all_timers(turn)
            self._cancel_task(turn.writer_task)
            await turn.asr.close()
        self.active_turns.clear()
        self._conn_to_turn.clear()
        self._play_targets.clear()

    def _set_play_target(self, turn_id: str, target: _PlayTarget) -> None:
        self._play_targets[turn_id] = target
        self._play_targets.move_to_end(turn_id)
        while len(self._play_targets) > self._max_play_targets:
            self._play_targets.popitem(last=False)

    async def _deliver_play_for_turn(self, turn_id: str, play_msg: dict[str, Any]) -> bool:
        """Push PLAY to the latest active connection bound to turn_id."""
        target = self._play_targets.get(turn_id)
        if target is None or target.pushed or not target.result_sent or target.conn.closed:
            return False
        target.pushed = True
        ok = await target.conn.safe_send(play_msg)
        if not ok:
            target.pushed = False
        return ok

    def _cancel_task(self, task: asyncio.Task[None] | None) -> None:
        """Cancel a managed task safely without ever self-cancelling the running coroutine."""
        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()

    def _cancel_all_timers(self, turn: TurnContext) -> None:
        self._cancel_task(turn.delayed_ack_task)
        turn.delayed_ack_task = None
        self._cancel_task(turn.gap_timer_task)
        turn.gap_timer_task = None
        turn.gap_timer_seq = None
        self._cancel_task(turn.idle_timer_task)
        turn.idle_timer_task = None
        self._cancel_task(turn.reconnect_timer_task)
        turn.reconnect_timer_task = None
        self._cancel_task(turn.max_duration_task)
        turn.max_duration_task = None

    @staticmethod
    def _terminal_resume_error_code(status: str, error_code: str | None) -> str:
        if status == "FAILED" and error_code and (
            error_code == "TURN_STREAM_LOST" or error_code.startswith("ASR_")
        ):
            return "TURN_STREAM_LOST"
        return "TURN_EXPIRED"

    def _release_lost_stream_in_db(self, device_id: str, turn_id: str, owner_version: int) -> None:
        self.store.release_slot_if_owner(
            device_id=device_id,
            turn_id=turn_id,
            owner_version=owner_version,
            new_status="FAILED",
            error_code="TURN_STREAM_LOST",
        )
        self.cache.delete(f"turn:route:{turn_id}")

    async def _cleanup_reclaimed_local_turn(self, turn_id: str) -> None:
        old_turn = self.active_turns.get(turn_id)
        if old_turn is None:
            return
        async with old_turn.lock:
            if old_turn.state not in TERMINAL_STATES:
                old_turn.state = TurnState.EXPIRED
                old_turn.error_code = old_turn.error_code or "TURN_EXPIRED"
            old_turn.pending.clear()
            self._cancel_all_timers(old_turn)
            self._cancel_task(old_turn.writer_task)
            if self._conn_to_turn.get(old_turn.active_conn.conn_id) == old_turn.turn_id:
                self._conn_to_turn.pop(old_turn.active_conn.conn_id, None)
            self.active_turns.pop(old_turn.turn_id, None)
            self.cache.delete(f"turn:route:{old_turn.turn_id}")
        await old_turn.asr.close()

    def get_state_snapshot(self) -> dict[str, Any]:
        return {
            "slots": self.store.list_slots(),
            "activeTurns": {tid: t.snapshot() for tid, t in self.active_turns.items()},
        }

    def _validate_conn_auth_for_new_turn(self, conn: ConnectionHandle) -> str | None:
        """Re-check token expiration and device revocation before opening a new turn."""
        if conn.token_exp > 0 and time.time() >= conn.token_exp:
            return "TOKEN_EXPIRED"
        device = self.store.get_device(conn.device_id)
        if device is None or not device.enabled:
            return "DEVICE_REVOKED"
        if conn.key_version > 0 and device.key_version != conn.key_version:
            return "DEVICE_REVOKED"
        return None

    # ------------------------------------------------------------------
    # START / RESUME / END / CANCEL / DISCONNECT
    # ------------------------------------------------------------------

    async def handle_start(self, conn: ConnectionHandle, msg: dict[str, Any]) -> None:
        auth_err = self._validate_conn_auth_for_new_turn(conn)
        if auth_err is not None:
            await conn.safe_send({"type": "ERROR", "code": auth_err, "message": "please re-authenticate"})
            return

        request_id = str(msg.get("requestId") or "").strip()
        if not request_id:
            await conn.safe_send({"type": "ERROR", "code": "INVALID_START", "message": "requestId required"})
            return

        audio = msg.get("audio")
        if audio is None:
            audio = {}
        if not isinstance(audio, dict):
            await conn.safe_send({"type": "ERROR", "code": "INVALID_AUDIO_PARAMS"})
            return

        codec_name = str(audio.get("codec", "OPUS")).upper()
        if codec_name not in CODEC_NAME_TO_ID:
            await conn.safe_send({"type": "ERROR", "code": "UNSUPPORTED_CODEC", "message": codec_name})
            return
        codec_id = CODEC_NAME_TO_ID[codec_name]

        try:
            raw_sr = audio.get("sampleRate", 16000)
            raw_ch = audio.get("channels", 1)
            raw_fd = audio.get("frameDurationMs", 20)
            if any(isinstance(v, bool) for v in (raw_sr, raw_ch, raw_fd)):
                raise ValueError("bool not allowed")
            sample_rate = int(raw_sr)
            channels = int(raw_ch)
            frame_duration_ms = int(raw_fd)
        except (TypeError, ValueError):
            await conn.safe_send({"type": "ERROR", "code": "INVALID_AUDIO_PARAMS"})
            return

        if frame_duration_ms <= 0 or sample_rate <= 0 or channels <= 0:
            await conn.safe_send({"type": "ERROR", "code": "INVALID_AUDIO_PARAMS"})
            return

        session_id = str(msg.get("sessionId") or f"sess_{secrets.token_hex(6)}")
        new_turn_id = str(uuid7())
        attempt_id = f"att_{secrets.token_hex(6)}"

        res = self.store.acquire_turn_slot(
            device_id=conn.device_id,
            request_id=request_id,
            new_turn_id=new_turn_id,
            session_id=session_id,
            codec=codec_id,
            sample_rate=sample_rate,
            channels=channels,
            frame_duration_ms=frame_duration_ms,
            attempt_id=attempt_id,
            hard_ttl_sec=self.config.hard_slot_ttl_sec,
        )

        if res.outcome == "PARAM_MISMATCH":
            await conn.safe_send(
                {"type": "ERROR", "code": "PARAM_MISMATCH", "message": "requestId reused with different audio params"}
            )
            return

        if res.outcome == "DEVICE_BUSY":
            await conn.safe_send(
                {
                    "type": "ERROR",
                    "code": "DEVICE_BUSY",
                    "activeTurnId": res.active_turn_id,
                    "message": "device already has an active ASR turn",
                }
            )
            await self.monitor.emit(
                "START_REJECTED_BUSY",
                {"deviceId": conn.device_id, "requestId": request_id, "activeTurnId": res.active_turn_id},
            )
            return

        if res.outcome == "IDEMPOTENT_HIT":
            assert res.turn_id is not None
            if res.turn_status in ("COMPLETED", "FAILED", "EXPIRED"):
                await conn.safe_send(
                    {
                        "type": "START_ACK",
                        "sessionId": res.session_id,
                        "turnId": res.turn_id,
                        "status": res.turn_status,
                        "finalText": res.final_text,
                        "idempotent": True,
                    }
                )
                return

            turn = self.active_turns.get(res.turn_id)
            if turn is None:
                # Re-check DB in case turn just transitioned to terminal
                latest = self.store.get_turn(res.turn_id)
                if latest and latest["status"] in ("COMPLETED", "FAILED", "EXPIRED"):
                    await conn.safe_send(
                        {
                            "type": "START_ACK",
                            "sessionId": latest["session_id"],
                            "turnId": latest["turn_id"],
                            "status": latest["status"],
                            "finalText": latest["final_text"],
                            "idempotent": True,
                        }
                    )
                    return
                if latest is not None:
                    self._release_lost_stream_in_db(conn.device_id, res.turn_id, int(latest["owner_version"]))
                await conn.safe_send({"type": "ERROR", "code": "TURN_STREAM_LOST", "turnId": res.turn_id})
                return

            stream_lost = False
            lost_snap: dict[str, Any] | None = None
            ack: dict[str, Any] | None = None
            snap: dict[str, Any] | None = None
            async with turn.lock:
                # TOCTOU guard: turn may have completed while acquiring lock
                if turn.state in TERMINAL_STATES:
                    ack = {
                        "type": "START_ACK",
                        "sessionId": turn.session_id,
                        "turnId": turn.turn_id,
                        "status": turn.state.value,
                        "finalText": turn.final_text,
                        "idempotent": True,
                    }
                elif turn.asr.closed:
                    _, lost_snap = self._transition_to_terminal_locked(
                        turn, TurnState.FAILED, error_code="TURN_STREAM_LOST"
                    )
                    stream_lost = True
                else:
                    if turn.active_conn.conn_id != conn.conn_id:
                        self._conn_to_turn.pop(turn.active_conn.conn_id, None)
                        turn.active_conn = conn
                        self._conn_to_turn[conn.conn_id] = turn.turn_id
                        turn.epoch += 1
                        self._cancel_task(turn.reconnect_timer_task)
                        turn.reconnect_timer_task = None
                        if turn.state == TurnState.RECONNECTING:
                            turn.state = (
                                TurnState.STREAMING
                                if (turn.next_seq > 0 or turn.pending.count > 0)
                                else TurnState.CREATED
                            )
                            turn.last_frame_mono = time.monotonic()
                            self._maybe_reschedule_gap_timer_locked(turn)
                            self._maybe_reschedule_idle_timer_locked(turn)

                    ack = {
                        "type": "START_ACK",
                        "sessionId": turn.session_id,
                        "turnId": turn.turn_id,
                        "epoch": turn.epoch,
                        "nextSeq": turn.next_seq,
                        "rwnd": turn.audio_queue.free_slots(),
                        "maxUtteranceMs": self.config.max_utterance_ms,
                        "idempotent": True,
                    }
                    snap = turn.snapshot()
            if stream_lost:
                await turn.asr.close()
                await conn.safe_send({"type": "ERROR", "code": "TURN_STREAM_LOST", "turnId": res.turn_id})
                if lost_snap is not None:
                    await self.monitor.emit("TURN_TERMINATED", {**lost_snap, "reason": "TURN_STREAM_LOST"})
                return
            if ack is not None:
                await conn.safe_send(ack)
            if snap is not None:
                await self.monitor.emit("START_IDEMPOTENT_HIT", snap)
            return

        # Outcome == CREATED
        assert res.turn_id is not None and res.session_id is not None
        if res.reclaimed_turn_id:
            await self._cleanup_reclaimed_local_turn(res.reclaimed_turn_id)

        asr_session = MockStreamingASRSession(
            turn_id=res.turn_id,
            attempt_id=attempt_id,
            owner_version=res.owner_version,
            write_delay_sec=self.config.asr_write_delay_sec,
            connect_delay_sec=self.config.asr_connect_delay_sec,
            finish_delay_sec=self.config.asr_finish_delay_sec,
        )
        turn = TurnContext(
            turn_id=res.turn_id,
            device_id=conn.device_id,
            request_id=request_id,
            session_id=res.session_id,
            owner_version=res.owner_version,
            attempt_id=attempt_id,
            codec=codec_id,
            sample_rate=sample_rate,
            channels=channels,
            frame_duration_ms=frame_duration_ms,
            active_conn=conn,
            epoch=1,
            pending=PendingWindow(self.config.window_size),
            audio_queue=RingBuffer(self.config.queue_capacity),
            asr=asr_session,
        )
        self.active_turns[turn.turn_id] = turn
        self._conn_to_turn[conn.conn_id] = turn.turn_id
        self.asr_history[turn.turn_id] = asr_session
        while len(self.asr_history) > self.config.max_asr_history:
            self.asr_history.popitem(last=False)
        self.cache.set(
            f"turn:route:{turn.turn_id}",
            {"node": self.config.node_id, "ownerVersion": turn.owner_version},
            ttl_sec=self.config.hard_slot_ttl_sec,
        )

        await conn.safe_send(
            {
                "type": "START_ACK",
                "sessionId": turn.session_id,
                "turnId": turn.turn_id,
                "epoch": turn.epoch,
                "nextSeq": 0,
                "rwnd": turn.audio_queue.free_slots(),
                "maxUtteranceMs": self.config.max_utterance_ms,
            }
        )

        turn.writer_task = asyncio.create_task(self._asr_writer_loop(turn))
        turn.max_duration_task = asyncio.create_task(self._max_utterance_watchdog(turn))
        await self.monitor.emit("TURN_CREATED", turn.snapshot())

    async def _replay_completed_result_and_play(self, conn: ConnectionHandle, turn_id: str, final_text: str) -> None:
        # Register new play target atomically (before any await) and inspect outbox so
        # in-flight dialogue replies route to this connection without missing or reordering PLAY.
        target = _PlayTarget(conn=conn, result_sent=False, pushed=False)
        self._set_play_target(turn_id, target)

        outbox = self.store.get_outbox(turn_id)
        play_msg: dict[str, Any] | None = None
        play_pending = False
        if outbox is not None and outbox["status"] in ("DELIVERED", "UNKNOWN") and outbox.get("reply_text"):
            target.pushed = True
            play_msg = {
                "type": "PLAY",
                "turnId": turn_id,
                "commandId": outbox["command_id"] or f"cmd_{turn_id}",
                "text": outbox["reply_text"],
                "fallback": outbox["status"] == "UNKNOWN",
                "resumedCompleted": True,
            }
        elif outbox is not None and outbox["status"] in ("PENDING", "IN_FLIGHT"):
            play_pending = True
        else:
            target.pushed = True

        result_msg: dict[str, Any] = {
            "type": "RESULT",
            "turnId": turn_id,
            "text": final_text,
            "resumedCompleted": True,
        }
        if play_pending:
            result_msg["playPending"] = True
        await conn.safe_send(result_msg)

        if play_msg is not None:
            target.result_sent = True
            await conn.safe_send(play_msg)
            return

        # Re-check outbox right after RESULT is sent in case dialogue completed during the send
        target.result_sent = True
        if play_pending and not target.pushed:
            latest = self.store.get_outbox(turn_id)
            if latest is not None and latest["status"] in ("DELIVERED", "UNKNOWN") and latest.get("reply_text"):
                target.pushed = True
                await conn.safe_send(
                    {
                        "type": "PLAY",
                        "turnId": turn_id,
                        "commandId": latest["command_id"] or f"cmd_{turn_id}",
                        "text": latest["reply_text"],
                        "fallback": latest["status"] == "UNKNOWN",
                        "resumedCompleted": True,
                    }
                )

    async def handle_resume(self, conn: ConnectionHandle, msg: dict[str, Any]) -> None:
        turn_id = str(msg.get("turnId") or "").strip()
        if not turn_id:
            await conn.safe_send({"type": "ERROR", "code": "INVALID_RESUME", "message": "turnId required"})
            return

        record = self.store.get_turn(turn_id)
        if record is None or record["device_id"] != conn.device_id:
            await conn.safe_send({"type": "ERROR", "code": "TURN_NOT_FOUND", "turnId": turn_id})
            return

        if record["status"] == "COMPLETED":
            await self._replay_completed_result_and_play(conn, turn_id, record["final_text"] or "")
            return

        if record["status"] in ("EXPIRED", "FAILED"):
            code = self._terminal_resume_error_code(record["status"], record.get("error_code"))
            await conn.safe_send({"type": "ERROR", "code": code, "turnId": turn_id})
            return

        turn = self.active_turns.get(turn_id)
        if turn is None:
            latest = self.store.get_turn(turn_id)
            if latest is None or latest["device_id"] != conn.device_id:
                await conn.safe_send({"type": "ERROR", "code": "TURN_NOT_FOUND", "turnId": turn_id})
                return
            if latest["status"] == "COMPLETED":
                await self._replay_completed_result_and_play(conn, turn_id, latest["final_text"] or "")
                return
            if latest["status"] in ("EXPIRED", "FAILED"):
                code = self._terminal_resume_error_code(latest["status"], latest.get("error_code"))
                await conn.safe_send({"type": "ERROR", "code": code, "turnId": turn_id})
                return
            # In-memory turn state lost (e.g. node restart) -> release DB slot immediately so user can re-speak
            self._release_lost_stream_in_db(conn.device_id, turn_id, int(latest["owner_version"]))
            await conn.safe_send({"type": "ERROR", "code": "TURN_STREAM_LOST", "turnId": turn_id})
            return

        completed_text: str | None = None
        error_code: str | None = None
        lost_snap: dict[str, Any] | None = None
        ack: dict[str, Any] | None = None
        stop_upload_msg: dict[str, Any] | None = None
        snap: dict[str, Any] | None = None

        async with turn.lock:
            if turn.state == TurnState.COMPLETED:
                completed_text = turn.final_text or ""
            elif turn.state in TERMINAL_STATES:
                error_code = self._terminal_resume_error_code(turn.state.value, turn.error_code)
            elif turn.asr.closed:
                _, lost_snap = self._transition_to_terminal_locked(
                    turn, TurnState.FAILED, error_code="TURN_STREAM_LOST"
                )
                error_code = "TURN_STREAM_LOST"
            else:
                self._conn_to_turn.pop(turn.active_conn.conn_id, None)
                turn.active_conn = conn
                self._conn_to_turn[conn.conn_id] = turn.turn_id
                turn.epoch += 1
                self._cancel_task(turn.reconnect_timer_task)
                turn.reconnect_timer_task = None
                if turn.state == TurnState.RECONNECTING:
                    turn.state = (
                        TurnState.STREAMING
                        if (turn.next_seq > 0 or turn.pending.count > 0)
                        else TurnState.CREATED
                    )
                    turn.last_frame_mono = time.monotonic()
                    self._maybe_reschedule_gap_timer_locked(turn)
                    self._maybe_reschedule_idle_timer_locked(turn)

                missing = (
                    []
                    if (turn.backpressure_active or turn.state == TurnState.FINALIZING)
                    else turn.pending.calc_missing_ranges(turn.next_seq, turn.last_seq)
                )
                ack = {
                    "type": "RESUME_ACK",
                    "turnId": turn.turn_id,
                    "epoch": turn.epoch,
                    "nextSeq": turn.next_seq,
                    "rwnd": turn.audio_queue.free_slots(),
                    "missingRanges": missing,
                }
                if turn.state == TurnState.FINALIZING:
                    ack["finalizing"] = True
                    stop_upload_msg = {"type": "STOP_UPLOAD", "turnId": turn.turn_id}
                    if turn.finish_reason is not None:
                        stop_upload_msg["reason"] = turn.finish_reason
                    if turn.cutoff_seq is not None:
                        stop_upload_msg["cutoffSeq"] = turn.cutoff_seq
                snap = turn.snapshot()

        if lost_snap is not None:
            await turn.asr.close()
        if completed_text is not None:
            await self._replay_completed_result_and_play(conn, turn_id, completed_text)
            return
        if error_code is not None:
            await conn.safe_send({"type": "ERROR", "code": error_code, "turnId": turn_id})
            if lost_snap is not None:
                await self.monitor.emit("TURN_TERMINATED", {**lost_snap, "reason": error_code})
            return
        if ack is not None:
            await conn.safe_send(ack)
        if stop_upload_msg is not None:
            await conn.safe_send(stop_upload_msg)
        if snap is not None:
            await self.monitor.emit("TURN_RESUMED", {**snap, "clientLastAckSeq": msg.get("lastAckSeq")})

    async def handle_disconnect(self, conn: ConnectionHandle) -> None:
        conn.closed = True
        turn_id = self._conn_to_turn.pop(conn.conn_id, None)
        if turn_id is None:
            return
        turn = self.active_turns.get(turn_id)
        if turn is None:
            return

        snap: dict[str, Any] | None = None
        async with turn.lock:
            if turn.active_conn.conn_id != conn.conn_id:
                return
            if turn.state in TERMINAL_STATES or turn.state == TurnState.FINALIZING:
                return
            turn.state = TurnState.RECONNECTING
            # Pause gap_timer & idle_timer during RECONNECTING so they never kill the reconnect grace period
            self._cancel_task(turn.gap_timer_task)
            turn.gap_timer_task = None
            turn.gap_timer_seq = None
            self._cancel_task(turn.idle_timer_task)
            turn.idle_timer_task = None
            self._cancel_task(turn.delayed_ack_task)
            turn.delayed_ack_task = None

            self._cancel_task(turn.reconnect_timer_task)
            turn.reconnect_timer_task = asyncio.create_task(self._reconnect_grace_watchdog(turn))
            snap = turn.snapshot()

        if snap is not None:
            await self.monitor.emit("TURN_RECONNECTING", snap)

    async def handle_end(self, conn: ConnectionHandle, msg: dict[str, Any]) -> None:
        turn_id = str(msg.get("turnId") or "").strip()
        last_seq = msg.get("lastSeq")
        if not turn_id or isinstance(last_seq, bool) or not isinstance(last_seq, int) or last_seq < 0:
            await conn.safe_send({"type": "ERROR", "code": "INVALID_END"})
            return

        turn = self.active_turns.get(turn_id)
        if turn is None:
            record = self.store.get_turn(turn_id)
            if record is not None and record["device_id"] == conn.device_id and record["status"] == "COMPLETED":
                await conn.safe_send({"type": "STOP_UPLOAD", "turnId": turn_id})
                return
            await conn.safe_send({"type": "ERROR", "code": "TURN_NOT_FOUND", "turnId": turn_id})
            return

        outgoing_msg: dict[str, Any] | None = None
        stop_upload_msg: dict[str, Any] | None = None
        snap: dict[str, Any] | None = None

        async with turn.lock:
            if turn.device_id != conn.device_id:
                outgoing_msg = {"type": "ERROR", "code": "TURN_NOT_FOUND", "turnId": turn_id}
            elif turn.active_conn.conn_id != conn.conn_id:
                outgoing_msg = {"type": "ERROR", "code": "STALE_EPOCH", "turnId": turn_id}
            elif turn.state in (TurnState.FINALIZING, *TERMINAL_STATES):
                stop_msg: dict[str, Any] = {"type": "STOP_UPLOAD", "turnId": turn_id}
                if turn.finish_reason is not None:
                    stop_msg["reason"] = turn.finish_reason
                if turn.cutoff_seq is not None:
                    stop_msg["cutoffSeq"] = turn.cutoff_seq
                outgoing_msg = stop_msg
            elif not self._register_end_once(turn, last_seq):
                outgoing_msg = {"type": "ERROR", "code": "CONFLICTING_END_SEQ", "turnId": turn_id}
            else:
                pushed, _ = self._drain_contiguous(turn)
                turn.frames_since_ack += pushed
                outgoing_msg = self._build_ack_and_reset_counters(turn)
                stop_upload_msg = self._pop_stop_upload_locked(turn)
                snap = turn.snapshot()

        if outgoing_msg is not None:
            await conn.safe_send(outgoing_msg)
        if stop_upload_msg is not None:
            await conn.safe_send(stop_upload_msg)
        if snap is not None:
            await self.monitor.emit("END_REGISTERED", snap)

    async def handle_cancel(self, conn: ConnectionHandle, msg: dict[str, Any]) -> None:
        turn_id = str(msg.get("turnId") or "").strip()
        turn = self.active_turns.get(turn_id)
        if turn is None:
            return
        cancel_conn: ConnectionHandle | None = None
        snap: dict[str, Any] | None = None
        async with turn.lock:
            if turn.device_id != conn.device_id or turn.active_conn.conn_id != conn.conn_id:
                return
            cancel_conn, snap = self._transition_to_terminal_locked(
                turn, TurnState.FAILED, error_code="CANCELLED"
            )
        if snap is None:
            return
        await turn.asr.close()
        if cancel_conn is not None:
            await cancel_conn.safe_send({"type": "ERROR", "code": "CANCELLED", "turnId": turn.turn_id})
        await self.monitor.emit("TURN_TERMINATED", {**snap, "reason": "CANCELLED"})

    # ------------------------------------------------------------------
    # Binary Audio Frame Path (reordering, deduplication, backpressure & VAD cutoff)
    # ------------------------------------------------------------------

    async def handle_audio_frame(self, conn: ConnectionHandle, frame: AudioFrame) -> None:
        turn = self.active_turns.get(frame.turn_id)
        if turn is None:
            record = self.store.get_turn(frame.turn_id)
            if record is not None and record["device_id"] == conn.device_id and record["status"] == "COMPLETED":
                await conn.safe_send({"type": "STOP_UPLOAD", "turnId": frame.turn_id})
                return
            await conn.safe_send({"type": "ERROR", "code": "TURN_NOT_FOUND", "turnId": frame.turn_id})
            return

        outgoing_msg: dict[str, Any] | None = None
        stop_upload_msg: dict[str, Any] | None = None
        monitor_event: tuple[str, dict[str, Any]] | None = None

        async with turn.lock:
            # 1. Device ownership, connection & epoch validation
            if turn.device_id != conn.device_id:
                outgoing_msg = {"type": "ERROR", "code": "TURN_NOT_FOUND", "turnId": frame.turn_id}
            elif frame.epoch != turn.epoch or conn.conn_id != turn.active_conn.conn_id:
                outgoing_msg = {
                    "type": "ERROR",
                    "code": "STALE_EPOCH",
                    "turnId": turn.turn_id,
                    "expectedEpoch": turn.epoch,
                    "gotEpoch": frame.epoch,
                }
                monitor_event = (
                    "STALE_EPOCH_REJECTED",
                    {"turnId": turn.turn_id, "gotEpoch": frame.epoch, "expectedEpoch": turn.epoch, "seq": frame.seq},
                )
            elif turn.state in (TurnState.FINALIZING, *TERMINAL_STATES):
                outgoing_msg = {"type": "STOP_UPLOAD", "turnId": turn.turn_id}
                if turn.finish_reason is not None:
                    outgoing_msg["reason"] = turn.finish_reason
                if turn.cutoff_seq is not None:
                    outgoing_msg["cutoffSeq"] = turn.cutoff_seq
            elif frame.codec != turn.codec or frame.payload_length > MAX_FRAME_BYTES:
                outgoing_msg = {"type": "ERROR", "code": "INVALID_FRAME", "turnId": turn.turn_id}
            elif not self._validate_timestamp(turn, frame.seq, frame.timestamp):
                outgoing_msg = {"type": "ERROR", "code": "INVALID_TIMESTAMP", "turnId": turn.turn_id}
            elif turn.last_seq is not None and frame.seq > turn.last_seq:
                outgoing_msg = {"type": "ERROR", "code": "SEQ_EXCEEDS_END", "turnId": turn.turn_id}
            # 2. Duplicate old frame
            elif frame.seq < turn.next_seq:
                outgoing_msg = self._build_ack_and_reset_counters(turn)
                monitor_event = ("DUPLICATE_FRAME_DROPPED", {**turn.snapshot(), "droppedSeq": frame.seq})
            # 3. Outside reordering window W
            elif frame.seq >= turn.next_seq + turn.pending.window_size:
                outgoing_msg = self._build_ack_and_reset_counters(turn)
                monitor_event = ("OUT_OF_WINDOW_REJECTED", {**turn.snapshot(), "rejectedSeq": frame.seq})
            # 4. Pre-validate end boundary WITHOUT mutating turn.last_seq yet
            elif frame.is_last and not self._can_register_end(turn, frame.seq):
                outgoing_msg = {"type": "ERROR", "code": "CONFLICTING_END_SEQ", "turnId": turn.turn_id}
            # 5. Put into Pending[W] or verify identical duplicate BEFORE mutating last_seq/state
            elif not turn.pending.put_or_verify_same(frame.seq, frame):
                outgoing_msg = {
                    "type": "ERROR",
                    "code": "CONFLICTING_DUPLICATE_FRAME",
                    "turnId": turn.turn_id,
                    "seq": frame.seq,
                }
            else:
                if turn.state == TurnState.CREATED:
                    turn.state = TurnState.STREAMING
                turn.last_frame_mono = time.monotonic()
                if frame.is_last:
                    turn.last_seq = frame.seq
                if frame.seq > turn.max_seen_seq:
                    turn.max_seen_seq = frame.seq

                # 6. Drain contiguous frames into RingBuffer[B]
                pushed, hit_backpressure = self._drain_contiguous(turn)
                turn.frames_since_ack += pushed
                stop_upload_msg = self._pop_stop_upload_locked(turn)
                self._maybe_reschedule_idle_timer_locked(turn)

                # 7. Delayed cumulative ACK vs immediate flush
                has_real_gap = turn.pending.has_real_gap(turn.next_seq)
                if (
                    hit_backpressure
                    or has_real_gap
                    or turn.input_complete
                    or turn.frames_since_ack >= self.config.ack_batch_frames
                ):
                    outgoing_msg = self._build_ack_and_reset_counters(turn)
                elif pushed > 0:
                    self._schedule_delayed_ack_once(turn)

                evt = (
                    "FRAME_BACKPRESSURE"
                    if hit_backpressure
                    else ("FRAME_OUT_OF_ORDER" if has_real_gap else "FRAME_ACCEPTED")
                )
                monitor_event = (evt, {**turn.snapshot(), "receivedSeq": frame.seq, "pushed": pushed})

        if outgoing_msg is not None:
            await conn.safe_send(outgoing_msg)
        if stop_upload_msg is not None:
            await conn.safe_send(stop_upload_msg)
        if monitor_event is not None:
            await self.monitor.emit(monitor_event[0], monitor_event[1])

    def _validate_timestamp(self, turn: TurnContext, seq: int, timestamp: int) -> bool:
        if timestamp < 0:
            return False
        expected = seq * turn.frame_duration_ms
        tolerance = max(200, turn.frame_duration_ms * 5)
        return abs(timestamp - expected) <= tolerance

    def _can_register_end(self, turn: TurnContext, end_seq: int) -> bool:
        if end_seq < turn.max_seen_seq:
            return False
        if turn.last_seq is not None:
            return turn.last_seq == end_seq
        return True

    def _register_end_once(self, turn: TurnContext, end_seq: int) -> bool:
        if not self._can_register_end(turn, end_seq):
            return False
        turn.last_seq = end_seq
        return True

    def _maybe_reschedule_gap_timer_locked(self, turn: TurnContext) -> None:
        if (
            not turn.input_complete
            and not turn.backpressure_active
            and turn.state not in (TurnState.RECONNECTING, TurnState.FINALIZING, *TERMINAL_STATES)
            and (turn.pending.has_real_gap(turn.next_seq) or turn.last_seq is not None)
        ):
            self._schedule_gap_timer_once(turn, turn.next_seq)

    def _maybe_reschedule_idle_timer_locked(self, turn: TurnContext) -> None:
        """Arm or pause inter-frame idle watchdog so stalled half-utterances expire instead of truncating."""
        self._cancel_task(turn.idle_timer_task)
        turn.idle_timer_task = None
        if (
            self.config.frame_idle_timeout_sec <= 0
            or turn.input_complete
            or turn.backpressure_active
            or turn.state != TurnState.STREAMING
        ):
            return

        expected_last_mono = turn.last_frame_mono

        async def _idle_watchdog() -> None:
            try:
                await asyncio.sleep(self.config.frame_idle_timeout_sec)
                expired_conn: ConnectionHandle | None = None
                expired_snap: dict[str, Any] | None = None
                async with turn.lock:
                    if (
                        turn.state != TurnState.STREAMING
                        or turn.input_complete
                        or turn.backpressure_active
                        or turn.last_frame_mono != expected_last_mono
                    ):
                        return
                    expired_conn, expired_snap = self._transition_to_terminal_locked(
                        turn, TurnState.EXPIRED, error_code="TURN_EXPIRED"
                    )
                if expired_snap is not None:
                    await turn.asr.close()
                    if expired_conn is not None:
                        await expired_conn.safe_send(
                            {"type": "ERROR", "code": "TURN_EXPIRED", "turnId": turn.turn_id}
                        )
                    await self.monitor.emit("TURN_TERMINATED", {**expired_snap, "reason": "FRAME_IDLE_TIMEOUT"})
            except asyncio.CancelledError:
                return

        turn.idle_timer_task = asyncio.create_task(_idle_watchdog())

    def _has_incomplete_gap_locked(self, turn: TurnContext) -> bool:
        """True if any known missing seq exists in Pending[W] or before declared last_seq."""
        if turn.pending.has_real_gap(turn.next_seq):
            return True
        if turn.last_seq is not None and turn.next_seq <= turn.last_seq:
            if turn.last_seq >= turn.next_seq + turn.pending.window_size:
                return True
            for seq in range(turn.next_seq, turn.last_seq + 1):
                if not turn.pending.contains(seq):
                    return True
        if turn.pending.count > 0:
            highest = turn.pending.highest_seq(turn.next_seq)
            if highest is not None:
                for seq in range(turn.next_seq, highest + 1):
                    if not turn.pending.contains(seq):
                        return True
        return False

    def _pop_stop_upload_locked(self, turn: TurnContext) -> dict[str, Any] | None:
        if (
            not turn.stop_upload_notified
            and turn.input_complete
            and turn.finish_reason in ("VAD_SILENCE", "MAX_UTTERANCE_MS")
        ):
            turn.stop_upload_notified = True
            msg: dict[str, Any] = {
                "type": "STOP_UPLOAD",
                "turnId": turn.turn_id,
                "reason": turn.finish_reason,
            }
            if turn.cutoff_seq is not None:
                msg["cutoffSeq"] = turn.cutoff_seq
            return msg
        return None

    def _drain_contiguous(self, turn: TurnContext) -> tuple[int, bool]:
        if turn.input_complete or turn.state in (TurnState.FINALIZING, *TERMINAL_STATES):
            return 0, False

        pushed = 0
        hit_backpressure = False

        while turn.pending.contains(turn.next_seq):
            if turn.cutoff_seq is not None and turn.next_seq > turn.cutoff_seq:
                break
            if turn.audio_queue.is_full():
                hit_backpressure = True
                turn.backpressure_active = True
                break
            frame = turn.pending.pop(turn.next_seq)
            turn.audio_queue.push(frame)
            turn.next_seq += 1
            pushed += 1
            turn.queue_not_empty.set()
            # P1-1 fix: mark backpressure immediately when queue becomes full on exact last slot
            if turn.audio_queue.is_full():
                hit_backpressure = True
                turn.backpressure_active = True
            self._on_ordered_audio_clock_tick(turn, frame)
            if turn.input_complete:
                break

        # P1-4 fix: cancel gap timer both when next_seq advances AND when missing seq arrives while queue is full
        if turn.gap_timer_seq is not None and (
            turn.next_seq > turn.gap_timer_seq
            or turn.pending.contains(turn.gap_timer_seq)
            or turn.backpressure_active
        ):
            self._cancel_task(turn.gap_timer_task)
            turn.gap_timer_task = None
            turn.gap_timer_seq = None

        if not turn.input_complete and turn.last_seq is not None and turn.next_seq == turn.last_seq + 1:
            self._mark_input_complete_once(turn, reason="END_BOUNDARY", cutoff_seq=turn.last_seq)
        else:
            self._maybe_reschedule_gap_timer_locked(turn)

        return pushed, hit_backpressure

    def _on_ordered_audio_clock_tick(self, turn: TurnContext, frame: AudioFrame) -> None:
        """Audio sample clock advances strictly on ordered frames (immune to network stalls)."""
        _, is_silence = decode_mock_payload(frame.payload, frame.seq)
        if is_silence:
            if turn.has_speech:
                turn.vad_silence_ms += turn.frame_duration_ms
                if turn.vad_silence_ms >= self.config.vad_silence_threshold_ms:
                    self._mark_input_complete_once(turn, reason="VAD_SILENCE", cutoff_seq=frame.seq)
        else:
            turn.has_speech = True
            turn.vad_silence_ms = 0

    def _mark_input_complete_once(
        self,
        turn: TurnContext,
        reason: str,
        *,
        cutoff_seq: int | None = None,
        truncated: bool = False,
    ) -> bool:
        if turn.input_complete:
            return False
        turn.input_complete = True
        turn.finish_reason = reason
        turn.truncated = truncated
        turn.cutoff_seq = cutoff_seq if cutoff_seq is not None else (turn.next_seq - 1)
        turn.state = TurnState.FINALIZING
        # Discard any future frames remaining in Pending[W] beyond cutoff_seq
        turn.pending.clear()
        self._cancel_task(turn.gap_timer_task)
        turn.gap_timer_task = None
        turn.gap_timer_seq = None
        self._cancel_task(turn.idle_timer_task)
        turn.idle_timer_task = None
        self._cancel_task(turn.delayed_ack_task)
        turn.delayed_ack_task = None
        self._cancel_task(turn.reconnect_timer_task)
        turn.reconnect_timer_task = None
        self._cancel_task(turn.max_duration_task)
        turn.max_duration_task = None
        turn.queue_not_empty.set()
        return True

    def _build_ack_and_reset_counters(self, turn: TurnContext) -> dict[str, Any]:
        self._cancel_task(turn.delayed_ack_task)
        turn.delayed_ack_task = None
        turn.frames_since_ack = 0
        rwnd = turn.audio_queue.free_slots()
        # Defensive invariant: any ACK advertising rwnd==0 MUST arm backpressure wakeup
        if rwnd == 0:
            turn.backpressure_active = True
            self._cancel_task(turn.idle_timer_task)
            turn.idle_timer_task = None
        missing = (
            []
            if turn.backpressure_active
            else turn.pending.calc_missing_ranges(turn.next_seq, turn.last_seq)
        )
        return {
            "type": "ACK",
            "turnId": turn.turn_id,
            "epoch": turn.epoch,
            "ackSeq": turn.next_seq - 1,
            "rwnd": rwnd,
            "missingRanges": missing,
        }

    # ------------------------------------------------------------------
    # Timers & Background ASR Writer Loop
    # ------------------------------------------------------------------

    def _schedule_delayed_ack_once(self, turn: TurnContext) -> None:
        if turn.delayed_ack_task is not None and not turn.delayed_ack_task.done():
            return

        async def _flush() -> None:
            try:
                await asyncio.sleep(self.config.delayed_ack_ms / 1000.0)
                ack: dict[str, Any] | None = None
                conn: ConnectionHandle | None = None
                async with turn.lock:
                    if turn.state in (TurnState.RECONNECTING, *TERMINAL_STATES) or turn.frames_since_ack == 0:
                        return
                    ack = self._build_ack_and_reset_counters(turn)
                    conn = turn.active_conn
                if ack and conn:
                    await conn.safe_send(ack)
            except asyncio.CancelledError:
                return

        turn.delayed_ack_task = asyncio.create_task(_flush())

    def _schedule_gap_timer_once(self, turn: TurnContext, expected_seq: int) -> None:
        if turn.gap_timer_task is not None and not turn.gap_timer_task.done() and turn.gap_timer_seq == expected_seq:
            return
        self._cancel_task(turn.gap_timer_task)
        turn.gap_timer_seq = expected_seq

        async def _watchdog() -> None:
            try:
                # Stage 1: retry NACK
                await asyncio.sleep(self.config.gap_nack_retry_sec)
                retry_ack: dict[str, Any] | None = None
                conn: ConnectionHandle | None = None
                async with turn.lock:
                    if (
                        turn.state in (TurnState.RECONNECTING, *TERMINAL_STATES)
                        or turn.backpressure_active
                        or turn.next_seq != expected_seq
                        or turn.pending.contains(expected_seq)
                        or turn.input_complete
                    ):
                        return
                    retry_ack = self._build_ack_and_reset_counters(turn)
                    conn = turn.active_conn
                if retry_ack and conn:
                    await conn.safe_send(retry_ack)

                # Stage 2: hard gap timeout
                remaining = max(0.01, self.config.gap_timeout_sec - self.config.gap_nack_retry_sec)
                await asyncio.sleep(remaining)
                should_fail = False
                async with turn.lock:
                    if (
                        turn.state not in (TurnState.RECONNECTING, *TERMINAL_STATES)
                        and not turn.backpressure_active
                        and turn.next_seq == expected_seq
                        and not turn.pending.contains(expected_seq)
                        and not turn.input_complete
                    ):
                        should_fail = True
                if should_fail:
                    await self._fail_and_cleanup_turn(turn, TurnState.FAILED, "AUDIO_GAP_TIMEOUT", notify=True)
            except asyncio.CancelledError:
                return

        turn.gap_timer_task = asyncio.create_task(_watchdog())

    async def _reconnect_grace_watchdog(self, turn: TurnContext) -> None:
        try:
            await asyncio.sleep(self.config.reconnect_grace_sec)
            should_expire = False
            async with turn.lock:
                if turn.state == TurnState.RECONNECTING:
                    should_expire = True
            if should_expire:
                await self._fail_and_cleanup_turn(turn, TurnState.EXPIRED, "TURN_EXPIRED", notify=False)
        except asyncio.CancelledError:
            return

    async def _max_utterance_watchdog(self, turn: TurnContext) -> None:
        try:
            await asyncio.sleep(self.config.max_utterance_ms / 1000.0)
            expired_conn: ConnectionHandle | None = None
            expired_snap: dict[str, Any] | None = None
            stop_upload_msg: dict[str, Any] | None = None
            active_conn: ConnectionHandle | None = None

            async with turn.lock:
                if turn.state in TERMINAL_STATES or turn.input_complete:
                    return
                has_gap = self._has_incomplete_gap_locked(turn)
                is_idle = (
                    self.config.frame_idle_timeout_sec > 0
                    and not turn.backpressure_active
                    and (time.monotonic() - turn.last_frame_mono) >= self.config.frame_idle_timeout_sec
                )
                # Expire without submitting to dialogue if disconnected, unstarted, missing frames, or stalled
                if turn.state != TurnState.STREAMING or turn.next_seq == 0 or has_gap or is_idle:
                    expired_conn, expired_snap = self._transition_to_terminal_locked(
                        turn, TurnState.EXPIRED, error_code="TURN_EXPIRED"
                    )
                else:
                    cutoff_seq = turn.next_seq - 1
                    self._mark_input_complete_once(
                        turn,
                        reason="MAX_UTTERANCE_MS",
                        cutoff_seq=cutoff_seq,
                        truncated=True,
                    )
                    stop_upload_msg = self._pop_stop_upload_locked(turn)
                    active_conn = turn.active_conn

            if expired_snap is not None:
                await turn.asr.close()
                if expired_conn is not None:
                    await expired_conn.safe_send({"type": "ERROR", "code": "TURN_EXPIRED", "turnId": turn.turn_id})
                await self.monitor.emit("TURN_TERMINATED", {**expired_snap, "reason": "TURN_EXPIRED"})
            elif stop_upload_msg is not None and active_conn is not None:
                await active_conn.safe_send(stop_upload_msg)
        except asyncio.CancelledError:
            return

    async def _asr_writer_loop(self, turn: TurnContext) -> None:
        try:
            await asyncio.wait_for(turn.asr.connect(), timeout=self.config.asr_connect_timeout_sec)

            while True:
                frame: AudioFrame | None = None
                cutoff_seq: int | None = None
                should_finish = False
                async with turn.lock:
                    if turn.state in TERMINAL_STATES:
                        return
                    frame = turn.audio_queue.pop()
                    cutoff_seq = turn.cutoff_seq
                    if frame is None:
                        if turn.input_complete:
                            should_finish = True
                        else:
                            turn.queue_not_empty.clear()

                if should_finish:
                    break

                if frame is None:
                    await turn.queue_not_empty.wait()
                    continue

                if cutoff_seq is not None and frame.seq > cutoff_seq:
                    continue

                partial = await asyncio.wait_for(
                    turn.asr.write_frame(frame), timeout=self.config.asr_write_timeout_sec
                )

                wake_ack: dict[str, Any] | None = None
                stop_upload_msg: dict[str, Any] | None = None
                partial_msg: dict[str, Any] | None = None
                conn: ConnectionHandle | None = None
                snap: dict[str, Any] | None = None

                async with turn.lock:
                    if turn.state in TERMINAL_STATES:
                        return
                    if frame.seq > turn.sent_seq:
                        turn.sent_seq = frame.seq
                    turn.partial_text = partial
                    conn = turn.active_conn

                    if not turn.input_complete:
                        pushed, _ = self._drain_contiguous(turn)
                        turn.frames_since_ack += pushed
                        stop_upload_msg = self._pop_stop_upload_locked(turn)
                        if (
                            not turn.input_complete
                            and turn.backpressure_active
                            and turn.audio_queue.free_ratio() >= self.config.low_watermark_free_ratio
                        ):
                            turn.backpressure_active = False
                            turn.last_frame_mono = time.monotonic()
                            self._maybe_reschedule_gap_timer_locked(turn)
                            self._maybe_reschedule_idle_timer_locked(turn)
                            wake_ack = self._build_ack_and_reset_counters(turn)

                    if partial:
                        partial_msg = {
                            "type": "PARTIAL",
                            "turnId": turn.turn_id,
                            "text": partial,
                            "sentSeq": turn.sent_seq,
                        }
                    snap = turn.snapshot()

                if wake_ack and conn:
                    await conn.safe_send(wake_ack)
                    await self.monitor.emit("BACKPRESSURE_RELEASED", snap or {})
                if stop_upload_msg and conn:
                    await conn.safe_send(stop_upload_msg)
                if partial_msg and conn:
                    await conn.safe_send(partial_msg)
                    await self.monitor.emit("ASR_PARTIAL", snap or {})

            segments = await asyncio.wait_for(
                turn.asr.finish_and_get_segments(), timeout=self.config.asr_finish_timeout_sec
            )
            await self.on_asr_final(
                turn_id=turn.turn_id,
                attempt_id=turn.attempt_id,
                owner_version=turn.owner_version,
                segments=segments,
            )
        except asyncio.CancelledError:
            return
        except asyncio.TimeoutError:
            notify = turn.state != TurnState.RECONNECTING
            await self._fail_and_cleanup_turn(turn, TurnState.FAILED, "ASR_TIMEOUT", notify=notify)
        except Exception as exc:
            notify = turn.state != TurnState.RECONNECTING
            await self._fail_and_cleanup_turn(turn, TurnState.FAILED, f"ASR_ERROR:{exc}", notify=notify)

    # ------------------------------------------------------------------
    # Finalization & Stale Callback Isolation
    # ------------------------------------------------------------------

    async def on_asr_final(
        self,
        *,
        turn_id: str,
        attempt_id: str,
        owner_version: int,
        segments: list[str],
    ) -> bool:
        """Commit finalized ASR text uniquely by turnId; filters stale attemptId / ownerVersion."""
        turn = self.active_turns.get(turn_id)
        if turn is None:
            await self.monitor.emit(
                "STALE_ASR_CALLBACK_IGNORED",
                {"turnId": turn_id, "attemptId": attempt_id, "reason": "turn_not_active"},
            )
            return False

        evicted_by_fencing = False
        async with turn.lock:
            if turn.state in TERMINAL_STATES:
                await self.monitor.emit(
                    "STALE_ASR_CALLBACK_IGNORED",
                    {"turnId": turn_id, "attemptId": attempt_id, "reason": "already_terminal"},
                )
                return False
            if attempt_id != turn.attempt_id or owner_version != turn.owner_version:
                await self.monitor.emit(
                    "STALE_ASR_CALLBACK_IGNORED",
                    {
                        "turnId": turn_id,
                        "gotAttemptId": attempt_id,
                        "expectedAttemptId": turn.attempt_id,
                        "gotOwnerVersion": owner_version,
                        "expectedOwnerVersion": turn.owner_version,
                    },
                )
                return False

            final_text = "".join(segments).strip()
            committed = self.store.finalize_turn_atomic(
                device_id=turn.device_id,
                turn_id=turn.turn_id,
                owner_version=turn.owner_version,
                attempt_id=turn.attempt_id,
                final_text=final_text,
            )
            if not committed:
                # P1-7 fix: fenced/expired owner must still clean up local memory & ASR handle!
                turn.state = TurnState.EXPIRED
                self._cancel_all_timers(turn)
                if self._conn_to_turn.get(turn.active_conn.conn_id) == turn.turn_id:
                    self._conn_to_turn.pop(turn.active_conn.conn_id, None)
                self.active_turns.pop(turn.turn_id, None)
                self.cache.delete(f"turn:route:{turn.turn_id}")
                evicted_by_fencing = True
            else:
                turn.final_text = final_text
                turn.state = TurnState.COMPLETED
                conn = turn.active_conn
                device_id = turn.device_id
                session_id = turn.session_id
                truncated = turn.truncated
                finish_reason = turn.finish_reason
                orig_target = _PlayTarget(conn=conn, result_sent=False, pushed=False)
                self._set_play_target(turn.turn_id, orig_target)
                self._cancel_all_timers(turn)
                if self._conn_to_turn.get(conn.conn_id) == turn.turn_id:
                    self._conn_to_turn.pop(conn.conn_id, None)
                self.active_turns.pop(turn.turn_id, None)
                self.cache.delete(f"turn:route:{turn.turn_id}")
                snap = turn.snapshot()

        if evicted_by_fencing:
            await turn.asr.close()
            await self.monitor.emit(
                "STALE_ASR_CALLBACK_IGNORED",
                {"turnId": turn_id, "attemptId": attempt_id, "reason": "db_fencing_or_unique_reject"},
            )
            return False

        await turn.asr.close()

        result_msg: dict[str, Any] = {
            "type": "RESULT",
            "turnId": turn_id,
            "text": final_text,
            "segments": segments,
        }
        if truncated:
            result_msg["truncated"] = True
        if finish_reason is not None:
            result_msg["finishReason"] = finish_reason
        await conn.safe_send(result_msg)
        orig_target.result_sent = True
        await self.monitor.emit("TURN_COMPLETED", snap)

        if final_text:
            await self.dialogue_adapter.deliver_fast_path(
                turn_id=turn_id,
                device_id=device_id,
                session_id=session_id,
                text=final_text,
                send_play_cb=lambda msg: self._deliver_play_for_turn(turn_id, msg),
                emit_event_cb=self.monitor.emit,
            )
        return True

    def _transition_to_terminal_locked(
        self,
        turn: TurnContext,
        target_state: TurnState,
        *,
        error_code: str | None = None,
    ) -> tuple[ConnectionHandle | None, dict[str, Any] | None]:
        if turn.state in TERMINAL_STATES:
            return None, None
        turn.state = target_state
        turn.error_code = error_code or turn.error_code
        conn = turn.active_conn
        turn.pending.clear()
        self._cancel_all_timers(turn)
        self._cancel_task(turn.writer_task)
        self.store.release_slot_if_owner(
            device_id=turn.device_id,
            turn_id=turn.turn_id,
            owner_version=turn.owner_version,
            new_status=target_state.value,
            error_code=error_code,
        )
        if self._conn_to_turn.get(conn.conn_id) == turn.turn_id:
            self._conn_to_turn.pop(conn.conn_id, None)
        self.active_turns.pop(turn.turn_id, None)
        self.cache.delete(f"turn:route:{turn.turn_id}")
        return conn, turn.snapshot()

    async def _fail_and_cleanup_turn(
        self,
        turn: TurnContext,
        target_state: TurnState,
        error_code: str,
        *,
        notify: bool,
    ) -> None:
        async with turn.lock:
            conn, snap = self._transition_to_terminal_locked(turn, target_state, error_code=error_code)
        if snap is None:
            return

        await turn.asr.close()
        if notify and conn is not None:
            await conn.safe_send({"type": "ERROR", "code": error_code, "turnId": turn.turn_id})
        await self.monitor.emit("TURN_TERMINATED", {**snap, "reason": error_code})
