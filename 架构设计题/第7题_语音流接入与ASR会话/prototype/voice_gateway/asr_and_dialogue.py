"""Mock streaming ASR engine, existing dialogue service mock, and own delivery adapter."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from voice_gateway.protocol import AudioFrame
from voice_gateway.store import AuthoritativeStore


def decode_mock_payload(payload: bytes, seq: int) -> tuple[str, bool]:
    """Decode demo payload into (text_chunk, is_silence).

    - Payloads prefixed with b'TEXT:' carry human-readable UTF-8 text snippets so any
      dropped/duplicated/reordered frame is immediately visible in the transcript.
    - Payloads prefixed with b'SILENCE' simulate VAD silence frames.
    - Raw binary payloads produce deterministic frame markers.
    """
    if payload.startswith(b"TEXT:"):
        return payload[5:].decode("utf-8", errors="replace"), False
    if payload.startswith(b"SILENCE") or len(payload) == 0:
        return "", True
    return f"[f{seq}]", False


class MockStreamingASRSession:
    """Simulated third-party stateful streaming ASR session isolated by attempt_id."""

    def __init__(
        self,
        *,
        turn_id: str,
        attempt_id: str,
        owner_version: int,
        write_delay_sec: float = 0.002,
        connect_delay_sec: float = 0.005,
        finish_delay_sec: float = 0.0,
    ) -> None:
        self.turn_id = turn_id
        self.attempt_id = attempt_id
        self.owner_version = owner_version
        self.write_delay_sec = write_delay_sec
        self.connect_delay_sec = connect_delay_sec
        self.finish_delay_sec = finish_delay_sec

        self.connected = False
        self.closed = False
        self.eof_received = False
        self.received_seqs: list[int] = []
        self._chunks: list[str] = []

    async def connect(self) -> None:
        if self.connect_delay_sec > 0:
            await asyncio.sleep(self.connect_delay_sec)
        if not self.closed:
            self.connected = True

    async def write_frame(self, frame: AudioFrame) -> str:
        if self.closed:
            raise RuntimeError("ASR stream is already closed")
        if self.write_delay_sec > 0:
            await asyncio.sleep(self.write_delay_sec)
        self.received_seqs.append(frame.seq)
        chunk, _ = decode_mock_payload(frame.payload, frame.seq)
        if chunk:
            self._chunks.append(chunk)
        return "".join(self._chunks)

    async def finish_and_get_segments(self) -> list[str]:
        """Close audio input (EOF) and return finalized transcript segments."""
        if self.closed:
            raise RuntimeError("ASR stream is already closed")
        if self.finish_delay_sec > 0:
            await asyncio.sleep(self.finish_delay_sec)
        self.eof_received = True
        full = "".join(self._chunks)
        if not full:
            return []
        # Split into 2 finalized segments when long enough to exercise segment aggregation
        if len(full) >= 6:
            mid = len(full) // 2
            return [full[:mid], full[mid:]]
        return [full]

    async def close(self) -> None:
        self.closed = True


@dataclass
class MockDialogueService:
    """Simulates the pre-existing external dialogue service (fixed external API)."""

    supports_idempotency: bool = True
    simulate_timeout: bool = False
    response_delay_sec: float = 0.005
    call_count_by_turn: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    calls: list[dict[str, Any]] = field(default_factory=list)

    async def handle_utterance(
        self,
        *,
        device_id: str,
        session_id: str,
        turn_id: str,
        text: str,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        self.call_count_by_turn[turn_id] += 1
        self.calls.append(
            {
                "deviceId": device_id,
                "sessionId": session_id,
                "turnId": turn_id,
                "text": text,
                "idempotencyKey": idempotency_key,
            }
        )
        if self.simulate_timeout:
            await asyncio.sleep(0.05)
            raise asyncio.TimeoutError("External dialogue service timed out after execution")
        if self.response_delay_sec > 0:
            await asyncio.sleep(self.response_delay_sec)

        if "闹钟" in text:
            reply = "好的，已为您设置明早七点的闹钟。"
        elif "天气" in text:
            reply = "今天晴转多云，气温 12 到 21 度。"
        else:
            reply = f"已收到您的指令：{text}"
        return {"replyText": reply}


class DialogueDeliveryAdapter:
    """Own delivery adapter: Fast-Path direct delivery + atomic DB Outbox claim + UNKNOWN stop-loss."""

    def __init__(
        self,
        store: AuthoritativeStore,
        dialogue_service: MockDialogueService,
        call_timeout_sec: float = 1.0,
    ) -> None:
        self.store = store
        self.dialogue_service = dialogue_service
        self.call_timeout_sec = call_timeout_sec

    async def deliver_fast_path(
        self,
        *,
        turn_id: str,
        device_id: str,
        session_id: str,
        text: str,
        send_play_cb: Callable[[dict[str, Any]], Awaitable[Any]],
        emit_event_cb: Callable[[str, dict[str, Any]], Awaitable[None]] | None = None,
    ) -> str:
        """Deliver finalized text to external dialogue service and push PLAY command to device."""
        if not text.strip():
            return "SKIPPED_EMPTY"

        command_id = f"cmd_{turn_id}"
        # Shared atomic DB claim (PENDING -> IN_FLIGHT) between Fast-Path and background recovery
        if not self.store.claim_outbox_for_delivery(turn_id=turn_id, command_id=command_id):
            return "ALREADY_CLAIMED"

        idem_key = turn_id if self.dialogue_service.supports_idempotency else None

        try:
            resp = await asyncio.wait_for(
                self.dialogue_service.handle_utterance(
                    device_id=device_id,
                    session_id=session_id,
                    turn_id=turn_id,
                    text=text,
                    idempotency_key=idem_key,
                ),
                timeout=self.call_timeout_sec,
            )
            reply_text = resp["replyText"]
            updated = self.store.update_outbox_status(
                turn_id=turn_id,
                status="DELIVERED",
                command_id=command_id,
                reply_text=reply_text,
                expected_status="IN_FLIGHT",
            )
            if not updated:
                return "STALE_OUTBOX_UPDATE"
            play_msg = {
                "type": "PLAY",
                "turnId": turn_id,
                "commandId": command_id,
                "text": reply_text,
                "fallback": False,
            }
            await send_play_cb(play_msg)
            if emit_event_cb is not None:
                await emit_event_cb(
                    "DIALOGUE_DELIVERED",
                    {"turnId": turn_id, "commandId": command_id, "replyText": reply_text},
                )
            return "DELIVERED"

        except (asyncio.TimeoutError, Exception) as exc:
            is_timeout = isinstance(exc, asyncio.TimeoutError)
            if not self.dialogue_service.supports_idempotency:
                # Non-idempotent downstream timed out or failed ambiguously -> mark UNKNOWN & stop retrying
                fallback_text = "操作正在确认中，请稍后在 App 查看结果。"
                updated = self.store.update_outbox_status(
                    turn_id=turn_id,
                    status="UNKNOWN",
                    command_id=command_id,
                    reply_text=fallback_text,
                    expected_status="IN_FLIGHT",
                )
                if not updated:
                    return "STALE_OUTBOX_UPDATE"
                await send_play_cb(
                    {
                        "type": "PLAY",
                        "turnId": turn_id,
                        "commandId": command_id,
                        "text": fallback_text,
                        "fallback": True,
                    }
                )
                if emit_event_cb is not None:
                    await emit_event_cb(
                        "DIALOGUE_UNKNOWN_STOPLOSS",
                        {
                            "turnId": turn_id,
                            "reason": "non-idempotent timeout" if is_timeout else f"non-idempotent error: {type(exc).__name__}",
                        },
                    )
                return "UNKNOWN"

            # Idempotent downstream: reset to PENDING only if still IN_FLIGHT
            self.store.update_outbox_status(turn_id=turn_id, status="PENDING", expected_status="IN_FLIGHT")
            return "RETRYABLE_TIMEOUT" if is_timeout else "RETRYABLE_ERROR"
