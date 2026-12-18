"""End-to-end & unit acceptance tests covering all 7 documented scenarios plus unit invariants."""

from __future__ import annotations

import asyncio
import json
import socket
import time
from contextlib import asynccontextmanager
from typing import AsyncIterator

import pytest
import uvicorn
import websockets

from voice_gateway.app import GatewayRuntime, create_app
from voice_gateway.asr_and_dialogue import MockDialogueService
from voice_gateway.buffers import PendingWindow, RingBuffer
from voice_gateway.device_client import SimulatedHardwareClient
from voice_gateway.protocol import (
    CODEC_OPUS,
    CODEC_PCM_S16LE,
    HEADER_SIZE,
    AudioFrame,
    ProtocolError,
    build_auth_canonical,
    decode_frame,
    encode_frame,
    sign_auth,
    uuid7,
    verify_auth_signature,
)
from voice_gateway.turn_manager import GatewayConfig


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@asynccontextmanager
async def run_live_gateway(
    *,
    config: GatewayConfig | None = None,
    dialogue_service: MockDialogueService | None = None,
) -> AsyncIterator[tuple[str, GatewayRuntime]]:
    """Spin up a real local Uvicorn server on an ephemeral port for genuine HTTP+WS testing."""
    port = _find_free_port()
    runtime = GatewayRuntime(db_path=":memory:", config=config, dialogue_service=dialogue_service)
    app = create_app(runtime)
    uv_config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(uv_config)
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.01)
    try:
        yield f"http://127.0.0.1:{port}", runtime
    finally:
        server.should_exit = True
        await task


# ======================================================================
# Unit Tests: 40B Protocol, UUIDv7, HMAC, PendingWindow[W], RingBuffer[B]
# ======================================================================


def test_protocol_40b_codec_uuid7_and_hmac() -> None:
    u1 = uuid7()
    u2 = uuid7()
    assert u1.version == 7
    assert u1.variant == "specified in RFC 4122"
    assert u1 != u2

    raw = encode_frame(
        turn_id=str(u1),
        epoch=3,
        seq=42,
        timestamp=840,
        payload=b"TEXT:hello",
        codec=CODEC_OPUS,
        is_last=True,
    )
    assert len(raw) == HEADER_SIZE + len(b"TEXT:hello")
    assert HEADER_SIZE == 40

    frame = decode_frame(raw)
    assert frame.turn_id == str(u1)
    assert frame.epoch == 3
    assert frame.seq == 42
    assert frame.timestamp == 840
    assert frame.codec == CODEC_OPUS
    assert frame.is_last is True
    assert frame.payload == b"TEXT:hello"

    # Length mismatch rejected
    with pytest.raises(ProtocolError):
        decode_frame(raw + b"extra")

    # Newline-delimited canonical prevents concatenation ambiguity
    c1 = build_auth_canonical("POST", "/v1/devices/auth", "dev1", "23", 100, "n")
    c2 = build_auth_canonical("POST", "/v1/devices/auth", "dev12", "3", 100, "n")
    assert c1 != c2

    sig = sign_auth("sec", "POST", "/v1/devices/auth", "dev_1", "SN1", 1000, "abc")
    assert verify_auth_signature("sec", "POST", "/v1/devices/auth", "dev_1", "SN1", 1000, "abc", sig)
    assert not verify_auth_signature("wrong", "POST", "/v1/devices/auth", "dev_1", "SN1", 1000, "abc", sig)


def test_pending_window_and_ring_buffer_invariants() -> None:
    tid = str(uuid7())
    win = PendingWindow(window_size=6)

    f2 = AudioFrame(1, 0, CODEC_OPUS, tid, 1, 2, 40, b"TEXT:a")
    f3 = AudioFrame(1, 0, CODEC_OPUS, tid, 1, 3, 60, b"TEXT:b")
    f3_dup = AudioFrame(1, 0, CODEC_OPUS, tid, 1, 3, 60, b"TEXT:b")
    f3_bad = AudioFrame(1, 0, CODEC_OPUS, tid, 1, 3, 60, b"TEXT:X")

    assert win.put_or_verify_same(3, f3) is True
    assert win.put_or_verify_same(3, f3_dup) is True
    assert win.put_or_verify_same(3, f3_bad) is False

    # next_seq=1, pending has {3} -> real gap is [1, 2]
    assert win.has_real_gap(1) is True
    assert win.calc_missing_ranges(1) == [[1, 2]]

    # Simulate backpressure stall: next_seq=2 IS in pending -> NOT a real gap!
    assert win.put_or_verify_same(2, f2) is True
    assert win.has_real_gap(2) is False
    assert win.calc_missing_ranges(2) == []

    # RingBuffer O(1) bounded checks
    rb: RingBuffer[AudioFrame] = RingBuffer(capacity=2)
    assert rb.free_slots() == 2
    assert rb.push(f2) is True
    assert rb.push(f3) is True
    assert rb.is_full() is True
    assert rb.push(f2) is False
    assert rb.pop() == f2
    assert rb.free_ratio() == 0.5


# ======================================================================
# Scenario 1: Auth Security (SN, Signature, Nonce Replay, Clock Skew, JWT)
# ======================================================================


async def test_scenario_1_auth_security_and_token_refresh() -> None:
    async with run_live_gateway() as (base_url, rt):
        client = SimulatedHardwareClient(http_base_url=base_url)

        # 1. Forged SN rejected with unified top-level error format
        r_sn = await client.authenticate(sn_override="FAKE_SN")
        assert r_sn.status_code == 401
        assert r_sn.json()["code"] == "AUTH_FAILED"

        # 2. Bad HMAC signature rejected
        r_sig = await client.authenticate(signature_override="0" * 64)
        assert r_sig.status_code == 401
        assert r_sig.json()["code"] == "AUTH_FAILED"

        # 3. Clock skew (>300s) returns 401 CLOCK_SKEW + X-Server-Time header
        r_skew = await client.authenticate(timestamp=1000)
        assert r_skew.status_code == 401
        assert r_skew.json()["code"] == "CLOCK_SKEW"
        server_time = int(r_skew.headers["X-Server-Time"])
        assert abs(server_time - int(time.time())) <= 5

        # Calibrate clock with X-Server-Time & succeed
        r_ok = await client.authenticate(timestamp=server_time, nonce="fixed_nonce_001")
        assert r_ok.status_code == 200
        assert client.token is not None

        # 4. Replay same nonce rejected
        r_replay = await client.authenticate(timestamp=server_time, nonce="fixed_nonce_001")
        assert r_replay.status_code == 401
        assert r_replay.json()["code"] == "NONCE_REPLAYED"

        # 5. Missing or expired token rejected on WS upgrade
        expired_token = rt.issue_token("dev_10001", key_version=1, ttl_sec=-10)
        with pytest.raises(Exception):
            async with await client.connect_ws(token_override=expired_token):
                pass

        # 6. Valid WS connect + seamless AUTH_REFRESH
        r_new = await client.authenticate(nonce="fresh_nonce_002")
        assert r_new.status_code == 200
        new_token = r_new.json()["token"]
        async with await client.connect_ws() as ws:
            await ws.send(json.dumps({"type": "AUTH_REFRESH", "token": new_token}))
            msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=2.0))
            assert msg["type"] == "AUTH_REFRESH_ACK"
            assert msg["status"] == "OK"


# ======================================================================
# Scenario 2: Out-of-order + Duplicate + Missing Frame NACK Recovery
# ======================================================================


async def test_scenario_2_out_of_order_duplicate_and_nack_recovery() -> None:
    async with run_live_gateway() as (base_url, rt):
        client = SimulatedHardwareClient(http_base_url=base_url)
        assert (await client.authenticate()).status_code == 200

        chunks = ["帮", "我", "设", "置", "明早", "七点", "的", "闹钟"]
        async with await client.connect_ws() as ws:
            await ws.send(
                json.dumps(
                    {
                        "type": "START",
                        "requestId": "req_sc2",
                        "audio": {"codec": "OPUS", "sampleRate": 16000, "channels": 1, "frameDurationMs": 20},
                    }
                )
            )
            start_ack = json.loads(await ws.recv())
            assert start_ack["type"] == "START_ACK"
            turn_id = start_ack["turnId"]
            epoch = start_ack["epoch"]

            frames = dict(client.build_text_frames(chunks, turn_id=turn_id, epoch=epoch))

            # Send 0, 1, 1(dup), 3, 4  (intentionally drop seq=2)
            for seq in (0, 1, 1, 3, 4):
                await ws.send(frames[seq])

            collected: list[dict] = []
            nack = await client.recv_until(
                ws,
                lambda m: m.get("type") == "ACK" and m.get("missingRanges") == [[2, 2]],
                collected=collected,
            )
            assert nack["ackSeq"] == 1

            # Verify conflicting payload on same pending seq=3 is rejected
            bad_f3 = encode_frame(turn_id, epoch, 3, 60, b"TEXT:TAMPERED", codec=CODEC_OPUS)
            await ws.send(bad_f3)
            err = await client.recv_until(ws, lambda m: m.get("type") == "ERROR", collected=collected)
            assert err["code"] == "CONFLICTING_DUPLICATE_FRAME"

            # Retransmit missing frame 2 -> 2, 3, 4 drain contiguously, then send remaining 5..7
            await ws.send(frames[2])
            for seq in (5, 6, 7):
                await ws.send(frames[seq])

            result = await client.recv_until(ws, lambda m: m.get("type") == "RESULT", collected=collected)
            assert result["text"] == "帮我设置明早七点的闹钟"

            play = await client.recv_until(ws, lambda m: m.get("type") == "PLAY", collected=collected)
            assert "七点的闹钟" in play["text"]

            # Strict in-order, exactly-once ASR frame consumption & dialogue call count
            asr = rt.turn_manager.asr_history[turn_id]
            assert asr.received_seqs == [0, 1, 2, 3, 4, 5, 6, 7]
            assert rt.dialogue_service.call_count_by_turn[turn_id] == 1


# ======================================================================
# Scenario 3: Last Frame Arrives Early with Gap -> Wait & Complete / Timeout
# ======================================================================


async def test_scenario_3_last_frame_with_gap_wait_and_timeout() -> None:
    cfg = GatewayConfig(gap_nack_retry_sec=0.08, gap_timeout_sec=0.25)
    async with run_live_gateway(config=cfg) as (base_url, rt):
        client = SimulatedHardwareClient(http_base_url=base_url)
        assert (await client.authenticate()).status_code == 200

        async with await client.connect_ws() as ws:
            # Part A: last frame (seq=2, isLast=True) arrives while seq=1 is missing -> fill gap -> succeed
            await ws.send(json.dumps({"type": "START", "requestId": "req_sc3_a"}))
            ack_a = json.loads(await ws.recv())
            tid_a = ack_a["turnId"]
            frames_a = dict(client.build_text_frames(["你", "好", "吗"], turn_id=tid_a, epoch=1))

            await ws.send(frames_a[0])
            await ws.send(frames_a[2])  # isLast=True arrives before seq=1!
            nack = await client.recv_until(ws, lambda m: m.get("type") == "ACK" and m.get("missingRanges") == [[1, 1]])
            assert nack["ackSeq"] == 0
            # Ensure turn is NOT prematurely completed
            assert tid_a in rt.turn_manager.active_turns

            # Fill missing seq=1 -> completes cleanly
            await ws.send(frames_a[1])
            res_a = await client.recv_until(ws, lambda m: m.get("type") == "RESULT")
            assert res_a["text"] == "你好吗"
            await client.recv_until(ws, lambda m: m.get("type") == "PLAY")

            # Part B: missing seq=1 never arrives -> AUDIO_GAP_TIMEOUT & slot released
            await ws.send(json.dumps({"type": "START", "requestId": "req_sc3_b"}))
            ack_b = json.loads(await ws.recv())
            tid_b = ack_b["turnId"]
            frames_b = dict(client.build_text_frames(["测", "丢", "包"], turn_id=tid_b, epoch=1))
            await ws.send(frames_b[0])
            await ws.send(frames_b[2])  # never send seq=1

            err_b = await client.recv_until(ws, lambda m: m.get("type") == "ERROR", timeout=2.0)
            assert err_b["code"] == "AUDIO_GAP_TIMEOUT"
            assert tid_b not in rt.turn_manager.active_turns
            slots = {s["device_id"]: s for s in rt.store.list_slots()}
            assert slots["dev_10001"]["active_turn_id"] is None


# ======================================================================
# Scenario 4: Disconnect Reconnect (RESUME), Stale epoch=1 Block, Completed Resume
# ======================================================================


async def test_scenario_4_disconnect_resume_and_stale_epoch_block() -> None:
    async with run_live_gateway() as (base_url, rt):
        client = SimulatedHardwareClient(http_base_url=base_url)
        assert (await client.authenticate()).status_code == 200

        chunks = ["帮", "我", "设", "置", "明早", "七点", "的闹钟"]

        ws_old = await client.connect_ws()
        await ws_old.send(json.dumps({"type": "START", "requestId": "req_sc4"}))
        start_ack = json.loads(await ws_old.recv())
        turn_id = start_ack["turnId"]
        assert start_ack["epoch"] == 1

        frames_e1 = dict(client.build_text_frames(chunks, turn_id=turn_id, epoch=1))
        # Send 0..3 over old connection and wait until ASR actually consumed them
        for seq in (0, 1, 2, 3):
            await ws_old.send(frames_e1[seq])
        await client.recv_until(ws_old, lambda m: m.get("type") == "PARTIAL" and m.get("sentSeq", -1) >= 3)

        # Device opens new connection and sends RESUME (while old TCP hasn't even closed yet / phantom packet test)
        ws_new = await client.connect_ws()
        await ws_new.send(json.dumps({"type": "RESUME", "turnId": turn_id, "lastAckSeq": 1}))
        resume_ack = json.loads(await ws_new.recv())
        assert resume_ack["type"] == "RESUME_ACK"
        assert resume_ack["epoch"] == 2
        assert resume_ack["nextSeq"] == 4

        # Old connection sends stale epoch=1 frame -> MUST be blocked with STALE_EPOCH!
        await ws_old.send(frames_e1[4])
        stale_err = await client.recv_until(ws_old, lambda m: m.get("type") == "ERROR")
        assert stale_err["code"] == "STALE_EPOCH"
        await ws_old.close()

        # New connection resends already-received seq=2,3 (e.g. lost ACK) + remaining 4..6 with epoch=2
        frames_e2 = dict(client.build_text_frames(chunks, turn_id=turn_id, epoch=2))
        for seq in (2, 3, 4, 5, 6):
            await ws_new.send(frames_e2[seq])

        result = await client.recv_until(ws_new, lambda m: m.get("type") == "RESULT")
        assert result["text"] == "帮我设置明早七点的闹钟"
        await client.recv_until(ws_new, lambda m: m.get("type") == "PLAY")

        # Verify frames 0..3 were NEVER re-fed to ASR
        asr = rt.turn_manager.asr_history[turn_id]
        assert asr.received_seqs == [0, 1, 2, 3, 4, 5, 6]
        assert rt.dialogue_service.call_count_by_turn[turn_id] == 1

        # RESUME on an already COMPLETED turn returns cached final result without reopening stream
        await ws_new.send(json.dumps({"type": "RESUME", "turnId": turn_id, "lastAckSeq": 6}))
        cached = await client.recv_until(ws_new, lambda m: m.get("type") == "RESULT")
        assert cached["resumedCompleted"] is True
        assert cached["text"] == "帮我设置明早七点的闹钟"
        await ws_new.close()


# ======================================================================
# Scenario 5: Concurrent START (DEVICE_BUSY + Cross-Connection Idempotent Retry)
# ======================================================================


async def test_scenario_5_concurrent_start_and_cross_conn_idempotent_retry() -> None:
    async with run_live_gateway() as (base_url, rt):
        client = SimulatedHardwareClient(http_base_url=base_url)
        assert (await client.authenticate()).status_code == 200

        ws1 = await client.connect_ws()
        ws2 = await client.connect_ws()
        try:
            # Conn 1 acquires device slot
            await ws1.send(
                json.dumps(
                    {
                        "type": "START",
                        "requestId": "req_same_wake",
                        "audio": {"codec": "OPUS", "sampleRate": 16000, "channels": 1, "frameDurationMs": 20},
                    }
                )
            )
            ack1 = json.loads(await ws1.recv())
            assert ack1["type"] == "START_ACK"
            turn_id = ack1["turnId"]
            assert ack1["epoch"] == 1

            # Conn 2 tries a DIFFERENT requestId -> rejected with DEVICE_BUSY
            await ws2.send(json.dumps({"type": "START", "requestId": "req_other_wake"}))
            busy = json.loads(await ws2.recv())
            assert busy["type"] == "ERROR"
            assert busy["code"] == "DEVICE_BUSY"
            assert busy["activeTurnId"] == turn_id

            # Same requestId with mismatched audio params -> PARAM_MISMATCH
            await ws1.send(
                json.dumps(
                    {
                        "type": "START",
                        "requestId": "req_same_wake",
                        "audio": {"codec": "PCM_S16LE", "sampleRate": 16000, "channels": 1, "frameDurationMs": 20},
                    }
                )
            )
            mismatch = json.loads(await ws1.recv())
            assert mismatch["type"] == "ERROR"
            assert mismatch["code"] == "PARAM_MISMATCH"

            # Same requestId retried on SAME conn -> idempotent return (epoch stays 1)
            await ws1.send(
                json.dumps(
                    {
                        "type": "START",
                        "requestId": "req_same_wake",
                        "audio": {"codec": "OPUS", "sampleRate": 16000, "channels": 1, "frameDurationMs": 20},
                    }
                )
            )
            idem_same = json.loads(await ws1.recv())
            assert idem_same["type"] == "START_ACK"
            assert idem_same["turnId"] == turn_id
            assert idem_same["epoch"] == 1

            # CRITICAL DEADLOCK REGRESSION:
            # Simulate START_ACK lost on ws1 -> device drops ws1 and retries SAME requestId on ws2
            await ws1.close()
            await asyncio.sleep(0.03)
            await ws2.send(
                json.dumps(
                    {
                        "type": "START",
                        "requestId": "req_same_wake",
                        "audio": {"codec": "OPUS", "sampleRate": 16000, "channels": 1, "frameDurationMs": 20},
                    }
                )
            )
            idem_new = json.loads(await ws2.recv())
            assert idem_new["type"] == "START_ACK"
            assert idem_new["turnId"] == turn_id
            assert idem_new["epoch"] == 2  # took over active_conn cleanly!

            # Stream frames on ws2 with epoch=2 -> completes with ZERO deadlock
            for _, raw in client.build_text_frames(["重连", "无死锁"], turn_id=turn_id, epoch=2):
                await ws2.send(raw)
            res = await client.recv_until(ws2, lambda m: m.get("type") == "RESULT")
            assert res["text"] == "重连无死锁"
        finally:
            await ws1.close()
            await ws2.close()


# ======================================================================
# Scenario 6: Backpressure rwnd=0 (No Spurious NACK) & Low-Watermark Wakeup
# ======================================================================


async def test_scenario_6_backpressure_rwnd_zero_and_wakeup() -> None:
    cfg = GatewayConfig(
        window_size=10,
        queue_capacity=4,
        ack_batch_frames=5,
        asr_connect_delay_sec=0.05,
        asr_write_delay_sec=0.06,  # slow ASR consumer to force queue saturation
    )
    async with run_live_gateway(config=cfg) as (base_url, rt):
        client = SimulatedHardwareClient(http_base_url=base_url)
        assert (await client.authenticate()).status_code == 200

        chunks = [f"字{i}" for i in range(8)]
        async with await client.connect_ws() as ws:
            await ws.send(json.dumps({"type": "START", "requestId": "req_sc6"}))
            start_ack = json.loads(await ws.recv())
            turn_id = start_ack["turnId"]

            frames = client.build_text_frames(chunks, turn_id=turn_id, epoch=1)
            # Burst first 6 frames before slow ASR can drain the 4-slot RingBuffer
            for _, raw in frames[:6]:
                await ws.send(raw)

            collected: list[dict] = []
            bp_ack = await client.recv_until(
                ws,
                lambda m: m.get("type") == "ACK" and m.get("rwnd") == 0,
                collected=collected,
            )
            # Backpressure stall MUST NOT report false missingRanges!
            assert bp_ack["missingRanges"] == []

            # Pause uplink and wait for automatic low-watermark wake-up ACK (rwnd >= 2)
            wake_ack = await client.recv_until(
                ws,
                lambda m: m.get("type") == "ACK" and m.get("rwnd", 0) >= 2,
                timeout=3.0,
                collected=collected,
            )
            assert wake_ack["rwnd"] >= 2

            # Resume remaining frames and finish cleanly
            for _, raw in frames[6:]:
                await ws.send(raw)

            res = await client.recv_until(ws, lambda m: m.get("type") == "RESULT", timeout=3.0)
            assert res["text"] == "".join(chunks)
            assert rt.turn_manager.asr_history[turn_id].received_seqs == list(range(8))


# ======================================================================
# Scenario 7: Stale/Duplicate ASR Callback Defense + Non-Idempotent UNKNOWN Stop-Loss
# ======================================================================


async def test_scenario_7_stale_duplicate_callbacks_and_unknown_stoploss() -> None:
    # Part A: stale attemptId & duplicate final callback isolation
    async with run_live_gateway() as (base_url, rt):
        client = SimulatedHardwareClient(http_base_url=base_url)
        assert (await client.authenticate()).status_code == 200

        async with await client.connect_ws() as ws:
            await ws.send(json.dumps({"type": "START", "requestId": "req_sc7_a"}))
            start_ack = json.loads(await ws.recv())
            turn_id = start_ack["turnId"]
            turn = rt.turn_manager.active_turns[turn_id]
            real_attempt = turn.attempt_id
            real_ver = turn.owner_version

            # Inject stale attemptId callback while streaming -> MUST be rejected
            ok_stale = await rt.turn_manager.on_asr_final(
                turn_id=turn_id,
                attempt_id="att_stale_old",
                owner_version=real_ver,
                segments=["旧流脏数据"],
            )
            assert ok_stale is False

            # Stream real utterance to completion
            for _, raw in client.build_text_frames(["今天", "天气"], turn_id=turn_id, epoch=1):
                await ws.send(raw)
            res = await client.recv_until(ws, lambda m: m.get("type") == "RESULT")
            assert res["text"] == "今天天气"
            await client.recv_until(ws, lambda m: m.get("type") == "PLAY")

            # Inject duplicate final callback after completion -> MUST be rejected
            ok_dup = await rt.turn_manager.on_asr_final(
                turn_id=turn_id,
                attempt_id=real_attempt,
                owner_version=real_ver,
                segments=["今天天气"],
            )
            assert ok_dup is False
            assert rt.dialogue_service.call_count_by_turn[turn_id] == 1

    # Part B: external dialogue service without idempotency times out -> UNKNOWN stop-loss
    flaky_dialogue = MockDialogueService(supports_idempotency=False, simulate_timeout=True)
    async with run_live_gateway(dialogue_service=flaky_dialogue) as (base_url, rt):
        client = SimulatedHardwareClient(http_base_url=base_url)
        assert (await client.authenticate()).status_code == 200

        async with await client.connect_ws() as ws:
            await ws.send(json.dumps({"type": "START", "requestId": "req_sc7_b"}))
            turn_id = json.loads(await ws.recv())["turnId"]
            for _, raw in client.build_text_frames(["帮我", "转账"], turn_id=turn_id, epoch=1):
                await ws.send(raw)

            res = await client.recv_until(ws, lambda m: m.get("type") == "RESULT")
            assert res["text"] == "帮我转账"
            fallback_play = await client.recv_until(ws, lambda m: m.get("type") == "PLAY")
            assert fallback_play["fallback"] is True

            outbox = rt.store.get_outbox(turn_id)
            assert outbox is not None and outbox["status"] == "UNKNOWN"
            assert flaky_dialogue.call_count_by_turn[turn_id] == 1


# ======================================================================
# Bonus Scenario 8: Audio Sample Clock VAD & In-Flight STOP_UPLOAD
# ======================================================================


async def test_scenario_8_audio_clock_vad_and_stop_upload() -> None:
    # Trigger VAD after 3 silence frames (60ms)
    cfg = GatewayConfig(vad_silence_threshold_ms=60)
    async with run_live_gateway(config=cfg) as (base_url, rt):
        client = SimulatedHardwareClient(http_base_url=base_url)
        assert (await client.authenticate()).status_code == 200

        async with await client.connect_ws() as ws:
            await ws.send(json.dumps({"type": "START", "requestId": "req_sc8"}))
            turn_id = json.loads(await ws.recv())["turnId"]

            # Send 2 speech frames, then pause wall clock for 150ms (> 60ms!) -> MUST NOT trigger VAD!
            await ws.send(encode_frame(turn_id, 1, 0, 0, "TEXT:打开".encode("utf-8"), codec=CODEC_OPUS))
            await ws.send(encode_frame(turn_id, 1, 1, 20, "TEXT:空调".encode("utf-8"), codec=CODEC_OPUS))
            await asyncio.sleep(0.15)
            assert turn_id in rt.turn_manager.active_turns
            assert rt.turn_manager.active_turns[turn_id].vad_silence_ms == 0

            # Now send 3 audio silence frames (60ms of audio sample clock) -> triggers cloud VAD!
            for seq in (2, 3, 4):
                await ws.send(encode_frame(turn_id, 1, seq, seq * 20, b"SILENCE", codec=CODEC_OPUS))

            # An extra in-flight frame arriving right after VAD finalizing -> STOP_UPLOAD (not protocol error)
            await ws.send(encode_frame(turn_id, 1, 5, 100, b"SILENCE", codec=CODEC_OPUS))

            collected: list[dict] = []
            res = await client.recv_until(ws, lambda m: m.get("type") == "RESULT", collected=collected)
            assert res["text"] == "打开空调"
            assert rt.turn_manager.asr_history[turn_id].received_seqs == [0, 1, 2, 3, 4]
            assert any(m.get("type") == "STOP_UPLOAD" for m in collected)
            assert not any(m.get("type") == "ERROR" for m in collected)


# ======================================================================
# Dashboard & All 5 One-Click Demo Scenarios End-to-End Verification
# ======================================================================


async def test_dashboard_and_all_5_demo_scenarios_pass() -> None:
    import httpx

    async with run_live_gateway() as (base_url, _rt):
        ws_monitor_url = base_url.replace("http://", "ws://") + "/ws/monitor"
        received_events: list[str] = []

        async with websockets.connect(ws_monitor_url, proxy=None) as mon_ws:
            snapshot = json.loads(await asyncio.wait_for(mon_ws.recv(), timeout=2.0))
            assert snapshot["type"] == "MONITOR_SNAPSHOT"

            async def _drain_monitor() -> None:
                try:
                    while True:
                        raw = await mon_ws.recv()
                        msg = json.loads(raw)
                        if msg.get("type") == "MONITOR_EVENT":
                            received_events.append(msg["event"])
                except Exception:
                    return

            drain_task = asyncio.create_task(_drain_monitor())
            try:
                async with httpx.AsyncClient(base_url=base_url, timeout=15.0, trust_env=False) as http:
                    # 1. Dashboard HTML & favicon served cleanly
                    idx = await http.get("/")
                    assert idx.status_code == 200
                    assert "实时内核演示台" in idx.text
                    fav = await http.get("/favicon.ico")
                    assert fav.status_code == 204

                    # 2. All 5 demo scenarios listed and pass end-to-end
                    sc_resp = await http.get("/api/demo/scenarios")
                    assert sc_resp.status_code == 200
                    scenarios = sc_resp.json()["scenarios"]
                    assert len(scenarios) == 5

                    for sc in scenarios:
                        r = await http.post(f"/api/demo/{sc['id']}?fast=true")
                        assert r.status_code == 200, f"scenario {sc['id']} failed: {r.text}"
                        body = r.json()
                        assert body["passed"] is True, f"scenario {sc['id']} summary not passed: {body}"
                        assert body["dialogueCallCount"] == 1

                await asyncio.sleep(0.05)
                assert "FRAME_OUT_OF_ORDER" in received_events
                assert "STALE_EPOCH_REJECTED" in received_events
                assert "START_REJECTED_BUSY" in received_events
                assert "FRAME_BACKPRESSURE" in received_events
                assert "DIALOGUE_UNKNOWN_STOPLOSS" in received_events
            finally:
                drain_task.cancel()


# ======================================================================
# Regression Tests Locking All P1/P2 Deep-Audit Fixes
# ======================================================================


async def test_regression_backpressure_exact_fill_no_deadlock() -> None:
    """P1-1: Exact fill of RingBuffer[5] on ack_batch_frames=5 emits rwnd=0 and MUST wake up when drained."""
    cfg = GatewayConfig(
        queue_capacity=5,
        ack_batch_frames=5,
        asr_connect_delay_sec=0.12,
        asr_write_delay_sec=0.04,
    )
    async with run_live_gateway(config=cfg) as (base_url, _rt):
        client = SimulatedHardwareClient(http_base_url=base_url)
        assert (await client.authenticate()).status_code == 200

        chunks = [f"帧{i}" for i in range(6)]
        async with await client.connect_ws() as ws:
            await ws.send(json.dumps({"type": "START", "requestId": "req_exact_fill"}))
            tid = json.loads(await ws.recv())["turnId"]
            frames = client.build_text_frames(chunks, turn_id=tid, epoch=1)

            # Send EXACTLY 5 frames (queue_capacity=5, Pending stays empty!)
            for _, raw in frames[:5]:
                await ws.send(raw)

            bp = await client.recv_until(ws, lambda m: m.get("type") == "ACK" and m.get("rwnd") == 0)
            assert bp["missingRanges"] == []

            # Device pauses -> MUST receive automatic low-watermark wake-up ACK (no deadlock!)
            wake = await client.recv_until(ws, lambda m: m.get("type") == "ACK" and m.get("rwnd", 0) >= 3, timeout=3.0)
            assert wake["rwnd"] >= 3

            await ws.send(frames[5][1])
            res = await client.recv_until(ws, lambda m: m.get("type") == "RESULT", timeout=3.0)
            assert res["text"] == "".join(chunks)


async def test_regression_cancel_task_self_yield_safe() -> None:
    """P1-2: Delayed ACK & gap timeout notifications MUST survive async yielding inside send_json."""
    from voice_gateway.turn_manager import ConnectionHandle

    cfg = GatewayConfig(delayed_ack_ms=30, gap_nack_retry_sec=0.05, gap_timeout_sec=0.12)
    rt = GatewayRuntime(db_path=":memory:", config=cfg)
    sent: list[dict] = []
    mon_events: list[str] = []

    async def yielding_send(msg: dict) -> None:
        await asyncio.sleep(0)  # Force coroutine yield to catch accidental self-cancellation
        sent.append(msg)

    async def yielding_mon(ev: dict) -> None:
        await asyncio.sleep(0)
        if ev.get("type") == "MONITOR_EVENT":
            mon_events.append(ev["event"])

    rt.monitor.subscribe(yielding_mon)
    conn = ConnectionHandle(conn_id="c_yield", device_id="dev_10001", send_json=yielding_send)

    try:
        await rt.turn_manager.handle_start(conn, {"type": "START", "requestId": "req_yield"})
        tid = next(m["turnId"] for m in sent if m.get("type") == "START_ACK")

        # Send 1 frame (< ack_batch_frames=5) -> wait for delayed ACK timer under yielding send
        await rt.turn_manager.handle_audio_frame(conn, AudioFrame(1, 0, CODEC_OPUS, tid, 1, 0, 0, b"TEXT:a"))
        await asyncio.sleep(0.08)
        assert any(m.get("type") == "ACK" and m.get("ackSeq") == 0 for m in sent)

        # Send out-of-order seq=2 (missing seq=1) -> wait for gap timeout + TURN_TERMINATED monitor event
        await rt.turn_manager.handle_audio_frame(conn, AudioFrame(1, 0, CODEC_OPUS, tid, 1, 2, 40, b"TEXT:c"))
        await asyncio.sleep(0.22)
        assert any(m.get("type") == "ERROR" and m.get("code") == "AUDIO_GAP_TIMEOUT" for m in sent)
        assert "TURN_TERMINATED" in mon_events
    finally:
        await rt.turn_manager.shutdown()
        rt.store.close()


async def test_regression_conflict_duplicate_does_not_poison_last_seq() -> None:
    """P1-3: Conflicting duplicate frame with isLast=True must NOT mutate turn.last_seq."""
    async with run_live_gateway() as (base_url, rt):
        client = SimulatedHardwareClient(http_base_url=base_url)
        assert (await client.authenticate()).status_code == 200

        async with await client.connect_ws() as ws:
            await ws.send(json.dumps({"type": "START", "requestId": "req_no_poison"}))
            tid = json.loads(await ws.recv())["turnId"]

            # Hold seq=2 in Pending[W] with isLast=False (seq=1 missing)
            await ws.send(encode_frame(tid, 1, 0, 0, b"TEXT:A", codec=CODEC_OPUS))
            await ws.send(encode_frame(tid, 1, 2, 40, b"TEXT:C", codec=CODEC_OPUS, is_last=False))
            await client.recv_until(ws, lambda m: m.get("type") == "ACK" and m.get("missingRanges") == [[1, 1]])

            # Send conflicting duplicate seq=2 with isLast=True -> rejected AND last_seq stays None!
            await ws.send(encode_frame(tid, 1, 2, 40, b"TEXT:C", codec=CODEC_OPUS, is_last=True))
            err = await client.recv_until(ws, lambda m: m.get("type") == "ERROR")
            assert err["code"] == "CONFLICTING_DUPLICATE_FRAME"
            assert rt.turn_manager.active_turns[tid].last_seq is None

            # Legitimate seq=3 (isLast=True) and missing seq=1 still succeed cleanly!
            await ws.send(encode_frame(tid, 1, 3, 60, b"TEXT:D", codec=CODEC_OPUS, is_last=True))
            await ws.send(encode_frame(tid, 1, 1, 20, b"TEXT:B", codec=CODEC_OPUS))
            res = await client.recv_until(ws, lambda m: m.get("type") == "RESULT")
            assert res["text"] == "ABCD"


async def test_regression_gap_timer_safe_under_backpressure_and_disconnect() -> None:
    """P1-4 & P1-5: Gap timer must NOT kill healthy turns during backpressure fill or RECONNECTING grace."""
    # Part A: gap filled while queue is full under backpressure
    cfg_bp = GatewayConfig(
        queue_capacity=2,
        gap_nack_retry_sec=0.05,
        gap_timeout_sec=0.14,
        asr_connect_delay_sec=0.22,
        asr_write_delay_sec=0.02,
    )
    async with run_live_gateway(config=cfg_bp) as (base_url, _rt):
        client = SimulatedHardwareClient(http_base_url=base_url)
        assert (await client.authenticate()).status_code == 200
        async with await client.connect_ws() as ws:
            await ws.send(json.dumps({"type": "START", "requestId": "req_bp_gap"}))
            tid = json.loads(await ws.recv())["turnId"]
            # Fill queue (0, 1), then send out-of-order 3 (starts gap timer on seq=2), then fill seq=2 while full
            await ws.send(encode_frame(tid, 1, 0, 0, b"TEXT:0", codec=CODEC_OPUS))
            await ws.send(encode_frame(tid, 1, 1, 20, b"TEXT:1", codec=CODEC_OPUS))
            await ws.send(encode_frame(tid, 1, 3, 60, b"TEXT:3", codec=CODEC_OPUS, is_last=True))
            await ws.send(encode_frame(tid, 1, 2, 40, b"TEXT:2", codec=CODEC_OPUS))
            # Wait past gap_timeout_sec=0.14 while ASR finishes connecting & draining -> MUST succeed!
            res = await client.recv_until(ws, lambda m: m.get("type") == "RESULT", timeout=3.0)
            assert res["text"] == "0123"

    # Part B: disconnect with open gap MUST survive beyond gap_timeout_sec within reconnect_grace_sec
    cfg_disc = GatewayConfig(gap_nack_retry_sec=0.04, gap_timeout_sec=0.12, reconnect_grace_sec=2.0)
    async with run_live_gateway(config=cfg_disc) as (base_url, rt):
        client = SimulatedHardwareClient(http_base_url=base_url)
        assert (await client.authenticate()).status_code == 200
        ws1 = await client.connect_ws()
        await ws1.send(json.dumps({"type": "START", "requestId": "req_disc_gap"}))
        tid = json.loads(await ws1.recv())["turnId"]
        await ws1.send(encode_frame(tid, 1, 0, 0, b"TEXT:A", codec=CODEC_OPUS))
        await ws1.send(encode_frame(tid, 1, 2, 40, b"TEXT:C", codec=CODEC_OPUS, is_last=True))
        await client.recv_until(ws1, lambda m: m.get("type") == "ACK" and m.get("missingRanges") == [[1, 1]])
        await ws1.close()

        # Sleep 0.20s (> gap_timeout_sec 0.12s, < reconnect_grace_sec 2.0s)
        await asyncio.sleep(0.20)
        assert tid in rt.turn_manager.active_turns  # Must still be alive in RECONNECTING!

        async with await client.connect_ws() as ws2:
            await ws2.send(json.dumps({"type": "RESUME", "turnId": tid}))
            rack = json.loads(await ws2.recv())
            assert rack["type"] == "RESUME_ACK" and rack["epoch"] == 2
            await ws2.send(encode_frame(tid, 2, 1, 20, b"TEXT:B", codec=CODEC_OPUS))
            res = await client.recv_until(ws2, lambda m: m.get("type") == "RESULT")
            assert res["text"] == "ABC"


async def test_regression_token_expiry_revocation_and_malformed_controls() -> None:
    """P1-6 & P2: Expired/revoked WS rejects new START; non-dict JSON, bool END, and out-of-window首帧 handled safely."""
    async with run_live_gateway() as (base_url, rt):
        client = SimulatedHardwareClient(http_base_url=base_url)
        short_tok = rt.issue_token("dev_10001", key_version=1, ttl_sec=1)

        async with await client.connect_ws(token_override=short_tok) as ws:
            # Non-dict JSON '[]' must return INVALID_JSON without crashing WS loop
            await ws.send("[]")
            err_json = json.loads(await ws.recv())
            assert err_json["code"] == "INVALID_JSON"

            # PING/PONG heartbeat works
            await ws.send(json.dumps({"type": "PING"}))
            pong = json.loads(await ws.recv())
            assert pong["type"] == "PONG"

            # First frame out-of-window must NOT flip CREATED -> STREAMING
            await ws.send(json.dumps({"type": "START", "requestId": "req_oow"}))
            tid = json.loads(await ws.recv())["turnId"]
            await ws.send(encode_frame(tid, 1, 50, 1000, b"TEXT:X", codec=CODEC_OPUS))
            await ws.recv()  # ACK
            assert rt.turn_manager.active_turns[tid].state.value == "CREATED"

            # Bool lastSeq in END rejected
            await ws.send(json.dumps({"type": "END", "turnId": tid, "lastSeq": True}))
            end_err = json.loads(await ws.recv())
            assert end_err["code"] == "INVALID_END"

            await ws.send(json.dumps({"type": "CANCEL", "turnId": tid}))
            await client.recv_until(ws, lambda m: m.get("type") == "ERROR" and m.get("code") == "CANCELLED")

            # Wait for 1s JWT to expire -> new START must be rejected with TOKEN_EXPIRED
            await asyncio.sleep(1.15)
            await ws.send(json.dumps({"type": "START", "requestId": "req_after_exp"}))
            exp_err = json.loads(await ws.recv())
            assert exp_err["code"] == "TOKEN_EXPIRED"

            # Refresh token -> works again, then revoke device -> rejected with DEVICE_REVOKED
            fresh_tok = rt.issue_token("dev_10001", key_version=1, ttl_sec=60)
            await ws.send(json.dumps({"type": "AUTH_REFRESH", "token": fresh_tok}))
            ref_ack = json.loads(await ws.recv())
            assert ref_ack["type"] == "AUTH_REFRESH_ACK"

            rt.store.register_device("dev_10001", "SN20260001", "secret_dev_10001", enabled=False, key_version=2)
            await ws.send(json.dumps({"type": "START", "requestId": "req_after_revoke"}))
            rev_err = json.loads(await ws.recv())
            assert rev_err["code"] == "DEVICE_REVOKED"


async def test_regression_fencing_cleanup_and_completed_resume_replays_play() -> None:
    """P1-7 & P2: DB fencing reject cleans up local turn/ASR; RESUME on COMPLETED replays both RESULT & PLAY."""
    async with run_live_gateway() as (base_url, rt):
        client = SimulatedHardwareClient(http_base_url=base_url)
        assert (await client.authenticate()).status_code == 200

        async with await client.connect_ws() as ws:
            # Part A: Force fencing reject by releasing slot behind TurnManager's back
            await ws.send(json.dumps({"type": "START", "requestId": "req_fence"}))
            tid1 = json.loads(await ws.recv())["turnId"]
            t1 = rt.turn_manager.active_turns[tid1]
            rt.store.release_slot_if_owner(
                device_id="dev_10001", turn_id=tid1, owner_version=t1.owner_version, new_status="EXPIRED"
            )
            ok = await rt.turn_manager.on_asr_final(
                turn_id=tid1, attempt_id=t1.attempt_id, owner_version=t1.owner_version, segments=["滞后文本"]
            )
            assert ok is False
            assert tid1 not in rt.turn_manager.active_turns
            assert t1.asr.closed is True

            # Part B: Complete a turn, then RESUME -> receives BOTH cached RESULT and cached PLAY
            await ws.send(json.dumps({"type": "START", "requestId": "req_replay_play"}))
            tid2 = json.loads(await ws.recv())["turnId"]
            for _, raw in client.build_text_frames(["设置", "闹钟"], turn_id=tid2, epoch=1):
                await ws.send(raw)
            await client.recv_until(ws, lambda m: m.get("type") == "RESULT")
            orig_play = await client.recv_until(ws, lambda m: m.get("type") == "PLAY")

            await ws.send(json.dumps({"type": "RESUME", "turnId": tid2}))
            r_res = await client.recv_until(ws, lambda m: m.get("type") == "RESULT")
            r_play = await client.recv_until(ws, lambda m: m.get("type") == "PLAY")
            assert r_res["resumedCompleted"] is True and r_res["text"] == "设置闹钟"
            assert r_play["resumedCompleted"] is True and r_play["commandId"] == orig_play["commandId"]


async def test_regression_max_utterance_incomplete_expires_no_dialogue() -> None:
    """Review #1: Incomplete input (gap or disconnected without end) hitting max_utterance_ms MUST expire with 0 dialogue calls; continuous streaming may force-truncate."""
    cfg = GatewayConfig(
        max_utterance_ms=250,
        gap_nack_retry_sec=1.0,
        gap_timeout_sec=2.0,
        reconnect_grace_sec=2.0,
    )
    async with run_live_gateway(config=cfg) as (base_url, rt):
        client = SimulatedHardwareClient(http_base_url=base_url)
        assert (await client.authenticate()).status_code == 200

        # Part A: gap + disconnect hits max_utterance_ms -> EXPIRED, 0 dialogue calls
        ws_a = await client.connect_ws()
        await ws_a.send(json.dumps({"type": "START", "requestId": "req_max_gap_disc"}))
        tid_a = json.loads(await ws_a.recv())["turnId"]
        await ws_a.send(encode_frame(tid_a, 1, 0, 0, "TEXT:帮我".encode("utf-8"), codec=CODEC_OPUS))
        await ws_a.send(encode_frame(tid_a, 1, 2, 40, "TEXT:转账".encode("utf-8"), codec=CODEC_OPUS, is_last=True))
        await client.recv_until(ws_a, lambda m: m.get("type") == "ACK" and m.get("missingRanges") == [[1, 1]])
        await ws_a.close()

        await asyncio.sleep(0.40)
        assert tid_a not in rt.turn_manager.active_turns
        assert rt.store.get_turn(tid_a)["status"] == "EXPIRED"
        assert rt.store.get_result(tid_a) is None
        assert rt.store.get_outbox(tid_a) is None
        assert rt.dialogue_service.call_count_by_turn[tid_a] == 0
        slots = {s["device_id"]: s for s in rt.store.list_slots()}
        assert slots["dev_10001"]["active_turn_id"] is None

        # Reconnect after expiry -> explicit TURN_EXPIRED
        async with await client.connect_ws() as ws_check:
            await ws_check.send(json.dumps({"type": "RESUME", "turnId": tid_a}))
            exp_err = await client.recv_until(ws_check, lambda m: m.get("type") == "ERROR")
            assert exp_err["code"] == "TURN_EXPIRED"

            # Part B: connected with open gap hits max_utterance_ms -> EXPIRED, 0 dialogue calls
            await ws_check.send(json.dumps({"type": "START", "requestId": "req_max_gap_conn"}))
            tid_b = json.loads(await ws_check.recv())["turnId"]
            await ws_check.send(encode_frame(tid_b, 1, 0, 0, "TEXT:打开".encode("utf-8"), codec=CODEC_OPUS))
            await ws_check.send(encode_frame(tid_b, 1, 2, 40, "TEXT:空调".encode("utf-8"), codec=CODEC_OPUS))
            err_b = await client.recv_until(ws_check, lambda m: m.get("type") == "ERROR", timeout=2.0)
            assert err_b["code"] == "TURN_EXPIRED"
            assert rt.store.get_turn(tid_b)["status"] == "EXPIRED"
            assert rt.store.get_outbox(tid_b) is None
            assert rt.dialogue_service.call_count_by_turn[tid_b] == 0

        # Part C: disconnected without end boundary hits max_utterance_ms -> EXPIRED, 0 dialogue calls
        ws_c = await client.connect_ws()
        await ws_c.send(json.dumps({"type": "START", "requestId": "req_max_disc_no_end"}))
        tid_c = json.loads(await ws_c.recv())["turnId"]
        await ws_c.send(encode_frame(tid_c, 1, 0, 0, "TEXT:明天".encode("utf-8"), codec=CODEC_OPUS))
        await ws_c.send(encode_frame(tid_c, 1, 1, 20, "TEXT:去".encode("utf-8"), codec=CODEC_OPUS))
        await ws_c.close()

        await asyncio.sleep(0.40)
        assert rt.store.get_turn(tid_c)["status"] == "EXPIRED"
        assert rt.store.get_outbox(tid_c) is None
        assert rt.dialogue_service.call_count_by_turn[tid_c] == 0

        # Part D: genuinely continuous streaming hits max_utterance_ms -> clean forced truncation marked explicitly
        async with await client.connect_ws() as ws_d:
            await ws_d.send(json.dumps({"type": "START", "requestId": "req_max_continuous"}))
            tid_d = json.loads(await ws_d.recv())["turnId"]
            sent_chunks = ["今", "天", "天", "气", "真", "好", "呀", "啊", "哈", "喽"]
            collected: list[dict] = []

            async def _stream_continuously() -> None:
                for idx, ch in enumerate(sent_chunks):
                    await ws_d.send(
                        encode_frame(tid_d, 1, idx, idx * 20, f"TEXT:{ch}".encode("utf-8"), codec=CODEC_OPUS)
                    )
                    await asyncio.sleep(0.035)

            feeder = asyncio.create_task(_stream_continuously())
            try:
                res_d = await client.recv_until(
                    ws_d, lambda m: m.get("type") == "RESULT", timeout=2.0, collected=collected
                )
                await client.recv_until(ws_d, lambda m: m.get("type") == "PLAY", timeout=2.0, collected=collected)
            finally:
                feeder.cancel()
                try:
                    await feeder
                except asyncio.CancelledError:
                    pass

            stop_msgs = [m for m in collected if m.get("type") == "STOP_UPLOAD"]
            assert stop_msgs and stop_msgs[0].get("reason") == "MAX_UTTERANCE_MS"
            cutoff = stop_msgs[0].get("cutoffSeq")
            assert isinstance(cutoff, int) and cutoff >= 1
            assert res_d["text"] == "".join(sent_chunks[: cutoff + 1])
            assert res_d.get("truncated") is True
            assert res_d.get("finishReason") == "MAX_UTTERANCE_MS"
            assert rt.turn_manager.asr_history[tid_d].received_seqs == list(range(cutoff + 1))
            assert rt.dialogue_service.call_count_by_turn[tid_d] == 1


async def test_regression_vad_cutoff_blocks_buffered_future_frames_and_notifies_stop() -> None:
    """Review #2: Once VAD triggers at cutoffSeq=3, buffered out-of-order seq=4 MUST NOT enter ASR and STOP_UPLOAD MUST be pushed."""
    cfg = GatewayConfig(
        vad_silence_threshold_ms=60,
        asr_connect_delay_sec=0.05,
        asr_write_delay_sec=0.03,
    )
    async with run_live_gateway(config=cfg) as (base_url, rt):
        client = SimulatedHardwareClient(http_base_url=base_url)
        assert (await client.authenticate()).status_code == 200

        async with await client.connect_ws() as ws:
            await ws.send(json.dumps({"type": "START", "requestId": "req_vad_cutoff"}))
            tid = json.loads(await ws.recv())["turnId"]

            # Arrival order: 0(speech), 1(silence), 2(silence), 4(later speech), 3(silence -> hits 60ms VAD!)
            await ws.send(encode_frame(tid, 1, 0, 0, "TEXT:打开空调".encode("utf-8"), codec=CODEC_OPUS))
            await ws.send(encode_frame(tid, 1, 1, 20, b"SILENCE", codec=CODEC_OPUS))
            await ws.send(encode_frame(tid, 1, 2, 40, b"SILENCE", codec=CODEC_OPUS))
            await ws.send(encode_frame(tid, 1, 4, 80, "TEXT:后续误入语音".encode("utf-8"), codec=CODEC_OPUS))
            await ws.send(encode_frame(tid, 1, 3, 60, b"SILENCE", codec=CODEC_OPUS))
            # Notice: device sends NO further frames after seq=3

            collected: list[dict] = []
            res = await client.recv_until(ws, lambda m: m.get("type") == "RESULT", timeout=3.0, collected=collected)
            await client.recv_until(ws, lambda m: m.get("type") == "PLAY", timeout=3.0, collected=collected)

            stop_msgs = [m for m in collected if m.get("type") == "STOP_UPLOAD"]
            assert stop_msgs, f"Expected proactive STOP_UPLOAD on VAD cutoff; collected={collected}"
            assert stop_msgs[0].get("reason") == "VAD_SILENCE"
            assert stop_msgs[0].get("cutoffSeq") == 3
            assert res["text"] == "打开空调"
            assert rt.turn_manager.asr_history[tid].received_seqs == [0, 1, 2, 3]
            assert rt.dialogue_service.call_count_by_turn[tid] == 1


async def test_regression_resume_during_pending_dialogue_delivers_play_on_new_conn() -> None:
    """Review #3: Reconnecting & sending RESUME after RESULT while dialogue delivery is still in-flight MUST receive PLAY on the new connection."""
    slow_dialogue = MockDialogueService(response_delay_sec=0.35)
    async with run_live_gateway(dialogue_service=slow_dialogue) as (base_url, rt):
        client = SimulatedHardwareClient(http_base_url=base_url)
        assert (await client.authenticate()).status_code == 200

        ws1 = await client.connect_ws()
        await ws1.send(json.dumps({"type": "START", "requestId": "req_play_inflight"}))
        tid = json.loads(await ws1.recv())["turnId"]
        for _, raw in client.build_text_frames(["设置", "闹钟"], turn_id=tid, epoch=1):
            await ws1.send(raw)

        res1 = await client.recv_until(ws1, lambda m: m.get("type") == "RESULT")
        assert res1["text"] == "设置闹钟"
        # Disconnect immediately before the 350ms dialogue reply arrives
        await ws1.close()

        outbox_mid = rt.store.get_outbox(tid)
        assert outbox_mid is not None and outbox_mid["status"] in ("PENDING", "IN_FLIGHT")

        async with await client.connect_ws() as ws2:
            await ws2.send(json.dumps({"type": "RESUME", "turnId": tid}))
            res2 = await client.recv_until(ws2, lambda m: m.get("type") == "RESULT", timeout=2.0)
            assert res2["resumedCompleted"] is True
            assert res2["text"] == "设置闹钟"
            assert res2.get("playPending") is True

            # New connection MUST receive PLAY automatically without needing a second RESUME
            play2 = await client.recv_until(ws2, lambda m: m.get("type") == "PLAY", timeout=2.0)
            assert play2["turnId"] == tid
            assert play2["commandId"] == f"cmd_{tid}"
            assert "七点的闹钟" in play2["text"]

            # Never re-called ASR or dialogue service
            assert slow_dialogue.call_count_by_turn[tid] == 1
            assert rt.turn_manager.asr_history[tid].received_seqs == [0, 1]

            # Subsequent RESUME still replays cached RESULT + PLAY with the exact same commandId
            await ws2.send(json.dumps({"type": "RESUME", "turnId": tid}))
            res3 = await client.recv_until(ws2, lambda m: m.get("type") == "RESULT", timeout=2.0)
            play3 = await client.recv_until(ws2, lambda m: m.get("type") == "PLAY", timeout=2.0)
            assert res3["resumedCompleted"] is True
            assert play3["commandId"] == play2["commandId"]
            assert slow_dialogue.call_count_by_turn[tid] == 1


async def test_regression_outbox_atomic_claim_prevents_double_dispatch() -> None:
    """Review #4: Fast-Path and background recovery share a single atomic DB outbox claim (PENDING -> IN_FLIGHT)."""
    slow_dialogue = MockDialogueService(response_delay_sec=0.15)
    rt = GatewayRuntime(db_path=":memory:", dialogue_service=slow_dialogue)
    try:
        tid = str(uuid7())
        res = rt.store.acquire_turn_slot(
            device_id="dev_10001",
            request_id="req_claim",
            new_turn_id=tid,
            session_id="sess_claim",
            codec=CODEC_OPUS,
            sample_rate=16000,
            channels=1,
            frame_duration_ms=20,
            attempt_id="att_claim",
        )
        assert res.outcome == "CREATED"
        assert rt.store.finalize_turn_atomic(
            device_id="dev_10001",
            turn_id=tid,
            owner_version=res.owner_version,
            attempt_id="att_claim",
            final_text="测试原子领取",
        )

        # Simulate two independent adapters (e.g. Fast-Path + background worker) racing on the same outbox row
        from voice_gateway.asr_and_dialogue import DialogueDeliveryAdapter

        worker_adapter = DialogueDeliveryAdapter(store=rt.store, dialogue_service=slow_dialogue)
        sent_msgs: list[dict] = []

        async def _sink(msg: dict) -> None:
            sent_msgs.append(msg)

        r1, r2 = await asyncio.gather(
            rt.dialogue_adapter.deliver_fast_path(
                turn_id=tid, device_id="dev_10001", session_id="sess_claim", text="测试原子领取", send_play_cb=_sink
            ),
            worker_adapter.deliver_fast_path(
                turn_id=tid, device_id="dev_10001", session_id="sess_claim", text="测试原子领取", send_play_cb=_sink
            ),
        )
        assert sorted([r1, r2]) == ["ALREADY_CLAIMED", "DELIVERED"]
        assert slow_dialogue.call_count_by_turn[tid] == 1
        assert rt.store.get_outbox(tid)["status"] == "DELIVERED"
    finally:
        await rt.turn_manager.shutdown()
        rt.store.close()


async def test_regression_stream_lost_releases_slot_for_immediate_retry() -> None:
    """P1 fix: TURN_STREAM_LOST (node restart or closed ASR) MUST release DB slot so immediate new START never hits DEVICE_BUSY."""
    async with run_live_gateway() as (base_url, rt):
        client = SimulatedHardwareClient(http_base_url=base_url)
        assert (await client.authenticate()).status_code == 200

        async with await client.connect_ws() as ws:
            # Case A: simulate node restart (DB slot still occupied, active_turns wiped)
            await ws.send(json.dumps({"type": "START", "requestId": "req_lost_restart"}))
            tid1 = json.loads(await ws.recv())["turnId"]
            old_turn1 = rt.turn_manager.active_turns.pop(tid1)
            rt.turn_manager._cancel_all_timers(old_turn1)
            rt.turn_manager._cancel_task(old_turn1.writer_task)
            await old_turn1.asr.close()

            await ws.send(json.dumps({"type": "RESUME", "turnId": tid1}))
            err1 = await client.recv_until(ws, lambda m: m.get("type") == "ERROR")
            assert err1["code"] == "TURN_STREAM_LOST"
            assert rt.store.get_turn(tid1)["status"] == "FAILED"
            slots = {s["device_id"]: s for s in rt.store.list_slots()}
            assert slots["dev_10001"]["active_turn_id"] is None

            # Immediate fresh START MUST succeed (not DEVICE_BUSY!)
            await ws.send(json.dumps({"type": "START", "requestId": "req_after_lost_1"}))
            ack2 = json.loads(await ws.recv())
            assert ack2["type"] == "START_ACK"
            tid2 = ack2["turnId"]

            # Case B: ASR stream closed while turn still in active_turns
            await rt.turn_manager.active_turns[tid2].asr.close()
            await ws.send(json.dumps({"type": "RESUME", "turnId": tid2}))
            err2 = await client.recv_until(ws, lambda m: m.get("type") == "ERROR")
            assert err2["code"] == "TURN_STREAM_LOST"
            assert tid2 not in rt.turn_manager.active_turns
            assert rt.store.get_turn(tid2)["status"] == "FAILED"
            slots = {s["device_id"]: s for s in rt.store.list_slots()}
            assert slots["dev_10001"]["active_turn_id"] is None

            # Case C: idempotent START hit after in-memory loss also releases slot cleanly
            await ws.send(json.dumps({"type": "START", "requestId": "req_lost_idem"}))
            tid3 = json.loads(await ws.recv())["turnId"]
            old_turn3 = rt.turn_manager.active_turns.pop(tid3)
            rt.turn_manager._cancel_all_timers(old_turn3)
            rt.turn_manager._cancel_task(old_turn3.writer_task)
            await old_turn3.asr.close()

            await ws.send(json.dumps({"type": "START", "requestId": "req_lost_idem"}))
            err3 = await client.recv_until(ws, lambda m: m.get("type") == "ERROR")
            assert err3["code"] == "TURN_STREAM_LOST"
            await ws.send(json.dumps({"type": "START", "requestId": "req_fresh_ok"}))
            ack4 = json.loads(await ws.recv())
            assert ack4["type"] == "START_ACK"


async def test_regression_stream_idle_tail_loss_expires_no_dialogue() -> None:
    """P2 fix: Tail packets lost while TCP stays open MUST expire via idle timeout (0 dialogue calls), while backpressure pauses idle timer."""
    # Part A: stalled half-utterance with open TCP expires cleanly without calling dialogue
    cfg_idle = GatewayConfig(frame_idle_timeout_sec=0.18, max_utterance_ms=800)
    async with run_live_gateway(config=cfg_idle) as (base_url, rt):
        client = SimulatedHardwareClient(http_base_url=base_url)
        assert (await client.authenticate()).status_code == 200

        async with await client.connect_ws() as ws:
            await ws.send(json.dumps({"type": "START", "requestId": "req_idle_stall"}))
            tid = json.loads(await ws.recv())["turnId"]
            await ws.send(encode_frame(tid, 1, 0, 0, "TEXT:帮我".encode("utf-8"), codec=CODEC_OPUS))
            await ws.send(encode_frame(tid, 1, 1, 20, "TEXT:转账".encode("utf-8"), codec=CODEC_OPUS))
            # Freeze without sending tail/END while TCP stays open
            err = await client.recv_until(ws, lambda m: m.get("type") == "ERROR", timeout=1.5)
            assert err["code"] == "TURN_EXPIRED"
            assert rt.store.get_turn(tid)["status"] == "EXPIRED"
            assert rt.store.get_result(tid) is None
            assert rt.store.get_outbox(tid) is None
            assert rt.dialogue_service.call_count_by_turn[tid] == 0

    # Part B: idle timer MUST pause during backpressure (rwnd=0) so slow ASR never falsely expires healthy turn
    cfg_bp = GatewayConfig(
        queue_capacity=2,
        frame_idle_timeout_sec=0.14,
        asr_connect_delay_sec=0.22,
        asr_write_delay_sec=0.04,
    )
    async with run_live_gateway(config=cfg_bp) as (base_url, _rt):
        client = SimulatedHardwareClient(http_base_url=base_url)
        assert (await client.authenticate()).status_code == 200
        async with await client.connect_ws() as ws:
            await ws.send(json.dumps({"type": "START", "requestId": "req_idle_bp"}))
            tid = json.loads(await ws.recv())["turnId"]
            frames = client.build_text_frames(["慢", "消", "费"], turn_id=tid, epoch=1)
            await ws.send(frames[0][1])
            await ws.send(frames[1][1])
            await client.recv_until(ws, lambda m: m.get("type") == "ACK" and m.get("rwnd") == 0)
            await client.recv_until(ws, lambda m: m.get("type") == "ACK" and m.get("rwnd", 0) >= 1, timeout=2.0)
            await ws.send(frames[2][1])
            res = await client.recv_until(ws, lambda m: m.get("type") == "RESULT", timeout=2.0)
            assert res["text"] == "慢消费"


async def test_regression_reclaimed_slot_cleans_memory_and_asr_timeout_guards() -> None:
    """P2 fix: Same-node hard_slot_ttl reclaim cleans leaked TurnContext/ASR; ASR finish timeout fails cleanly and RESUME returns TURN_STREAM_LOST."""
    # Part A: same-node hard_slot_ttl reclaim cleans old in-memory turn & closes ASR handle
    cfg_reclaim = GatewayConfig(
        hard_slot_ttl_sec=0.15,
        max_utterance_ms=5_000,
        frame_idle_timeout_sec=5.0,
    )
    async with run_live_gateway(config=cfg_reclaim) as (base_url, rt):
        client = SimulatedHardwareClient(http_base_url=base_url)
        assert (await client.authenticate()).status_code == 200
        async with await client.connect_ws() as ws:
            await ws.send(json.dumps({"type": "START", "requestId": "req_old_ttl"}))
            tid1 = json.loads(await ws.recv())["turnId"]
            old_asr = rt.turn_manager.active_turns[tid1].asr
            await asyncio.sleep(0.22)

            await ws.send(json.dumps({"type": "START", "requestId": "req_new_reclaim"}))
            ack2 = json.loads(await ws.recv())
            assert ack2["type"] == "START_ACK"
            tid2 = ack2["turnId"]
            assert tid1 not in rt.turn_manager.active_turns
            assert list(rt.turn_manager.active_turns.keys()) == [tid2]
            assert old_asr.closed is True

    # Part B: hanging ASR finish times out cleanly, releases slot, and RESUME returns TURN_STREAM_LOST
    cfg_asr_to = GatewayConfig(
        asr_finish_delay_sec=0.50,
        asr_finish_timeout_sec=0.12,
    )
    async with run_live_gateway(config=cfg_asr_to) as (base_url, rt):
        client = SimulatedHardwareClient(http_base_url=base_url)
        assert (await client.authenticate()).status_code == 200
        async with await client.connect_ws() as ws:
            await ws.send(json.dumps({"type": "START", "requestId": "req_asr_to"}))
            tid = json.loads(await ws.recv())["turnId"]
            for _, raw in client.build_text_frames(["卡", "住"], turn_id=tid, epoch=1):
                await ws.send(raw)

            err = await client.recv_until(ws, lambda m: m.get("type") == "ERROR", timeout=2.0)
            assert err["code"] == "ASR_TIMEOUT"
            assert tid not in rt.turn_manager.active_turns
            slots = {s["device_id"]: s for s in rt.store.list_slots()}
            assert slots["dev_10001"]["active_turn_id"] is None

            await ws.send(json.dumps({"type": "RESUME", "turnId": tid}))
            r_err = await client.recv_until(ws, lambda m: m.get("type") == "ERROR", timeout=2.0)
            assert r_err["code"] == "TURN_STREAM_LOST"


async def test_regression_cross_device_isolation_end_finalizing_resume_and_outbox_guard() -> None:
    """P2 fixes: cross-device turnId returns TURN_NOT_FOUND, duplicate END after COMPLETED returns STOP_UPLOAD, FINALIZING RESUME emits STOP_UPLOAD & delivers RESULT/PLAY, and outbox update is status-guarded."""
    cfg = GatewayConfig(asr_finish_delay_sec=0.22, asr_finish_timeout_sec=2.0)
    async with run_live_gateway(config=cfg) as (base_url, rt):
        client_a = SimulatedHardwareClient(
            http_base_url=base_url, device_id="dev_10001", sn="SN20260001", device_secret="secret_dev_10001"
        )
        client_b = SimulatedHardwareClient(
            http_base_url=base_url, device_id="dev_10002", sn="SN20260002", device_secret="secret_dev_10002"
        )
        assert (await client_a.authenticate()).status_code == 200
        assert (await client_b.authenticate()).status_code == 200

        ws_a1 = await client_a.connect_ws()
        ws_b = await client_b.connect_ws()
        try:
            await ws_a1.send(json.dumps({"type": "START", "requestId": "req_iso_a"}))
            tid = json.loads(await ws_a1.recv())["turnId"]

            # Cross-device audio frame & END MUST get TURN_NOT_FOUND (never STALE_EPOCH leak)
            await ws_b.send(encode_frame(tid, 1, 0, 0, b"TEXT:evil", codec=CODEC_OPUS))
            err_b1 = json.loads(await ws_b.recv())
            assert err_b1["code"] == "TURN_NOT_FOUND"

            await ws_b.send(json.dumps({"type": "END", "turnId": tid, "lastSeq": 0}))
            err_b2 = json.loads(await ws_b.recv())
            assert err_b2["code"] == "TURN_NOT_FOUND"

            # Stream utterance to FINALIZING, then disconnect & RESUME during FINALIZING
            for _, raw in client_a.build_text_frames(["收", "尾"], turn_id=tid, epoch=1):
                await ws_a1.send(raw)
            await asyncio.sleep(0.05)
            await ws_a1.close()

            async with await client_a.connect_ws() as ws_a2:
                await ws_a2.send(json.dumps({"type": "RESUME", "turnId": tid}))
                collected: list[dict] = []
                res = await client_a.recv_until(
                    ws_a2, lambda m: m.get("type") == "RESULT", timeout=2.5, collected=collected
                )
                assert res["text"] == "收尾"
                play = await client_a.recv_until(
                    ws_a2, lambda m: m.get("type") == "PLAY", timeout=2.5, collected=collected
                )
                assert "收尾" in play["text"]
                # Verify FINALIZING resume sent RESUME_ACK(finalizing=True) + STOP_UPLOAD
                r_acks = [m for m in collected if m.get("type") == "RESUME_ACK"]
                assert r_acks and r_acks[0].get("finalizing") is True
                assert any(m.get("type") == "STOP_UPLOAD" for m in collected)

                # Duplicate END after COMPLETED returns STOP_UPLOAD (not TURN_NOT_FOUND)
                await ws_a2.send(json.dumps({"type": "END", "turnId": tid, "lastSeq": 1}))
                dup_end = json.loads(await ws_a2.recv())
                assert dup_end["type"] == "STOP_UPLOAD"

                # Outbox status guard: late stale reset to PENDING cannot overwrite DELIVERED
                assert rt.store.get_outbox(tid)["status"] == "DELIVERED"
                assert rt.store.update_outbox_status(turn_id=tid, status="PENDING", expected_status="IN_FLIGHT") is False
                assert rt.store.get_outbox(tid)["status"] == "DELIVERED"
        finally:
            await ws_a1.close()
            await ws_b.close()




