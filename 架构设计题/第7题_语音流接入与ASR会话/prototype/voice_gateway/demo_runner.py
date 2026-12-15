"""Interactive 5-scenario hardware simulator runner for the live web visualization dashboard.

Uses the exact same SimulatedHardwareClient (real HTTP HMAC auth + real WS Bearer upgrade +
real 40-byte Big-Endian binary frames) as the pytest acceptance suite.
"""

from __future__ import annotations

import asyncio
import json
import secrets
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from voice_gateway.device_client import SimulatedHardwareClient

if TYPE_CHECKING:
    from voice_gateway.app import GatewayRuntime


SCENARIO_META: list[dict[str, str]] = [
    {
        "id": "normal",
        "title": "① 正常全链路说话",
        "subtitle": "HTTPS鉴权 → WSS建连 → 逐帧推流 → 实时识别 → 唯一落库与播报",
        "badge": "题1 + B问",
    },
    {
        "id": "reorder_nack",
        "title": "② 乱序 + 重复 + 丢包 NACK",
        "subtitle": "故意发 0,1,1(重),3,4[缺2] → Pending[W]暂存催补 → 补2后零重零漏",
        "badge": "题2 + A问",
    },
    {
        "id": "reconnect_epoch",
        "title": "③ 断网续传 + 旧 epoch=1 拦截",
        "subtitle": "说到一半断网 RESUME 切 epoch=2 → 拦截旧连接幽灵包 → 0~3 绝不重识",
        "badge": "题3 核心",
    },
    {
        "id": "concurrent_busy",
        "title": "④ 同设备并发拦截 + 跨连接无死锁重试",
        "subtitle": "新唤醒返回 DEVICE_BUSY → 同 requestId 换连接重试自动升 epoch 接管",
        "badge": "题4 核心",
    },
    {
        "id": "backpressure_stoploss",
        "title": "⑤ 背压 rwnd=0 唤醒 + UNKNOWN 止损",
        "subtitle": "慢 ASR 撑满队列推 rwnd=0(不误发NACK) → 低水位唤醒 → 无幂等超时标 UNKNOWN",
        "badge": "高阶边界",
    },
]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


@dataclass
class DemoSummary:
    scenario: str
    passed: bool
    turn_id: str | None
    final_text: str | None
    asr_received_seqs: list[int]
    dialogue_call_count: int
    outbox_status: str | None
    highlights: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario,
            "passed": self.passed,
            "turnId": self.turn_id,
            "finalText": self.final_text,
            "asrReceivedSeqs": self.asr_received_seqs,
            "dialogueCallCount": self.dialogue_call_count,
            "outboxStatus": self.outbox_status,
            "highlights": self.highlights,
        }


class DemoRunner:
    """Executes visual paced hardware simulations against the live gateway server."""

    def __init__(self, runtime: GatewayRuntime) -> None:
        self.runtime = runtime
        self._run_lock = asyncio.Lock()
        self.current_scenario: str | None = None

    async def _step(self, title: str, detail: str, level: str = "info") -> None:
        await self.runtime.monitor.emit(
            "DEMO_STEP",
            {"scenario": self.current_scenario, "title": title, "detail": detail, "level": level},
        )

    async def _auth_or_raise(self, client: SimulatedHardwareClient) -> None:
        resp = await client.authenticate()
        _require(
            resp.status_code == 200,
            f"Device auth failed: HTTP {resp.status_code} body={resp.text[:200]}",
        )

    async def run_scenario(self, scenario_id: str, http_base_url: str, *, fast: bool = False) -> dict[str, Any]:
        if self._run_lock.locked():
            raise RuntimeError("DEMO_ALREADY_RUNNING")

        valid_ids = {s["id"] for s in SCENARIO_META}
        if scenario_id not in valid_ids:
            raise KeyError(f"UNKNOWN_SCENARIO:{scenario_id}")

        pace = 0.02 if fast else 1.0

        async with self._run_lock:
            self.current_scenario = scenario_id
            await self.runtime.monitor.emit("DEMO_STARTED", {"scenario": scenario_id})
            try:
                if scenario_id == "normal":
                    summary = await self._run_normal(http_base_url, pace)
                elif scenario_id == "reorder_nack":
                    summary = await self._run_reorder_nack(http_base_url, pace)
                elif scenario_id == "reconnect_epoch":
                    summary = await self._run_reconnect_epoch(http_base_url, pace)
                elif scenario_id == "concurrent_busy":
                    summary = await self._run_concurrent_busy(http_base_url, pace)
                else:
                    summary = await self._run_backpressure_stoploss(http_base_url, pace)

                result = summary.to_dict()
                await self.runtime.monitor.emit("DEMO_FINISHED", result)
                return result
            except Exception as exc:
                await self.runtime.monitor.emit(
                    "DEMO_FAILED",
                    {"scenario": scenario_id, "error": f"{type(exc).__name__}: {exc}"},
                )
                raise
            finally:
                self.current_scenario = None

    # ------------------------------------------------------------------
    # Scenario 1: Normal End-to-End Flow
    # ------------------------------------------------------------------
    async def _run_normal(self, base_url: str, pace: float) -> DemoSummary:
        client = SimulatedHardwareClient(http_base_url=base_url)
        await self._step("1. 开机鉴权", "发送 POST /v1/devices/auth（deviceId + sn + HMAC + nonce）换取短期 JWT")
        await self._auth_or_raise(client)
        await asyncio.sleep(0.32 * pace)

        chunks = ["帮", "我", "设", "置", "明早", "七点", "的", "闹钟"]
        req_id = f"demo_normal_{secrets.token_hex(4)}"

        async with await client.connect_ws() as ws:
            await self._step("2. 唤醒建轮次", f"携 Bearer Token 建连 WSS，发送 START(requestId={req_id})")
            await ws.send(
                json.dumps(
                    {
                        "type": "START",
                        "requestId": req_id,
                        "audio": {"codec": "OPUS", "sampleRate": 16000, "channels": 1, "frameDurationMs": 20},
                    }
                )
            )
            start_ack = json.loads(await ws.recv())
            _require(start_ack.get("type") == "START_ACK", f"Expected START_ACK, got {start_ack}")
            turn_id = start_ack["turnId"]
            await asyncio.sleep(0.32 * pace)

            await self._step("3. 流式推帧", "按 20ms 切帧打包 40 字节二进制头，依次发送 seq=0..7（末帧 isLast=1）")
            for _, raw in client.build_text_frames(chunks, turn_id=turn_id, epoch=1):
                await ws.send(raw)
                await asyncio.sleep(0.20 * pace)

            result = await client.recv_until(ws, lambda m: m.get("type") == "RESULT")
            play = await client.recv_until(ws, lambda m: m.get("type") == "PLAY")
            await self._step(
                "4. 识别落库并播报完成",
                f"最终文本「{result['text']}」唯一落库，下发播报「{play['text']}」",
                level="success",
            )

        asr = self.runtime.turn_manager.asr_history[turn_id]
        outbox = self.runtime.store.get_outbox(turn_id)
        return DemoSummary(
            scenario="normal",
            passed=result["text"] == "帮我设置明早七点的闹钟" and asr.received_seqs == list(range(8)),
            turn_id=turn_id,
            final_text=result["text"],
            asr_received_seqs=list(asr.received_seqs),
            dialogue_call_count=self.runtime.dialogue_service.call_count_by_turn[turn_id],
            outbox_status=outbox["status"] if outbox else None,
            highlights=[
                "HTTPS HMAC+nonce 鉴权通过并换取短期 JWT",
                "按 5 帧 / 100ms 合并累计 ACK，降低 80% 下行包量",
                "ASR 严格按序消费 0..7，对话服务仅调用 1 次",
            ],
        )

    # ------------------------------------------------------------------
    # Scenario 2: Out-of-order + Duplicate + Missing Frame NACK
    # ------------------------------------------------------------------
    async def _run_reorder_nack(self, base_url: str, pace: float) -> DemoSummary:
        client = SimulatedHardwareClient(http_base_url=base_url)
        await self._auth_or_raise(client)
        chunks = ["帮", "我", "设", "置", "明早", "七点", "的", "闹钟"]
        req_id = f"demo_reorder_{secrets.token_hex(4)}"

        async with await client.connect_ws() as ws:
            await ws.send(json.dumps({"type": "START", "requestId": req_id}))
            start_ack = json.loads(await ws.recv())
            _require(start_ack.get("type") == "START_ACK", f"Expected START_ACK, got {start_ack}")
            turn_id = start_ack["turnId"]
            frames = dict(client.build_text_frames(chunks, turn_id=turn_id, epoch=1))

            await self._step("1. 正常发送前两帧", "发送 seq=0(帮)、seq=1(我)，nextSeq 推进至 2")
            await ws.send(frames[0])
            await asyncio.sleep(0.22 * pace)
            await ws.send(frames[1])
            await asyncio.sleep(0.30 * pace)

            await self._step("2. 制造重复帧", "故意重发 seq=1(我) → seq < nextSeq 直接丢弃去重！", level="warn")
            await ws.send(frames[1])
            await asyncio.sleep(0.45 * pace)

            await self._step(
                "3. 故意丢弃 seq=2，乱序发送 seq=3、4",
                "观察右侧 Pending[W] 窗口：[缺2] 闪烁，[3][4] 暂存候车室并触发 missingRanges=[[2,2]]！",
                level="warn",
            )
            await ws.send(frames[3])
            await asyncio.sleep(0.28 * pace)
            await ws.send(frames[4])
            nack = await client.recv_until(
                ws, lambda m: m.get("type") == "ACK" and m.get("missingRanges") == [[2, 2]]
            )
            # Keep comfortable ~500ms safety margin below default gap_timeout_sec=1.5s
            await asyncio.sleep(0.65 * pace)

            await self._step(
                "4. 收到 NACK，精准补发 seq=2(设)",
                f"服务端回报 missingRanges={nack['missingRanges']}；补发 seq=2 瞬间，2、3、4 连成一片推入有序队列，nextSeq: 2 → 5！",
                level="success",
            )
            await ws.send(frames[2])
            await asyncio.sleep(0.60 * pace)

            await self._step("5. 继续发送剩余帧 5..7", "补发 seq=5(七点)、6(的)、7(闹钟, isLast=1) 完成识别")
            for seq in (5, 6, 7):
                await ws.send(frames[seq])
                await asyncio.sleep(0.20 * pace)

            result = await client.recv_until(ws, lambda m: m.get("type") == "RESULT")
            await client.recv_until(ws, lambda m: m.get("type") == "PLAY")

        asr = self.runtime.turn_manager.asr_history[turn_id]
        outbox = self.runtime.store.get_outbox(turn_id)
        return DemoSummary(
            scenario="reorder_nack",
            passed=result["text"] == "帮我设置明早七点的闹钟" and asr.received_seqs == list(range(8)),
            turn_id=turn_id,
            final_text=result["text"],
            asr_received_seqs=list(asr.received_seqs),
            dialogue_call_count=self.runtime.dialogue_service.call_count_by_turn[turn_id],
            outbox_status=outbox["status"] if outbox else None,
            highlights=[
                "重复帧 seq=1 被 seq < nextSeq 直接拦截丢弃",
                "乱序帧 3,4 暂存 Pending[W] 并触发精准 NACK [[2,2]]",
                "补发 seq=2 后 2,3,4 连续排空，ASR 顺序收到 [0..7] 零重零漏",
            ],
        )

    # ------------------------------------------------------------------
    # Scenario 3: Disconnect Reconnect (RESUME) + Old epoch=1 Block
    # ------------------------------------------------------------------
    async def _run_reconnect_epoch(self, base_url: str, pace: float) -> DemoSummary:
        client = SimulatedHardwareClient(http_base_url=base_url)
        await self._auth_or_raise(client)
        chunks = ["帮", "我", "设", "置", "明早", "七点", "的闹钟"]
        req_id = f"demo_resume_{secrets.token_hex(4)}"

        ws_old = await client.connect_ws()
        ws_new = None
        try:
            await ws_old.send(json.dumps({"type": "START", "requestId": req_id}))
            start_ack = json.loads(await ws_old.recv())
            _require(start_ack.get("type") == "START_ACK", f"Expected START_ACK, got {start_ack}")
            turn_id = start_ack["turnId"]
            frames_e1 = dict(client.build_text_frames(chunks, turn_id=turn_id, epoch=1))

            await self._step("1. 旧连接 (epoch=1) 推送前半句", "发送 seq=0..3（帮我设置），观察 sentSeq 与 nextSeq 推进")
            for seq in (0, 1, 2, 3):
                await ws_old.send(frames_e1[seq])
                await asyncio.sleep(0.22 * pace)
            await client.recv_until(ws_old, lambda m: m.get("type") == "PARTIAL" and m.get("sentSeq", -1) >= 3)
            await asyncio.sleep(0.35 * pace)

            await self._step(
                "2. ⚡ 模拟中途断网，新建 WSS 发送 RESUME",
                "新连接发 RESUME(turnId, lastAckSeq=1) → 服务端原子切换连接，递增 epoch: 1 → 2，返回权威 nextSeq=4！",
                level="warn",
            )
            ws_new = await client.connect_ws()
            await ws_new.send(json.dumps({"type": "RESUME", "turnId": turn_id, "lastAckSeq": 1}))
            resume_ack = json.loads(await ws_new.recv())
            _require(
                resume_ack.get("epoch") == 2 and resume_ack.get("nextSeq") == 4,
                f"Unexpected RESUME_ACK: {resume_ack}",
            )
            await asyncio.sleep(0.65 * pace)

            await self._step(
                "3. 🛡️ 模拟旧连接幽灵包（携带旧 epoch=1）晚到",
                "旧连接发来 epoch=1 的延迟帧 seq=4 → 服务端校验 epoch(1)!=current(2)，立刻拦截拒绝 STALE_EPOCH！",
                level="danger",
            )
            await ws_old.send(frames_e1[4])
            stale_err = await client.recv_until(ws_old, lambda m: m.get("type") == "ERROR")
            _require(stale_err.get("code") == "STALE_EPOCH", f"Expected STALE_EPOCH, got {stale_err}")
            await ws_old.close()
            await asyncio.sleep(0.65 * pace)

            await self._step(
                "4. 新连接 (epoch=2) 补发与续传",
                "故意重发已确认的 seq=2,3（服务端幂等去重绝不重识），再发未确认的 seq=4..6（明早七点的闹钟）",
                level="success",
            )
            frames_e2 = dict(client.build_text_frames(chunks, turn_id=turn_id, epoch=2))
            for seq in (2, 3, 4, 5, 6):
                await ws_new.send(frames_e2[seq])
                await asyncio.sleep(0.22 * pace)

            result = await client.recv_until(ws_new, lambda m: m.get("type") == "RESULT")
            await client.recv_until(ws_new, lambda m: m.get("type") == "PLAY")
        finally:
            await ws_old.close()
            if ws_new is not None:
                await ws_new.close()

        asr = self.runtime.turn_manager.asr_history[turn_id]
        outbox = self.runtime.store.get_outbox(turn_id)
        return DemoSummary(
            scenario="reconnect_epoch",
            passed=result["text"] == "帮我设置明早七点的闹钟" and asr.received_seqs == list(range(7)),
            turn_id=turn_id,
            final_text=result["text"],
            asr_received_seqs=list(asr.received_seqs),
            dialogue_call_count=self.runtime.dialogue_service.call_count_by_turn[turn_id],
            outbox_status=outbox["status"] if outbox else None,
            highlights=[
                "RESUME 原子递增 epoch (1 → 2) 并下发权威断点 nextSeq=4",
                "旧连接延迟包 (epoch=1) 被 STALE_EPOCH 精准拦截",
                "已送 ASR 的 0..3 绝未重复识别，最终完整拼接且对话只执行 1 次",
            ],
        )

    # ------------------------------------------------------------------
    # Scenario 4: Concurrent START (DEVICE_BUSY + Cross-Conn Idempotent Retry)
    # ------------------------------------------------------------------
    async def _run_concurrent_busy(self, base_url: str, pace: float) -> DemoSummary:
        client = SimulatedHardwareClient(http_base_url=base_url)
        await self._auth_or_raise(client)
        req_a = f"demo_wakeA_{secrets.token_hex(4)}"
        req_b = f"demo_wakeB_{secrets.token_hex(4)}"

        ws1 = await client.connect_ws()
        ws2 = await client.connect_ws()
        try:
            await self._step("1. 连接 1 发起首次唤醒 START", f"requestId={req_a} 原子占领 dev_10001 话筒槽位（epoch=1）")
            await ws1.send(json.dumps({"type": "START", "requestId": req_a}))
            ack1 = json.loads(await ws1.recv())
            _require(ack1.get("type") == "START_ACK", f"Expected START_ACK, got {ack1}")
            turn_id = ack1["turnId"]
            await asyncio.sleep(0.50 * pace)

            await self._step(
                "2. 🚫 连接 2 发起不同唤醒并发 START",
                f"发送新 requestId={req_b} → DB 事务锁检测到设备已有活跃轮次，直接拒绝返回 DEVICE_BUSY！",
                level="danger",
            )
            await ws2.send(json.dumps({"type": "START", "requestId": req_b}))
            busy = json.loads(await ws2.recv())
            _require(busy.get("code") == "DEVICE_BUSY", f"Expected DEVICE_BUSY, got {busy}")
            await asyncio.sleep(0.70 * pace)

            await self._step(
                "3. 🔁 模拟 START_ACK 丢失后换连接重试同一 requestId",
                f"连接 1 断开，连接 2 重发相同 requestId={req_a} → 幂等命中原 turnId 并自动递增 epoch: 1 → 2 接管，无死锁！",
                level="warn",
            )
            await ws1.close()
            await asyncio.sleep(0.22 * pace)
            await ws2.send(json.dumps({"type": "START", "requestId": req_a}))
            idem_ack = json.loads(await ws2.recv())
            _require(
                idem_ack.get("turnId") == turn_id and idem_ack.get("epoch") == 2,
                f"Expected idempotent takeover epoch=2, got {idem_ack}",
            )
            await asyncio.sleep(0.45 * pace)

            await self._step("4. 新连接使用 epoch=2 推流完成", "发送音频帧验证接管后全链路畅通无阻")
            chunks = ["并发", "互斥", "测试", "通过"]
            for _, raw in client.build_text_frames(chunks, turn_id=turn_id, epoch=2):
                await ws2.send(raw)
                await asyncio.sleep(0.20 * pace)

            result = await client.recv_until(ws2, lambda m: m.get("type") == "RESULT")
            await client.recv_until(ws2, lambda m: m.get("type") == "PLAY")
        finally:
            await ws1.close()
            await ws2.close()

        asr = self.runtime.turn_manager.asr_history[turn_id]
        outbox = self.runtime.store.get_outbox(turn_id)
        return DemoSummary(
            scenario="concurrent_busy",
            passed=result["text"] == "并发互斥测试通过",
            turn_id=turn_id,
            final_text=result["text"],
            asr_received_seqs=list(asr.received_seqs),
            dialogue_call_count=self.runtime.dialogue_service.call_count_by_turn[turn_id],
            outbox_status=outbox["status"] if outbox else None,
            highlights=[
                "同设备并发新唤醒被 SQLite BEGIN IMMEDIATE 原子拦截返回 DEVICE_BUSY",
                "同 requestId 换新连接重试时自动接管并升 epoch=2，彻底杜绝 active_conn 死锁",
            ],
        )

    # ------------------------------------------------------------------
    # Scenario 5: Backpressure rwnd=0 Wakeup + Non-Idempotent UNKNOWN Stop-Loss
    # ------------------------------------------------------------------
    async def _run_backpressure_stoploss(self, base_url: str, pace: float) -> DemoSummary:
        cfg = self.runtime.config
        dlg = self.runtime.dialogue_service
        saved = (
            cfg.queue_capacity,
            cfg.asr_write_delay_sec,
            cfg.asr_connect_delay_sec,
            dlg.supports_idempotency,
            dlg.simulate_timeout,
        )
        cfg.queue_capacity = 4
        cfg.asr_write_delay_sec = 0.05 if pace < 0.1 else 0.30
        cfg.asr_connect_delay_sec = 0.05 if pace < 0.1 else 0.16
        dlg.supports_idempotency = False
        dlg.simulate_timeout = True

        try:
            client = SimulatedHardwareClient(http_base_url=base_url)
            await self._auth_or_raise(client)
            req_id = f"demo_bp_{secrets.token_hex(4)}"
            chunks = ["背", "压", "与", "止", "损", "演", "示"]

            async with await client.connect_ws() as ws:
                await self._step(
                    "1. 切换慢速 ASR + 4 槽小队列 + 无幂等超时对话服务",
                    "临时设置 RingBuffer[B=4]、ASR 慢消费，模拟下游拥塞与外部接口超时",
                )
                await ws.send(json.dumps({"type": "START", "requestId": req_id}))
                start_ack = json.loads(await ws.recv())
                _require(start_ack.get("type") == "START_ACK", f"Expected START_ACK, got {start_ack}")
                turn_id = start_ack["turnId"]
                frames = client.build_text_frames(chunks, turn_id=turn_id, epoch=1)

                await self._step(
                    "2. 突发推入 6 帧打满 RingBuffer[4]",
                    "观察右侧队列水位条变红 100%，服务端推 rwnd=0（且 missingRanges=[] 绝不误发 NACK）！",
                    level="warn",
                )
                for _, raw in frames[:6]:
                    await ws.send(raw)

                bp_ack = await client.recv_until(ws, lambda m: m.get("type") == "ACK" and m.get("rwnd") == 0)
                _require(bp_ack.get("missingRanges") == [], f"Unexpected missingRanges under backpressure: {bp_ack}")

                await self._step(
                    "3. ⏸️ 设备收到 rwnd=0 暂停上行，等待低水位自动唤醒",
                    "慢 ASR 逐帧消费，水位降回 ≤50% 时服务端主动推送 rwnd >= 2 解除背压！",
                    level="info",
                )
                wake_ack = await client.recv_until(
                    ws, lambda m: m.get("type") == "ACK" and m.get("rwnd", 0) >= 2, timeout=5.0
                )
                await self._step(
                    "4. ▶️ 收到低水位唤醒，恢复发送末帧",
                    f"服务端推送 rwnd={wake_ack['rwnd']}，补发最后一帧完成整句识别",
                    level="success",
                )
                await ws.send(frames[6][1])

                result = await client.recv_until(ws, lambda m: m.get("type") == "RESULT", timeout=5.0)
                fallback_play = await client.recv_until(ws, lambda m: m.get("type") == "PLAY", timeout=5.0)
                await self._step(
                    "5. 🛡️ 外部无幂等对话服务超时 → 己方标 UNKNOWN 止损",
                    f"拒绝盲目重试（调用次数=1），下发兜底播报「{fallback_play['text']}」",
                    level="danger",
                )

            asr = self.runtime.turn_manager.asr_history[turn_id]
            outbox = self.runtime.store.get_outbox(turn_id)
            return DemoSummary(
                scenario="backpressure_stoploss",
                passed=(
                    result["text"] == "".join(chunks)
                    and outbox is not None
                    and outbox["status"] == "UNKNOWN"
                    and dlg.call_count_by_turn[turn_id] == 1
                ),
                turn_id=turn_id,
                final_text=result["text"],
                asr_received_seqs=list(asr.received_seqs),
                dialogue_call_count=dlg.call_count_by_turn[turn_id],
                outbox_status=outbox["status"] if outbox else None,
                highlights=[
                    "队列满时下发 rwnd=0 且 missingRanges=[]，绝不误发 NACK",
                    "排空至 50% 低水位后自动推送 rwnd>=2 唤醒设备上行，零丢帧",
                    "无幂等对话超时后己方适配器标 UNKNOWN 止损（调用次数严格 = 1）并兜底播报",
                ],
            )
        finally:
            (
                cfg.queue_capacity,
                cfg.asr_write_delay_sec,
                cfg.asr_connect_delay_sec,
                dlg.supports_idempotency,
                dlg.simulate_timeout,
            ) = saved
