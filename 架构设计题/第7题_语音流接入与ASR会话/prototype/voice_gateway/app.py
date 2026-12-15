"""FastAPI + WebSocket voice ingress gateway (HTTP auth, WSS /v1/voice, read-only /ws/monitor)."""

from __future__ import annotations

import json
import secrets
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import jwt
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel

from voice_gateway.asr_and_dialogue import DialogueDeliveryAdapter, MockDialogueService
from voice_gateway.buffers import InMemoryTTLCache
from voice_gateway.demo_runner import SCENARIO_META, DemoRunner
from voice_gateway.protocol import ProtocolError, decode_frame, verify_auth_signature
from voice_gateway.store import AuthoritativeStore
from voice_gateway.turn_manager import ConnectionHandle, GatewayConfig, MonitorHub, TurnManager

STATIC_DIR = Path(__file__).resolve().parent / "static"

JWT_SECRET = "voice-gateway-demo-jwt-secret-key-2026"
JWT_AUDIENCE = "voice-gateway"
JWT_TTL_SEC = 1800
AUTH_CLOCK_SKEW_SEC = 300
NONCE_TTL_SEC = 660


class DeviceAuthRequest(BaseModel):
    deviceId: str
    sn: str
    timestamp: int
    nonce: str
    signature: str


class GatewayRuntime:
    """Container holding all gateway components for easy testing and live inspection."""

    def __init__(
        self,
        *,
        db_path: str = ":memory:",
        config: GatewayConfig | None = None,
        dialogue_service: MockDialogueService | None = None,
    ) -> None:
        self.config = config or GatewayConfig()
        self.store = AuthoritativeStore(db_path=db_path, node_id=self.config.node_id)
        self.cache = InMemoryTTLCache()
        self.monitor = MonitorHub()
        self.dialogue_service = dialogue_service or MockDialogueService()
        self.dialogue_adapter = DialogueDeliveryAdapter(
            store=self.store,
            dialogue_service=self.dialogue_service,
        )
        self.turn_manager = TurnManager(
            store=self.store,
            cache=self.cache,
            dialogue_adapter=self.dialogue_adapter,
            config=self.config,
            monitor=self.monitor,
        )
        # Seed default demo hardware boards
        self.store.register_device("dev_10001", "SN20260001", "secret_dev_10001")
        self.store.register_device("dev_10002", "SN20260002", "secret_dev_10002")
        self.demo_runner = DemoRunner(self)

    def issue_token(self, device_id: str, key_version: int, ttl_sec: int = JWT_TTL_SEC) -> str:
        now = int(time.time())
        payload = {
            "sub": device_id,
            "aud": JWT_AUDIENCE,
            "kv": key_version,
            "iat": now,
            "exp": now + ttl_sec,
        }
        return jwt.encode(payload, JWT_SECRET, algorithm="HS256")

    def verify_token(self, token: str) -> tuple[str, int, int]:
        """Verify JWT and device status; returns (device_id, key_version, exp)."""
        try:
            claims = jwt.decode(
                token,
                JWT_SECRET,
                algorithms=["HS256"],
                audience=JWT_AUDIENCE,
            )
        except jwt.ExpiredSignatureError as exc:
            raise ValueError("TOKEN_EXPIRED") from exc
        except jwt.InvalidTokenError as exc:
            raise ValueError("INVALID_TOKEN") from exc

        device_id = str(claims.get("sub") or "")
        key_version = int(claims.get("kv", -1))
        exp = int(claims.get("exp", 0))
        device = self.store.get_device(device_id)
        if device is None or not device.enabled or device.key_version != key_version:
            raise ValueError("DEVICE_REVOKED")
        return device_id, key_version, exp


def create_app(runtime: GatewayRuntime | None = None) -> FastAPI:
    rt = runtime or GatewayRuntime()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        await rt.turn_manager.shutdown()
        rt.store.close()

    app = FastAPI(title="Smart Hardware Voice Streaming & ASR Session Gateway", lifespan=lifespan)
    app.state.runtime = rt

    @app.get("/", response_class=HTMLResponse)
    async def dashboard_index() -> HTMLResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            return HTMLResponse("<h1>Dashboard index.html not found</h1>", status_code=404)
        return HTMLResponse(index_path.read_text(encoding="utf-8"))

    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon() -> Response:
        return Response(status_code=204)

    @app.get("/api/demo/scenarios")
    async def list_demo_scenarios() -> dict[str, Any]:
        return {"scenarios": SCENARIO_META, "running": rt.demo_runner.current_scenario}

    @app.post("/api/demo/reset")
    async def reset_demo_monitor() -> dict[str, Any]:
        rt.monitor.history.clear()
        await rt.monitor.emit("MONITOR_RESET", {"state": rt.turn_manager.get_state_snapshot()})
        return {"status": "ok"}

    @app.post("/api/demo/{scenario_id}")
    async def run_demo_scenario(scenario_id: str, request: Request, fast: bool = False) -> JSONResponse:
        base_url = str(request.base_url).rstrip("/")
        try:
            summary = await rt.demo_runner.run_scenario(scenario_id, base_url, fast=fast)
            return JSONResponse(status_code=200, content=summary)
        except RuntimeError as err:
            if str(err) == "DEMO_ALREADY_RUNNING":
                return JSONResponse(
                    status_code=409,
                    content={"code": "DEMO_ALREADY_RUNNING", "message": "已有演示场景正在运行，请稍候完成"},
                )
            return JSONResponse(
                status_code=500,
                content={"code": "DEMO_EXECUTION_ERROR", "message": f"{type(err).__name__}: {err}"},
            )
        except KeyError:
            return JSONResponse(
                status_code=404,
                content={"code": "UNKNOWN_SCENARIO", "message": f"unknown scenario: {scenario_id}"},
            )
        except Exception as exc:
            return JSONResponse(
                status_code=500,
                content={"code": "DEMO_EXECUTION_ERROR", "message": f"{type(exc).__name__}: {exc}"},
            )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "nodeId": rt.config.node_id}

    @app.get("/debug/state")
    async def debug_state() -> dict[str, Any]:
        return rt.turn_manager.get_state_snapshot()

    @app.post("/v1/devices/auth")
    async def device_auth(req: DeviceAuthRequest, request: Request) -> JSONResponse:
        now = int(time.time())

        # 1. Timestamp check first (avoids leaking whether deviceId/sn exists on clock skew)
        if abs(now - req.timestamp) > AUTH_CLOCK_SKEW_SEC:
            return JSONResponse(
                status_code=401,
                headers={"X-Server-Time": str(now)},
                content={
                    "code": "CLOCK_SKEW",
                    "message": "device timestamp outside +/-300s window",
                    "serverTime": now,
                },
            )

        # 2. Device identity + constant-time HMAC verification (unified error prevents enumeration)
        device = rt.store.get_device(req.deviceId)
        sig_ok = (
            device is not None
            and device.enabled
            and device.sn == req.sn
            and verify_auth_signature(
                device.device_secret,
                "POST",
                "/v1/devices/auth",
                req.deviceId,
                req.sn,
                req.timestamp,
                req.nonce,
                req.signature,
            )
        )
        if not sig_ok or device is None:
            return JSONResponse(
                status_code=401,
                content={"code": "AUTH_FAILED", "message": "invalid device credentials or signature"},
            )

        # 3. Atomic anti-replay nonce registration (only AFTER valid signature to prevent cache pollution)
        nonce_key = f"auth:nonce:{req.deviceId}:{req.nonce}"
        if not rt.cache.set_nx(nonce_key, 1, ttl_sec=NONCE_TTL_SEC):
            return JSONResponse(
                status_code=401,
                content={"code": "NONCE_REPLAYED", "message": "replay detected"},
            )

        token = rt.issue_token(device.device_id, device.key_version, ttl_sec=JWT_TTL_SEC)
        host = request.headers.get("host", "127.0.0.1:8000")
        scheme = "wss" if request.url.scheme == "https" else "ws"
        await rt.monitor.emit("AUTH_SUCCEEDED", {"deviceId": device.device_id, "sn": device.sn})
        return JSONResponse(
            status_code=200,
            content={
                "token": token,
                "expiresIn": JWT_TTL_SEC,
                "wsUrl": f"{scheme}://{host}/v1/voice",
            },
        )

    @app.websocket("/v1/voice")
    async def voice_ws(websocket: WebSocket) -> None:
        auth_header = websocket.headers.get("authorization", "")
        if not auth_header.lower().startswith("bearer "):
            await websocket.close(code=4401, reason="MISSING_TOKEN")
            return

        token = auth_header[7:].strip()
        try:
            device_id, key_version, token_exp = rt.verify_token(token)
        except ValueError as err:
            await websocket.close(code=4401, reason=str(err))
            return

        await websocket.accept()
        conn = ConnectionHandle(
            conn_id=f"conn_{secrets.token_hex(6)}",
            device_id=device_id,
            send_json=websocket.send_json,
            token_exp=token_exp,
            key_version=key_version,
        )
        await rt.monitor.emit("WS_CONNECTED", {"connId": conn.conn_id, "deviceId": device_id})

        try:
            while True:
                packet = await websocket.receive()
                msg_type = packet.get("type")
                if msg_type == "websocket.disconnect":
                    break

                if packet.get("bytes") is not None:
                    raw = packet["bytes"]
                    try:
                        frame = decode_frame(raw)
                    except ProtocolError as err:
                        await conn.safe_send({"type": "ERROR", "code": err.code, "message": err.message})
                        continue
                    await rt.turn_manager.handle_audio_frame(conn, frame)

                elif packet.get("text") is not None:
                    try:
                        ctrl = json.loads(packet["text"])
                    except json.JSONDecodeError:
                        await conn.safe_send({"type": "ERROR", "code": "INVALID_JSON"})
                        continue
                    if not isinstance(ctrl, dict):
                        await conn.safe_send({"type": "ERROR", "code": "INVALID_JSON", "message": "control frame must be a JSON object"})
                        continue

                    ctrl_type = str(ctrl.get("type") or "").upper()
                    if ctrl_type == "START":
                        await rt.turn_manager.handle_start(conn, ctrl)
                    elif ctrl_type == "RESUME":
                        await rt.turn_manager.handle_resume(conn, ctrl)
                    elif ctrl_type == "END":
                        await rt.turn_manager.handle_end(conn, ctrl)
                    elif ctrl_type == "CANCEL":
                        await rt.turn_manager.handle_cancel(conn, ctrl)
                    elif ctrl_type == "PING":
                        await conn.safe_send({"type": "PONG", "ts": int(time.time() * 1000)})
                    elif ctrl_type == "AUTH_REFRESH":
                        new_token = str(ctrl.get("token") or "")
                        try:
                            refreshed_dev, refreshed_kv, refreshed_exp = rt.verify_token(new_token)
                            if refreshed_dev != conn.device_id:
                                raise ValueError("DEVICE_MISMATCH")
                            conn.key_version = refreshed_kv
                            conn.token_exp = refreshed_exp
                            await conn.safe_send({"type": "AUTH_REFRESH_ACK", "status": "OK", "exp": refreshed_exp})
                        except ValueError as err:
                            await conn.safe_send({"type": "ERROR", "code": str(err)})
                    else:
                        await conn.safe_send({"type": "ERROR", "code": "UNKNOWN_CONTROL_TYPE", "got": ctrl_type})
        except WebSocketDisconnect:
            pass
        finally:
            await rt.turn_manager.handle_disconnect(conn)
            await rt.monitor.emit("WS_DISCONNECTED", {"connId": conn.conn_id, "deviceId": device_id})

    @app.websocket("/ws/monitor")
    async def monitor_ws(websocket: WebSocket) -> None:
        await websocket.accept()
        await websocket.send_json(
            {
                "type": "MONITOR_SNAPSHOT",
                "state": rt.turn_manager.get_state_snapshot(),
                "history": list(rt.monitor.history)[-40:],
            }
        )
        rt.monitor.subscribe(websocket.send_json)
        try:
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            pass
        finally:
            rt.monitor.unsubscribe(websocket.send_json)

    return app


app = create_app()
