"""Real HTTP + WebSocket hardware device simulator client (shared by pytest & demo dashboard)."""

from __future__ import annotations

import asyncio
import inspect
import json
import secrets
import time
from typing import Any

import httpx
import websockets

from voice_gateway.protocol import CODEC_OPUS, encode_frame, sign_auth

_WS_CONNECT_SUPPORTS_PROXY = "proxy" in inspect.signature(websockets.connect).parameters


class SimulatedHardwareClient:
    """Simulates a smart hardware board authenticating over HTTP and streaming over WebSocket.

    Explicitly disables environment proxies (trust_env=False / proxy=None) so loopback
    calls to 127.0.0.1 are never hijacked by host HTTP_PROXY/HTTPS_PROXY settings.
    """

    def __init__(
        self,
        *,
        http_base_url: str,
        device_id: str = "dev_10001",
        sn: str = "SN20260001",
        device_secret: str = "secret_dev_10001",
    ) -> None:
        self.http_base_url = http_base_url.rstrip("/")
        self.device_id = device_id
        self.sn = sn
        self.device_secret = device_secret
        self.token: str | None = None
        self.ws_url: str | None = None

    async def authenticate(
        self,
        *,
        timestamp: int | None = None,
        nonce: str | None = None,
        signature_override: str | None = None,
        sn_override: str | None = None,
    ) -> httpx.Response:
        ts = int(time.time()) if timestamp is None else timestamp
        n = secrets.token_hex(16) if nonce is None else nonce
        sn_used = self.sn if sn_override is None else sn_override
        sig = (
            signature_override
            if signature_override is not None
            else sign_auth(self.device_secret, "POST", "/v1/devices/auth", self.device_id, sn_used, ts, n)
        )
        async with httpx.AsyncClient(
            base_url=self.http_base_url,
            timeout=5.0,
            trust_env=False,
        ) as client:
            resp = await client.post(
                "/v1/devices/auth",
                json={
                    "deviceId": self.device_id,
                    "sn": sn_used,
                    "timestamp": ts,
                    "nonce": n,
                    "signature": sig,
                },
            )
        if resp.status_code == 200:
            body = resp.json()
            self.token = body["token"]
            self.ws_url = body["wsUrl"]
        return resp

    async def connect_ws(self, token_override: str | None = None):
        tok = self.token if token_override is None else token_override
        url = self.ws_url or self.http_base_url.replace("http://", "ws://").replace("https://", "wss://") + "/v1/voice"
        headers = {"Authorization": f"Bearer {tok}"} if tok is not None else {}
        kwargs: dict[str, Any] = {"additional_headers": headers}
        if _WS_CONNECT_SUPPORTS_PROXY:
            kwargs["proxy"] = None
        return await websockets.connect(url, **kwargs)

    @staticmethod
    def build_text_frames(
        text_chunks: list[str],
        *,
        turn_id: str,
        epoch: int,
        codec: int = CODEC_OPUS,
        frame_duration_ms: int = 20,
        mark_last: bool = True,
    ) -> list[tuple[int, bytes]]:
        frames: list[tuple[int, bytes]] = []
        total = len(text_chunks)
        for seq, chunk in enumerate(text_chunks):
            is_last = mark_last and (seq == total - 1)
            raw = encode_frame(
                turn_id=turn_id,
                epoch=epoch,
                seq=seq,
                timestamp=seq * frame_duration_ms,
                payload=f"TEXT:{chunk}".encode("utf-8"),
                codec=codec,
                is_last=is_last,
            )
            frames.append((seq, raw))
        return frames

    @staticmethod
    async def recv_until(
        ws,
        predicate,
        *,
        timeout: float = 3.0,
        collected: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise asyncio.TimeoutError(f"Timed out waiting for message; collected={collected}")
            raw = await asyncio.wait_for(ws.recv(), timeout=rem)
            msg = json.loads(raw)
            if collected is not None:
                collected.append(msg)
            if predicate(msg):
                return msg
