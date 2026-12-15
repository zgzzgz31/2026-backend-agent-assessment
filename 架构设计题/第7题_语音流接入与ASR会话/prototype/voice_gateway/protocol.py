"""Binary audio frame codec (40-byte fixed Big-Endian header), RFC 9562 UUIDv7, and HMAC auth."""

from __future__ import annotations

import hashlib
import hmac
import os
import struct
import time
import uuid
from dataclasses import dataclass

PROTOCOL_VERSION = 1
FLAG_IS_LAST = 0x01

CODEC_PCM_S16LE = 1
CODEC_OPUS = 2

CODEC_NAME_TO_ID: dict[str, int] = {
    "PCM_S16LE": CODEC_PCM_S16LE,
    "OPUS": CODEC_OPUS,
}
CODEC_ID_TO_NAME: dict[int, str] = {v: k for k, v in CODEC_NAME_TO_ID.items()}

# Fixed 40-byte Big-Endian header:
# version(1B) | flags(1B) | codec(1B) | reserved(1B) | turnId(16B) |
# epoch(4B) | seq(4B) | timestamp(8B) | payloadLength(4B)
HEADER_STRUCT = struct.Struct("!BBBB16sIIQI")
HEADER_SIZE = HEADER_STRUCT.size  # 40 bytes
assert HEADER_SIZE == 40

MAX_FRAME_BYTES = 4096


class ProtocolError(ValueError):
    """Raised when a binary audio frame violates wire protocol constraints."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def uuid7() -> uuid.UUID:
    """Generate an RFC 9562 UUIDv7 using Python standard library (compatible with Python 3.11-3.13)."""
    unix_ts_ms = time.time_ns() // 1_000_000
    rand_bytes = os.urandom(10)
    rand_a = int.from_bytes(rand_bytes[:2], "big") & 0x0FFF
    rand_b = int.from_bytes(rand_bytes[2:], "big") & ((1 << 62) - 1)

    value = (
        ((unix_ts_ms & 0xFFFFFFFFFFFF) << 80)
        | (0x7 << 76)
        | (rand_a << 64)
        | (0x2 << 62)
        | rand_b
    )
    return uuid.UUID(int=value)


def build_auth_canonical(
    method: str,
    path: str,
    device_id: str,
    sn: str,
    timestamp: int,
    nonce: str,
) -> str:
    """Build newline-delimited canonical string to avoid concatenation ambiguity."""
    return f"{method.upper()}\n{path}\n{device_id}\n{sn}\n{timestamp}\n{nonce}"


def sign_auth(
    device_secret: str,
    method: str,
    path: str,
    device_id: str,
    sn: str,
    timestamp: int,
    nonce: str,
) -> str:
    canonical = build_auth_canonical(method, path, device_id, sn, timestamp, nonce)
    return hmac.new(
        device_secret.encode("utf-8"),
        canonical.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def verify_auth_signature(
    device_secret: str,
    method: str,
    path: str,
    device_id: str,
    sn: str,
    timestamp: int,
    nonce: str,
    provided_signature: str,
) -> bool:
    expected = sign_auth(device_secret, method, path, device_id, sn, timestamp, nonce)
    return hmac.compare_digest(expected, provided_signature.strip().lower())


@dataclass(frozen=True, slots=True)
class AudioFrame:
    version: int
    flags: int
    codec: int
    turn_id: str
    epoch: int
    seq: int
    timestamp: int
    payload: bytes

    @property
    def is_last(self) -> bool:
        return bool(self.flags & FLAG_IS_LAST)

    @property
    def payload_length(self) -> int:
        return len(self.payload)


def encode_frame(
    turn_id: str,
    epoch: int,
    seq: int,
    timestamp: int,
    payload: bytes,
    *,
    codec: int = CODEC_OPUS,
    is_last: bool = False,
    version: int = PROTOCOL_VERSION,
) -> bytes:
    if len(payload) > MAX_FRAME_BYTES:
        raise ProtocolError("INVALID_FRAME", f"payload exceeds {MAX_FRAME_BYTES} bytes")
    flags = FLAG_IS_LAST if is_last else 0
    turn_bytes = uuid.UUID(turn_id).bytes
    header = HEADER_STRUCT.pack(
        version,
        flags,
        codec,
        0,  # reserved
        turn_bytes,
        epoch,
        seq,
        timestamp,
        len(payload),
    )
    return header + payload


def decode_frame(raw: bytes, max_frame_bytes: int = MAX_FRAME_BYTES) -> AudioFrame:
    if len(raw) < HEADER_SIZE:
        raise ProtocolError("INVALID_FRAME", f"frame too short: {len(raw)} < {HEADER_SIZE}")
    (
        version,
        flags,
        codec,
        reserved,
        turn_bytes,
        epoch,
        seq,
        timestamp,
        payload_length,
    ) = HEADER_STRUCT.unpack_from(raw, 0)

    if version != PROTOCOL_VERSION:
        raise ProtocolError("INVALID_FRAME", f"unsupported protocol version: {version}")
    if reserved != 0:
        raise ProtocolError("INVALID_FRAME", f"reserved byte must be 0, got {reserved}")
    if flags & ~FLAG_IS_LAST:
        raise ProtocolError("INVALID_FRAME", f"unsupported flags bits: {flags:#x}")
    if codec not in CODEC_ID_TO_NAME:
        raise ProtocolError("INVALID_FRAME", f"unsupported codec enum: {codec}")
    if payload_length > max_frame_bytes:
        raise ProtocolError("INVALID_FRAME", f"payloadLength {payload_length} exceeds limit {max_frame_bytes}")
    actual_len = len(raw) - HEADER_SIZE
    if actual_len != payload_length:
        raise ProtocolError(
            "INVALID_FRAME",
            f"payloadLength mismatch: header={payload_length}, actual={actual_len}",
        )

    return AudioFrame(
        version=version,
        flags=flags,
        codec=codec,
        turn_id=str(uuid.UUID(bytes=turn_bytes)),
        epoch=epoch,
        seq=seq,
        timestamp=timestamp,
        payload=raw[HEADER_SIZE:],
    )
