"""O(1) bounded audio buffers (PendingWindow[W], RingBuffer[B]) and in-memory TTL cache."""

from __future__ import annotations

import time
from typing import Any, Generic, TypeVar

from voice_gateway.protocol import AudioFrame

T = TypeVar("T")


class PendingWindow:
    """Fixed-length circular slot array Pending[W] indexed by seq % W.

    - contains / get / pop / has_real_gap: strict O(1)
    - put_or_verify_same: slot access O(1); duplicate payload comparison worst-case O(F)
    - highest_seq / calc_missing_ranges / snapshot: O(W) where W is small constant (e.g. 10)
    """

    def __init__(self, window_size: int = 10) -> None:
        if window_size <= 0:
            raise ValueError("window_size must be positive")
        self.window_size = window_size
        self._slots: list[AudioFrame | None] = [None] * window_size
        self._count = 0

    @property
    def count(self) -> int:
        return self._count

    def contains(self, seq: int) -> bool:
        slot = self._slots[seq % self.window_size]
        return slot is not None and slot.seq == seq

    def get(self, seq: int) -> AudioFrame | None:
        slot = self._slots[seq % self.window_size]
        if slot is not None and slot.seq == seq:
            return slot
        return None

    def put_or_verify_same(self, seq: int, frame: AudioFrame) -> bool:
        """Store frame at seq % W. If same seq already exists, verify payload & is_last match."""
        idx = seq % self.window_size
        existing = self._slots[idx]
        if existing is not None:
            if existing.seq == seq:
                return existing.payload == frame.payload and existing.is_last == frame.is_last
            # Slot occupied by another seq means caller violated seq < next_seq + W invariant
            raise RuntimeError(
                f"PendingWindow slot collision at idx={idx}: existing seq={existing.seq}, new seq={seq}"
            )
        self._slots[idx] = frame
        self._count += 1
        return True

    def pop(self, seq: int) -> AudioFrame:
        idx = seq % self.window_size
        existing = self._slots[idx]
        if existing is None or existing.seq != seq:
            raise KeyError(f"seq {seq} not present in PendingWindow")
        self._slots[idx] = None
        self._count -= 1
        return existing

    def has_real_gap(self, next_seq: int) -> bool:
        """True only when out-of-order frames exist AND next_seq itself is missing.

        If next_seq IS present in pending, the stall is caused by downstream backpressure,
        NOT a missing packet.
        """
        return self._count > 0 and not self.contains(next_seq)

    def highest_seq(self, next_seq: int) -> int | None:
        """Return highest buffered seq >= next_seq, or None if empty (O(W))."""
        highest: int | None = None
        for slot in self._slots:
            if slot is not None and slot.seq >= next_seq:
                if highest is None or slot.seq > highest:
                    highest = slot.seq
        return highest

    def calc_missing_ranges(self, next_seq: int, last_seq: int | None = None) -> list[list[int]]:
        """Compute contiguous missing seq ranges [start, end] for selective NACK.

        Returns empty list when next_seq is already buffered (backpressure stall).
        """
        if self.contains(next_seq):
            return []

        highest_seq = self.highest_seq(next_seq)

        upper_bound = highest_seq
        if last_seq is not None and last_seq >= next_seq:
            if upper_bound is None or last_seq > upper_bound:
                upper_bound = min(last_seq, next_seq + self.window_size - 1)

        if upper_bound is None:
            return []

        ranges: list[list[int]] = []
        gap_start: int | None = None
        for s in range(next_seq, upper_bound + 1):
            if not self.contains(s):
                if gap_start is None:
                    gap_start = s
            else:
                if gap_start is not None:
                    ranges.append([gap_start, s - 1])
                    gap_start = None
        if gap_start is not None:
            ranges.append([gap_start, upper_bound])
        return ranges

    def clear(self) -> None:
        for i in range(self.window_size):
            self._slots[i] = None
        self._count = 0

    def snapshot(self, next_seq: int) -> list[dict[str, Any]]:
        """Return ordered view of slots [next_seq .. next_seq + W - 1] for monitor UI."""
        view: list[dict[str, Any]] = []
        for offset in range(self.window_size):
            seq = next_seq + offset
            frame = self.get(seq)
            view.append(
                {
                    "slotIndex": seq % self.window_size,
                    "expectedSeq": seq,
                    "present": frame is not None,
                    "isLast": frame.is_last if frame is not None else False,
                }
            )
        return view


class RingBuffer(Generic[T]):
    """Bounded circular array queue RingBuffer[B] with strict O(1) push/pop."""

    def __init__(self, capacity: int = 100) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._buf: list[T | None] = [None] * capacity
        self._head = 0
        self._tail = 0
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def is_empty(self) -> bool:
        return self._size == 0

    def is_full(self) -> bool:
        return self._size >= self.capacity

    def free_slots(self) -> int:
        return self.capacity - self._size

    def free_ratio(self) -> float:
        return self.free_slots() / self.capacity

    def push(self, item: T) -> bool:
        if self.is_full():
            return False
        self._buf[self._tail] = item
        self._tail = (self._tail + 1) % self.capacity
        self._size += 1
        return True

    def pop(self) -> T | None:
        if self.is_empty():
            return None
        item = self._buf[self._head]
        self._buf[self._head] = None
        self._head = (self._head + 1) % self.capacity
        self._size -= 1
        return item

    def clear(self) -> None:
        for i in range(self.capacity):
            self._buf[i] = None
        self._head = 0
        self._tail = 0
        self._size = 0

    def snapshot_seqs(self) -> list[int]:
        seqs: list[int] = []
        for i in range(self._size):
            item = self._buf[(self._head + i) % self.capacity]
            if isinstance(item, AudioFrame):
                seqs.append(item.seq)
        return seqs


class InMemoryTTLCache:
    """In-memory abstraction replacing Redis SET NX EX / route cache in single-node prototype."""

    def __init__(self, sweep_interval_ops: int = 256) -> None:
        self._data: dict[str, tuple[Any, float]] = {}
        self._ops = 0
        self._sweep_interval_ops = max(1, sweep_interval_ops)

    def _evict_if_expired(self, key: str, now: float) -> None:
        entry = self._data.get(key)
        if entry is not None and entry[1] <= now:
            del self._data[key]

    def _maybe_sweep(self, now: float) -> None:
        self._ops += 1
        if self._ops >= self._sweep_interval_ops:
            self._ops = 0
            expired = [k for k, (_, exp) in self._data.items() if exp <= now]
            for k in expired:
                del self._data[k]

    def set_nx(self, key: str, value: Any, ttl_sec: float) -> bool:
        now = time.monotonic()
        self._maybe_sweep(now)
        self._evict_if_expired(key, now)
        if key in self._data:
            return False
        self._data[key] = (value, now + ttl_sec)
        return True

    def set(self, key: str, value: Any, ttl_sec: float) -> None:
        now = time.monotonic()
        self._maybe_sweep(now)
        self._data[key] = (value, now + ttl_sec)

    def get(self, key: str) -> Any | None:
        now = time.monotonic()
        self._evict_if_expired(key, now)
        entry = self._data.get(key)
        return entry[0] if entry is not None else None

    def delete(self, key: str) -> None:
        self._data.pop(key, None)
