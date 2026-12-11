"""Single-producer observation acquisition, independent of policy inference."""

from bisect import bisect_left
from collections import deque
from dataclasses import dataclass
import math
import threading
import time
from types import MappingProxyType
from typing import Mapping

import numpy as np

from .protocol import ServerCapabilities, validate_rgb_image


@dataclass(frozen=True)
class ObservationSnapshot:
    sequence: int
    captured_at: float
    observation: Mapping[str, object]
    head_frames: tuple[np.ndarray, ...]
    head_timestamps: tuple[float, ...]


class ObservationBuffer:
    """Owned exclusively by the capture thread. Published frames never mutate."""

    def __init__(self, caps: ServerCapabilities, capture_hz=30.0):
        if not math.isfinite(capture_hz) or capture_hz <= 0:
            raise ValueError("capture_hz must be finite and positive.")
        self.caps = caps
        self.capture_hz = capture_hz
        self.capacity = caps.history_memory * caps.history_stride + 1 if caps.policy_name == "vla" else 0
        self._history = deque(maxlen=self.capacity)
        self._sequence = 0
        self._last_timestamp = None

    def append(self, raw, captured_at: float) -> ObservationSnapshot:
        if not math.isfinite(captured_at) or (
            self._last_timestamp is not None and captured_at < self._last_timestamp
        ):
            raise ValueError("Observation timestamps must be finite and monotonic.")
        layout = self.caps.layout
        values = {key: float(raw[key]) for key in layout.state_action_keys}
        if not all(math.isfinite(value) for value in values.values()):
            raise ValueError("Observation state must be finite.")
        cameras = list(layout.required_cameras)
        if self.caps.policy_name == "vla":
            cameras.append(layout.head_raw_key)
        for key in cameras:
            # Copy before publication, outside the collector's condition lock.
            frame = validate_rgb_image(raw[key], key).copy()
            frame.flags.writeable = False
            values[key] = frame
        frames, timestamps = (), ()
        if self.caps.policy_name == "vla":
            head = values[layout.head_raw_key]
            if self._history and head.shape != self._history[-1][1].shape:
                raise ValueError("Head image dimensions changed during the episode.")
            self._history.append((captured_at, head))
            history = tuple(self._history)
            times = [entry[0] for entry in history]
            selected = []
            for offset in range(self.caps.history_memory, 0, -1):
                target = captured_at - offset * self.caps.history_stride / self.capture_hz
                index = bisect_left(times, target)
                candidates = {max(0, index - 1), min(index, len(times) - 1)}
                index = min(candidates, key=lambda i: (abs(times[i] - target), i))
                selected.append(history[index])
            selected.append(history[-1])  # current head is from this exact observation
            timestamps = tuple(entry[0] for entry in selected)
            frames = tuple(entry[1] for entry in selected)
        snapshot = ObservationSnapshot(self._sequence, captured_at, MappingProxyType(values), frames, timestamps)
        self._sequence += 1
        self._last_timestamp = captured_at
        return snapshot


class ObservationCollector:
    """The sole caller of env.get_observation() during an episode.

    Capture runs on monotonic 30 Hz deadlines; missed slots are skipped rather
    than generating catch-up bursts. Native camera acquisition times aren't
    available through RobotEnv, so captured_at conservatively marks read start.
    """

    def __init__(self, env, caps, *, capture_hz=30.0, max_age_s=0.1,
                 startup_timeout_s=5.0, stop_event=None, on_error=None, clock=time.monotonic):
        if not all(math.isfinite(v) and v > 0 for v in (max_age_s, startup_timeout_s)):
            raise ValueError("Observation age and startup timeout must be finite and positive.")
        self._env = env
        self._buffer = ObservationBuffer(caps, capture_hz)
        self._period = 1.0 / capture_hz
        self._max_age_s = max_age_s
        self._startup_timeout_s = startup_timeout_s
        self._external_stop = stop_event
        self._on_error = on_error
        self._clock = clock
        self._stop = threading.Event()
        self._condition = threading.Condition()
        self._latest = None
        self._error = None
        self._thread = threading.Thread(target=self._capture, name="robot-client-capture", daemon=True)

    @property
    def is_running(self):
        return self._thread.is_alive()

    def start(self):
        self._thread.start()
        return self

    def _stopped(self):
        return self._stop.is_set() or (self._external_stop is not None and self._external_stop.is_set())

    def _capture(self):
        deadline = self._clock()
        try:
            while not self._stopped():
                if self._stop.wait(max(0.0, deadline - self._clock())) or self._stopped():
                    break
                captured_at = self._clock()
                raw = self._env.get_observation()
                snapshot = self._buffer.append(raw, captured_at)
                with self._condition:
                    if self._stopped():
                        break
                    self._latest = snapshot
                    self._condition.notify_all()
                deadline += self._period
                now = self._clock()
                if deadline < now:
                    deadline += (math.floor((now - deadline) / self._period) + 1) * self._period
        except Exception as exc:
            with self._condition:
                self._error = exc
                self._condition.notify_all()
            # Never acquire the executor lock while holding the publication lock.
            if self._on_error is not None:
                self._on_error()
        finally:
            with self._condition:
                self._condition.notify_all()

    def _check_locked(self):
        if self._error is not None:
            raise RuntimeError(f"Observation capture failed: {self._error}") from self._error
        if self._stopped():
            raise InterruptedError("Observation capture stopped.")
        if self._latest is not None:
            age = self._clock() - self._latest.captured_at
            if age > self._max_age_s:
                raise TimeoutError(f"Latest observation is {age * 1000:.1f} ms old "
                                   f"(limit {self._max_age_s * 1000:.1f} ms).")

    def latest(self) -> ObservationSnapshot:
        deadline = self._clock() + self._startup_timeout_s
        with self._condition:
            while self._latest is None:
                self._check_locked()
                remaining = deadline - self._clock()
                if remaining <= 0:
                    raise TimeoutError("Timed out waiting for the first observation.")
                self._condition.wait(min(remaining, 0.05))
            self._check_locked()
            # A reference-only read: stacking images happens in the inference worker.
            return self._latest

    def check_health(self):
        with self._condition:
            self._check_locked()

    def close(self):
        self._stop.set()
        with self._condition:
            self._condition.notify_all()
        if self._thread.ident is not None:
            self._thread.join(timeout=2.0)
            if self._thread.is_alive():
                raise TimeoutError("Observation capture is still reading the device; refusing concurrent teardown.")
