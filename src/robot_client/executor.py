"""Synchronous and real-time chunk execution."""

from collections import deque
from dataclasses import dataclass
import logging
import threading
import time
from typing import Callable

import numpy as np

from .observations import ObservationSnapshot
from .protocol import build_policy_observation, validate_and_sanitize_action_chunk
from .ws_client import PolicyConnectionError, PolicyProtocolError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ExecutionResult:
    action_row: np.ndarray | None
    tick: int
    reason: str = "ok"
    last_infer_ms: float | None = None


@dataclass
class _InferJob:
    episode_id: int
    obs_exec_step: int
    obs_time: float
    covered_until_time: float | None
    observation: ObservationSnapshot
    sent_prefix: np.ndarray | None
    sent_prefix_expires_at: np.ndarray | None


class _ChunkExecutor:
    def __init__(self, ws_client, caps, *, control_hz, task, clock):
        self._ws = ws_client
        self._caps = caps
        self._period = 1.0 / control_hz
        self._task = task
        self._clock = clock
        self._control_step = 0
        self._next_exec_step = 0
        self._last_infer_ms = None
        self._last_request_sequence = None

    def _observation(self, snapshot):
        return build_policy_observation(snapshot, self._caps, task=self._task)

    def _reset_episode(self):
        self._control_step = 0
        self._next_exec_step = 0
        self._last_infer_ms = None
        self._last_request_sequence = None

    def _check_connection(self):
        if not self._ws.is_open():
            raise PolicyConnectionError(f"Policy connection closed ({self._ws.close_reason_summary()}).")

    def _decode_action(self, response, sent_prefix=None):
        if not isinstance(response, dict) or "action" not in response:
            raise PolicyProtocolError("Policy response is missing action.")
        if response["action"] is None:
            if self._caps.task_source == "server" and response.get("status") == "task_required":
                return None
            raise PolicyProtocolError("Unexpected action=None in inference response.")
        try:
            return validate_and_sanitize_action_chunk(
                response["action"],
                use_length=self._caps.use_length,
                layout=self._caps.layout,
                expected_prefix=sent_prefix,
            )
        except (ValueError, TypeError, OverflowError) as exc:
            raise PolicyProtocolError(f"Invalid policy action: {exc}") from exc

    def _dispatch_row(self, row):
        result = ExecutionResult(row.copy(), self._next_exec_step, last_infer_ms=self._last_infer_ms)
        self._next_exec_step += 1
        return result


class SyncChunkExecutor(_ChunkExecutor):
    def __init__(self, ws_client, caps, *, control_hz=30.0, task=None, clock=time.monotonic):
        super().__init__(ws_client, caps, control_hz=control_hz, task=task, clock=clock)
        self._io_lock = threading.Lock()
        self._stopped = threading.Event()
        self._queue = deque()
        self._queue_expires_at = 0.0

    def step(self, snapshot: ObservationSnapshot):
        with self._io_lock:
            if self._stopped.is_set():
                return ExecutionResult(None, self._control_step, "stopped")
            self._check_connection()
            self._control_step += 1
            if self._queue and self._clock() >= self._queue_expires_at:
                self._queue.clear()
            if not self._queue:
                if snapshot.sequence == self._last_request_sequence:
                    return ExecutionResult(None, self._control_step, "stale_discarded", self._last_infer_ms)
                self._last_request_sequence = snapshot.sequence
                payload = self._observation(snapshot)
                started = self._clock()
                response = self._ws.infer(payload)
                if self._stopped.is_set():
                    return ExecutionResult(None, self._control_step, "stopped")
                self._last_infer_ms = (self._clock() - started) * 1000
                chunk = self._decode_action(response)
                if chunk is None:
                    return ExecutionResult(None, self._control_step, "waiting_for_task", self._last_infer_ms)
                if self._caps.use_length == 1:
                    self._check_connection()
                    return self._dispatch_row(chunk[0])
                self._queue_expires_at = snapshot.captured_at + self._caps.use_length * self._period
                if self._clock() >= self._queue_expires_at:
                    return ExecutionResult(None, self._control_step, "stale_discarded", self._last_infer_ms)
                self._queue.extend(chunk)
            self._check_connection()
            return self._dispatch_row(self._queue.popleft())

    def reset(self):
        with self._io_lock:
            if self._stopped.is_set():
                raise InterruptedError("Executor stopped before reset.")
            self._queue.clear()
            self._reset_episode()
            self._ws.reset(self._caps.robot_name)

    def request_stop(self):
        self._stopped.set()

    def close(self):
        self.request_stop()
        with self._io_lock:
            self._queue.clear()


class RtcChunkExecutor(_ChunkExecutor):
    def __init__(
        self, ws_client, caps, *, control_hz=30.0, task=None, clock: Callable[[], float] = time.monotonic,
        queue_wait_timeout=10.0, trigger_remaining=None, initial_delay_steps=None,
    ):
        if caps.use_length < 2:
            raise ValueError("RTC requires a chunk of at least two actions.")
        max_prefix = min(caps.rtc_training_max_delay_steps, caps.use_length - 1)
        if initial_delay_steps is None:
            initial_delay_steps = max_prefix if caps.prefix_conditioned else 2
        if initial_delay_steps < 0:
            raise ValueError("initial_delay_steps must be nonnegative.")
        if caps.prefix_conditioned and initial_delay_steps > max_prefix:
            raise ValueError(f"initial_delay_steps exceeds the supported RTC prefix length ({max_prefix}).")
        if trigger_remaining is not None and not 0 <= trigger_remaining < caps.use_length:
            raise ValueError("trigger_remaining must be within [0, use_length).")
        super().__init__(ws_client, caps, control_hz=control_hz, task=task, clock=clock)
        self._max_empty_queue_age_steps = min(max(4, caps.rtc_training_max_delay_steps), caps.use_length - 1)
        self._max_empty_queue_age_s = self._max_empty_queue_age_steps * self._period
        self._queue_wait_timeout = queue_wait_timeout
        self._trigger_remaining = trigger_remaining
        self._initial_delay_steps = initial_delay_steps
        self._recent_delays = deque(maxlen=8)
        self._cond = threading.Condition()
        self._pending_job = None
        self._active_job = None
        self._resetting = False
        self._stopped = False
        self._closed = False
        self._episode_id = 0
        self._fatal_error = None
        self._waiting_for_task = False
        self._queue = None
        self._queue_row_expires_at = None
        self._queue_start_step = 0
        self._worker = threading.Thread(target=self._work, name="robot-client-rtc")
        self._worker.start()

    def _clear_queue(self):
        self._queue = None
        self._queue_row_expires_at = None

    def _expire_queue(self, now):
        if self._queue is not None:
            index = self._next_exec_step - self._queue_start_step
            if index >= len(self._queue) or now >= self._queue_row_expires_at[index]:
                self._clear_queue()

    def _check_running_connection(self):
        if self._fatal_error is not None:
            raise self._fatal_error
        try:
            self._check_connection()
        except PolicyConnectionError as exc:
            self._fatal_error = exc
            self._cond.notify_all()
            raise

    def _submit(self, snapshot):
        index = self._next_exec_step - self._queue_start_step
        remaining = len(self._queue) - index if self._queue is not None else 0
        delay = max(self._recent_delays, default=self._initial_delay_steps)
        trigger = self._trigger_remaining
        # None means continuous replanning: after the worker completes, the
        # next control tick supplies a NEW observation and starts inference.
        # Queue depth only throttles requests when explicitly requested.
        if (self._resetting or self._pending_job is not None or self._active_job is not None
                or (trigger is not None and remaining > trigger)
                or snapshot.sequence == self._last_request_sequence):
            return
        prefix = prefix_expiries = None
        if self._caps.prefix_conditioned and remaining:
            length = min(delay, remaining, self._caps.rtc_training_max_delay_steps, self._caps.use_length - 1)
            if length > 0:
                prefix = self._queue[index:index + length].copy()
                prefix_expiries = self._queue_row_expires_at[index:index + length].copy()
        self._pending_job = _InferJob(
            self._episode_id, self._next_exec_step, snapshot.captured_at, None if remaining else snapshot.captured_at,
            snapshot, prefix, prefix_expiries,
        )
        self._last_request_sequence = snapshot.sequence
        logger.debug("RTC request: observation_step=%d remaining=%d prefix=%d",
                     self._next_exec_step, remaining, 0 if prefix is None else len(prefix))
        self._cond.notify_all()

    def step(self, snapshot: ObservationSnapshot):
        with self._cond:
            if self._fatal_error is not None:
                raise self._fatal_error
            if self._stopped or self._closed or self._resetting:
                return ExecutionResult(None, self._control_step, "stopped")
            self._check_running_connection()
            self._control_step += 1
            now = self._clock()
            self._expire_queue(now)
            self._submit(snapshot)
            episode = self._episode_id
            deadline = now + self._queue_wait_timeout
            while True:
                if self._fatal_error is not None:
                    raise self._fatal_error
                if self._stopped or self._closed or episode != self._episode_id:
                    return ExecutionResult(None, self._control_step, "stopped")
                self._check_running_connection()
                now = self._clock()
                self._expire_queue(now)
                if self._queue is not None:
                    index = self._next_exec_step - self._queue_start_step
                    result = self._dispatch_row(self._queue[index])
                    if index + 1 == len(self._queue):
                        self._clear_queue()
                        job = self._active_job or self._pending_job
                        if job is not None:
                            job.covered_until_time = now + self._period
                    return result
                if self._waiting_for_task:
                    self._waiting_for_task = False
                    return ExecutionResult(None, self._control_step, "waiting_for_task", self._last_infer_ms)
                if self._pending_job is None and self._active_job is None:
                    return ExecutionResult(None, self._control_step, "stale_discarded", self._last_infer_ms)
                if now >= deadline:
                    raise TimeoutError(f"No RTC action within {self._queue_wait_timeout:g} s.")
                # The transport's reader updates connection state independently of this condition.
                self._cond.wait(min(deadline - now, 0.05))

    def _merge(self, job, chunk, now):
        delay = self._next_exec_step - job.obs_exec_step
        length = self._caps.use_length
        expiry = job.obs_time + length * self._period
        expiries = np.full(length, expiry, dtype=np.float64)
        if job.sent_prefix_expires_at is not None:
            expiries[:len(job.sent_prefix_expires_at)] = job.sent_prefix_expires_at
        self._expire_queue(now)
        if delay >= length or now >= expiry or now >= np.min(expiries[delay:]):
            logger.warning("RTC reply discarded: expired actions (executed_delay=%d, observation_age_ms=%.1f).",
                           delay, (now - job.obs_time) * 1000)
            return
        if job.covered_until_time is not None and now - job.covered_until_time > self._max_empty_queue_age_s:
            # With no action in flight, waiting longer cannot fix an inference
            # latency that always exceeds the observation freshness budget.
            if delay == 0 and job.covered_until_time == job.obs_time:
                raise TimeoutError(
                    f"RTC inference with an empty queue took {(now - job.obs_time) * 1000:.1f} ms; "
                    f"the observation freshness limit is {self._max_empty_queue_age_s * 1000:.1f} ms. "
                    "Reduce end-to-end inference latency or use a checkpoint/runtime with a larger delay budget."
                )
            logger.warning("RTC reply discarded: queue starved for %.1f ms (limit %.1f ms).",
                           (now - job.covered_until_time) * 1000, self._max_empty_queue_age_s * 1000)
            return
        if delay > 0:
            self._recent_delays.append(delay)
        supported_delay = min(self._caps.rtc_training_max_delay_steps, length - 1)
        if self._caps.prefix_conditioned and delay > supported_delay:
            # This reply is unusable, but an unexpired old queue is still valid.
            # Keep executing it and retry from the next fresh observation. Queue
            # expiry and empty-queue freshness checks still bound recovery.
            logger.warning(
                "RTC reply discarded: inference consumed %d control steps, exceeding the supported "
                "%d-step prefix; retrying from a fresh observation.", delay, supported_delay,
            )
            return
        if job.sent_prefix is not None and delay > len(job.sent_prefix):
            logger.warning("RTC reply discarded: executed %d steps, exceeding the %d-step prefix; "
                           "retrying with an updated delay estimate.", delay, len(job.sent_prefix))
            return
        self._queue = chunk[delay:].copy()
        self._queue_row_expires_at = expiries[delay:].copy()
        self._queue_start_step = self._next_exec_step
        self._waiting_for_task = False
        logger.debug("RTC reply accepted: executed_delay=%d prefix=%d remaining=%d observation_age_ms=%.1f",
                     delay, 0 if job.sent_prefix is None else len(job.sent_prefix), len(self._queue),
                     (now - job.obs_time) * 1000)

    def _work(self):
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._stopped or self._fatal_error is not None or self._pending_job is not None)
                if self._stopped or self._fatal_error is not None:
                    return
                job = self._active_job = self._pending_job
                self._pending_job = None

            started = self._clock()
            try:
                # Only small immutable references crossed the control-loop lock.
                # History stacking, encoding and network I/O run entirely here.
                payload = self._observation(job.observation)
                if job.sent_prefix is not None:
                    payload.update(rtc_action_prefix=job.sent_prefix, rtc_prefix_length=len(job.sent_prefix))
                response = self._ws.infer(payload)
            except Exception as exc:
                with self._cond:
                    self._active_job = None
                    if not self._closed:
                        self._fatal_error = exc
                    self._cond.notify_all()
                return
            infer_ms = (self._clock() - started) * 1000
            error = None
            try:
                chunk = self._decode_action(response, job.sent_prefix)
            except PolicyProtocolError as exc:
                error = exc

            with self._cond:
                self._active_job = None
                self._last_infer_ms = infer_ms
                try:
                    if self._stopped or self._fatal_error is not None:
                        return
                    if job.episode_id != self._episode_id or self._resetting:
                        continue
                    if error is not None:
                        self._fatal_error = error
                        return
                    if chunk is None:
                        self._waiting_for_task = True
                    else:
                        self._merge(job, chunk, self._clock())
                except Exception as exc:
                    # Surface merge/delay failures to the control loop instead
                    # of losing the worker and waiting forever for another chunk.
                    self._fatal_error = exc
                    return
                finally:
                    self._cond.notify_all()

    def reset(self):
        with self._cond:
            self._cond.wait_for(lambda: not self._resetting or self._stopped)
            if self._stopped:
                raise InterruptedError("Executor stopped before reset.")
            self._check_running_connection()
            self._resetting = True
            self._episode_id += 1
            self._pending_job = None
            self._clear_queue()
            self._waiting_for_task = False
            self._recent_delays.clear()
            self._cond.notify_all()
        try:
            with self._cond:
                self._cond.wait_for(lambda: self._active_job is None or self._stopped)
                if self._stopped:
                    raise InterruptedError("Executor stopped during reset.")
                self._check_running_connection()
                self._reset_episode()
            self._ws.reset(self._caps.robot_name)
        finally:
            with self._cond:
                self._resetting = False
                self._cond.notify_all()

    def request_stop(self):
        with self._cond:
            self._stopped = True
            self._pending_job = None
            self._cond.notify_all()

    def close(self):
        with self._cond:
            self._closed = True
            self.request_stop()
        self._worker.join()
        with self._cond:
            self._cond.wait_for(lambda: not self._resetting)
            self._clear_queue()


def create_executor(ws_client, caps, *, rtc_enabled, control_hz=30.0, task=None, clock=time.monotonic, **rtc_options):
    if caps.use_length == 1:
        logger.info("Server use_length=1 selects synchronous single-step execution.")
    options = dict(control_hz=control_hz, task=task, clock=clock)
    if rtc_enabled and caps.use_length >= 2:
        return RtcChunkExecutor(ws_client, caps, **options, **rtc_options)
    return SyncChunkExecutor(ws_client, caps, **options)
