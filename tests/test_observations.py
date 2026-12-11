from dataclasses import replace
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from e2e_harness import (
    Gate, ManualClock, MockPolicy, RunningPolicy, build_server_metadata,
    observation, start_call, wait_for_idle, wait_until,
)
from test_executor import FakeTransport
from robot_client import cli
from robot_client.cli import _cleanup, run_episode
from robot_client.executor import create_executor
from robot_client.observations import ObservationBuffer, ObservationCollector
from robot_client.platforms import BI_FLEXIV_LAYOUT, DryRunRobotEnv, get_platform
from robot_client.protocol import build_policy_observation, parse_and_validate_metadata


def capabilities(**changes):
    caps = parse_and_validate_metadata(
        build_server_metadata(MockPolicy(length=200, policy_name="vla", console=True)),
        layout=BI_FLEXIV_LAYOUT,
    )
    # Blocking-thread tests need ample headroom; this is not a production default.
    return replace(caps, **{"rtc_training_max_delay_steps": 99, **changes})


class ReusingEnv(DryRunRobotEnv):
    """A device that overwrites its previous image buffers on every read."""
    def __init__(self):
        super().__init__(BI_FLEXIV_LAYOUT)
        self.reused = {}
        self.reader_threads = []

    def get_observation(self):
        self.reader_threads.append(threading.current_thread().name)
        raw = super().get_observation()
        for key, value in raw.items():
            if isinstance(value, np.ndarray):
                if key not in self.reused:
                    self.reused[key] = value.copy()
                else:
                    self.reused[key][:] = value
                raw[key] = self.reused[key]
        return raw


def test_snapshot_owns_frames_and_current_state_and_history_are_coherent():
    caps = capabilities(history_memory=3, history_stride=30)
    buffer = ObservationBuffer(caps)
    env = ReusingEnv()
    first = None
    for tick in range(121):
        snapshot = buffer.append(env.get_observation(), tick / 30)
        if first is None:
            first = snapshot
    assert buffer.capacity == 91 and len(buffer._history) == 91
    assert snapshot.head_timestamps == (1.0, 2.0, 3.0, 4.0)
    assert [int(frame[0, 0, 0]) for frame in snapshot.head_frames] == [30, 60, 90, 120]
    assert snapshot.head_frames[-1] is snapshot.observation["head"]
    assert snapshot.observation["left_wrist"][0, 0, 0] == 120
    assert snapshot.observation["left_tcp.x"] == pytest.approx(.462)
    assert first.observation["head"][0, 0, 0] == 0
    with pytest.raises(ValueError):
        snapshot.head_frames[-1][:] = 0
    with pytest.raises(TypeError):
        snapshot.observation["left_tcp.x"] = 0
    payload = build_policy_observation(snapshot, caps)
    assert payload["observation.images.head"].shape == (4, 8, 10, 3)
    assert "task" not in payload


def test_history_uses_capture_timestamps_when_slots_are_missed():
    buffer = ObservationBuffer(capabilities(history_memory=3, history_stride=30))
    for index in range(91):
        camera_tick = index + (6 if index >= 45 else 0)
        snapshot = buffer.append(observation(camera_tick), camera_tick / 30)
    # A 200 ms gap must not stretch the requested [-3, -2, -1, 0] s history.
    assert [int(frame[0, 0, 0]) for frame in snapshot.head_frames] == [6, 36, 66, 96]
    assert snapshot.head_timestamps == pytest.approx((.2, 1.2, 2.2, 3.2))


@pytest.mark.parametrize("rtc", [True, False])
def test_capture_continues_during_blocking_inference_and_request_snapshot_is_stable(rtc):
    caps = capabilities(history_memory=2, history_stride=1)
    env = ReusingEnv()
    ws = FakeTransport(caps.use_length)
    gate = ws.gates[0] = Gate()
    executor = create_executor(ws, caps, rtc_enabled=rtc)
    collector = ObservationCollector(env, caps, max_age_s=1).start()
    try:
        first = collector.latest()
        pending = start_call(executor.step, first)
        gate.wait()
        wait_until(lambda: collector.latest().sequence >= first.sequence + 4)
        latest = collector.latest()
        assert not pending.done()
        assert len(ws.requests) == 1
        # Capturing five observations must not count as five dispatched actions.
        assert executor._next_exec_step == 0
        assert ws.requests[0]["observation.images.head"][-1, 0, 0, 0] == first.sequence
        assert first.observation["left_wrist"][0, 0, 0] == first.sequence
        assert latest.head_frames[-1][0, 0, 0] == latest.sequence
        assert set(env.reader_threads) == {"robot-client-capture"}
        gate.release.set()
        pending.result(timeout=2)
        if rtc:
            wait_for_idle(executor)
            retry = ws.gates[1] = Gate()
            latest = collector.latest()
            executor.step(latest)
            retry.wait()
            payload = ws.requests[1]
            assert payload["observation.images.head"][-1, 0, 0, 0] == latest.sequence
            assert payload["observation.images.left_wrist"][0, 0, 0] == latest.sequence
            assert payload["observation.state"][0] == pytest.approx(.45 + latest.sequence * .0001)
            retry.release.set()
    finally:
        for item in ws.gates.values():
            item.release.set()
        collector.close()
        executor.close()
    assert not collector.is_running


def test_slow_request_preparation_holds_neither_capture_nor_control_lock(monkeypatch):
    from robot_client import executor as module
    caps = capabilities()
    env = ReusingEnv()
    ws = FakeTransport(caps.use_length)
    gate = Gate()
    original = module.build_policy_observation
    def prepare(*args, **kwargs):
        gate.hold()
        return original(*args, **kwargs)
    monkeypatch.setattr(module, "build_policy_observation", prepare)
    executor = create_executor(ws, caps, rtc_enabled=True)
    collector = ObservationCollector(env, caps, max_age_s=1).start()
    try:
        first = collector.latest()
        pending = start_call(executor.step, first)
        gate.wait()
        assert executor._cond.acquire(timeout=.2)
        executor._cond.release()
        wait_until(lambda: collector.latest().sequence >= first.sequence + 4)
        assert not ws.requests
        gate.release.set()
        pending.result(timeout=2)
    finally:
        gate.release.set()
        collector.close()
        executor.close()


@pytest.mark.parametrize("rtc", [True, False])
def test_same_snapshot_is_not_submitted_twice(rtc):
    caps = capabilities()
    ws = FakeTransport(caps.use_length)
    clock = ManualClock()
    executor = create_executor(ws, caps, rtc_enabled=rtc, clock=clock)
    snapshot = ObservationBuffer(caps).append(observation(), clock())
    try:
        executor.step(snapshot)
        if rtc:
            wait_for_idle(executor)
        for _ in range(5):
            clock.advance(1 / 30)
            executor.step(snapshot)
        assert len(ws.requests) == 1
    finally:
        executor.close()


def test_capture_failure_wakes_control_loop_without_dispatching_an_action():
    class FailingEnv(ReusingEnv):
        def get_observation(self):
            if self._tick:
                raise RuntimeError("camera failed")
            return super().get_observation()
    caps = capabilities()
    env = FailingEnv()
    ws = FakeTransport(caps.use_length)
    gate = ws.gates[0] = Gate()
    executor = create_executor(ws, caps, rtc_enabled=True)
    collector = ObservationCollector(env, caps, on_error=executor.request_stop).start()
    try:
        pending = start_call(lambda: run_episode(
            env, executor, caps.layout, observations=collector,
            control_hz=30, max_steps=1, stop_event=threading.Event(),
        ))
        gate.wait()
        with pytest.raises(RuntimeError, match="camera failed"):
            pending.result(timeout=2)
        assert not env.sent_actions
    finally:
        gate.release.set()
        collector.close()
        executor.close()


def test_stale_capture_prevents_action_dispatch_and_shutdown_waits_for_read():
    class BlockedEnv(ReusingEnv):
        def get_observation(self):
            if self._tick:
                gate.hold()
            return super().get_observation()
    caps = capabilities()
    gate = Gate()
    env = BlockedEnv()
    clock = ManualClock()
    collector = ObservationCollector(env, caps, clock=clock).start()
    try:
        collector.latest()
        clock.advance(.2)
        gate.wait()
        executor = SimpleNamespace(step=lambda _: pytest.fail("stale observation reached executor"))
        with pytest.raises(TimeoutError, match="observation is"):
            run_episode(env, executor, caps.layout, observations=collector, control_hz=30,
                        max_steps=1, stop_event=threading.Event())
        assert not env.sent_actions
        closing = start_call(collector.close)
        wait_until(collector._stop.is_set)
        assert collector.is_running and not closing.done()
        gate.release.set()
        closing.result(timeout=2)
    finally:
        gate.release.set()
        collector.close()
    assert not collector.is_running


def test_cleanup_refuses_device_close_while_capture_is_stuck():
    calls = []
    def stuck():
        raise TimeoutError("capture stuck")
    collector = SimpleNamespace(close=stuck, is_running=True)
    errors = _cleanup(None, None, SimpleNamespace(close=lambda: calls.append("device")), collector)
    assert len(errors) == 1 and not calls


def test_vla_cli_recreates_capture_history_between_episodes_and_joins_before_device_close(monkeypatch):
    class TrackingEnv(ReusingEnv):
        def reset(self, stop_event=None):
            assert not any(t.name == "robot-client-capture" for t in threading.enumerate())
            super().reset(stop_event)
        def close(self):
            assert not any(t.name == "robot-client-capture" for t in threading.enumerate())
    env = TrackingEnv()
    platform = get_platform("bi_flexiv_rizon4_rt")
    monkeypatch.setattr(platform, "create_dry_run_env", lambda layout: env)
    policy = MockPolicy(length=50, policy_name="vla", console=True)
    policy.task_ready.set()
    with RunningPolicy(policy) as server:
        assert server.run_cli("--dry-run", "--num-episodes", "2", "--max-steps", "5") == 0
    assert len(policy.resets) == 2
    assert len(env.sent_actions) == 10
    assert set(env.reader_threads) == {"robot-client-capture"}
    assert not any(t.name in ("robot-client-capture", "robot-client-rtc") for t in threading.enumerate())
