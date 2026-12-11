from contextlib import contextmanager
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from e2e_harness import (
    Gate, ManualCapture, ManualClock, MockPolicy, action_chunk, build_server_metadata, observation,
    start_call, wait_for_idle, wait_until,
)
from robot_client.cli import _build_parser, _cleanup, run_episode
from robot_client.executor import ExecutionResult, SyncChunkExecutor, create_executor
from robot_client.platforms import (
    BI_FLEXIV_LAYOUT,
    BiFlexivRealEnv,
    DryRunRobotEnv,
    bi_flexiv_rizon4_rt as bi_flexiv_module,
)
from robot_client.protocol import action_vector_to_robot_dict, parse_and_validate_metadata
from robot_client.ws_client import PolicyConnectionError, PolicyProtocolError


class FakeTransport:
    def __init__(self, length, *, grippers=(0.27, 0.81)):
        self.length = length
        self.grippers = grippers
        self.open = True
        self.gates = {}
        self.replies = {}
        self.requests = []
        self.resets = []

    def is_open(self):
        return self.open

    def close_reason_summary(self):
        return "1001 mock closed"

    def reset(self, robot_name):
        self.resets.append(robot_name)

    def infer(self, payload):
        index = len(self.requests)
        self.requests.append(payload)
        if index in self.gates:
            self.gates[index].hold()
        if index in self.replies:
            reply = self.replies[index]
            if isinstance(reply, Exception):
                raise reply
            return reply
        result = action_chunk(self.length, index * 100, self.grippers)
        prefix = payload.get("rtc_action_prefix")
        if prefix is not None:
            result[:len(prefix)] = prefix
        return {"action": result}


@contextmanager
def execution(
    length, *, rtc=True, clock=None, grippers=(0.27, 0.81), console=False,
    prefix_conditioned=True, **options,
):
    policy = MockPolicy(
        length=length, prefix_conditioned=prefix_conditioned, console=console,
        policy_name="vla" if console else "action_policy",
    )
    caps = parse_and_validate_metadata(build_server_metadata(policy), layout=BI_FLEXIV_LAYOUT)
    clock = clock or ManualClock()
    ws = FakeTransport(length, grippers=grippers)
    executor = create_executor(ws, caps, rtc_enabled=rtc, clock=clock, **options)
    try:
        yield executor, ws, clock, ManualCapture(caps, clock)
    finally:
        for gate in ws.gates.values():
            gate.release.set()
        executor.close()


def take_steps(executor, clock, capture, first, last):
    actions = []
    for tick in range(first, last + 1):
        clock.advance(1 / 30)
        result = executor.step(capture(observation(tick)))
        assert result.reason == "ok"
        actions.append(int(result.action_row[0]))
    return actions


def assert_fresh_request(payload, obs_tick):
    assert payload["observation.images.left_wrist"][0, 0, 0] == obs_tick
    assert payload["observation.images.right_wrist"][0, 0, 0] == obs_tick
    assert payload["observation.state"][0] == pytest.approx(0.45 + obs_tick * 0.0001)
    assert "rtc_action_prefix" not in payload and "rtc_prefix_length" not in payload


@pytest.mark.parametrize("prefix_conditioned", [True, False])
def test_default_replans_on_next_fresh_tick_and_aligns_reply(prefix_conditioned):
    with execution(50, prefix_conditioned=prefix_conditioned) as (executor, ws, clock, capture):
        first_gate = ws.gates[1] = Gate()
        next_gate = ws.gates[2] = Gate()
        assert executor.step(capture(observation(0))).action_row[0] == 0
        wait_for_idle(executor)

        # A nearly full queue must not postpone the next visual inference.
        assert take_steps(executor, clock, capture, 1, 1) == [1]
        first_gate.wait()
        payload = ws.requests[1]
        assert payload["observation.images.left_wrist"][0, 0, 0] == 1
        assert payload["observation.images.right_wrist"][0, 0, 0] == 1
        assert payload["observation.state"][0] == pytest.approx(0.4501)
        if prefix_conditioned:
            assert payload["rtc_prefix_length"] == 4
            np.testing.assert_array_equal(payload["rtc_action_prefix"][:, 0], [1, 2, 3, 4])
        else:
            assert "rtc_action_prefix" not in payload

        # While inference is running, keep executing; never queue another job.
        assert take_steps(executor, clock, capture, 2, 4) == [2, 3, 4]
        assert len(ws.requests) == 2 and executor._pending_job is None
        first_gate.release.set()
        wait_for_idle(executor)
        assert executor._queue_start_step == 5
        assert executor._queue[0, 0] == 104  # discard the four already-executed rows
        assert len(ws.requests) == 2  # worker must not reuse its old observation

        assert take_steps(executor, clock, capture, 5, 5) == [104]
        next_gate.wait()
        fresh = ws.requests[2]
        assert fresh["observation.images.left_wrist"][0, 0, 0] == 5
        assert fresh["observation.images.right_wrist"][0, 0, 0] == 5
        assert fresh["observation.state"][0] == pytest.approx(0.4505)
        if prefix_conditioned:
            np.testing.assert_array_equal(fresh["rtc_action_prefix"][:, 0], [104, 105, 106, 107])
        next_gate.release.set()
        wait_for_idle(executor)


def test_explicit_queue_threshold_remains_opt_in():
    with execution(50, trigger_remaining=8) as (executor, ws, clock, capture):
        gate = ws.gates[1] = Gate()
        assert executor.step(capture(observation(0))).action_row[0] == 0
        assert take_steps(executor, clock, capture, 1, 41) == list(range(1, 42))
        assert len(ws.requests) == 1
        assert take_steps(executor, clock, capture, 42, 42) == [42]
        gate.wait()
        assert ws.requests[1]["observation.images.left_wrist"][0, 0, 0] == 42


def test_latency_spike_discards_reply_keeps_valid_queue_and_recovers():
    with execution(50) as (executor, ws, clock, capture):
        gate = ws.gates[1] = Gate()
        assert executor.step(capture(observation(0))).action_row[0] == 0
        assert take_steps(executor, clock, capture, 1, 5) == [1, 2, 3, 4, 5]
        gate.wait()
        assert ws.requests[1]["rtc_prefix_length"] == 4
        gate.release.set()
        wait_for_idle(executor)
        assert executor._fatal_error is None
        assert executor._worker.is_alive()
        # The late response's unconditioned suffix must never replace the old queue.
        retry = ws.gates[2] = Gate()
        assert take_steps(executor, clock, capture, 6, 6) == [6]
        retry.wait()
        payload = ws.requests[2]
        assert payload["observation.images.left_wrist"][0, 0, 0] == 6
        assert payload["rtc_prefix_length"] == 4  # never exceed the trained budget
        np.testing.assert_array_equal(payload["rtc_action_prefix"][:, 0], [6, 7, 8, 9])
        retry.release.set()
        wait_for_idle(executor)
        # Recover with the fresh result, aligned after the action already executed.
        assert executor._queue_start_step == 7
        np.testing.assert_array_equal(executor._queue[:4, 0], [7, 8, 9, 204])


def test_empty_queue_latency_failure_wakes_control_loop():
    with execution(50) as (executor, ws, clock, capture):
        gate = ws.gates[0] = Gate()
        pending = start_call(executor.step, capture(observation(0)))
        gate.wait()
        clock.advance(0.2)
        gate.release.set()
        with pytest.raises(TimeoutError, match=r"empty queue took 200.0 ms.*133.3 ms"):
            pending.result(timeout=2)
        assert executor._next_exec_step == 0 and len(ws.requests) == 1
        executor._worker.join(timeout=2)
        assert not executor._worker.is_alive()


@pytest.mark.parametrize("options", [{"initial_delay_steps": 5}, {"trigger_remaining": 50}])
def test_invalid_rtc_limits_rejected_before_worker_starts(options):
    with pytest.raises(ValueError):
        with execution(50, **options):
            pytest.fail("invalid RTC limits were accepted")


def test_short_chunk_bounds_automatic_prefix():
    with execution(2) as (executor, ws, clock, capture):
        gate = ws.gates[1] = Gate()
        assert executor.step(capture(observation(0))).action_row[0] == 0
        assert take_steps(executor, clock, capture, 1, 1) == [1]
        gate.wait()
        assert ws.requests[1]["rtc_prefix_length"] == 1
        gate.release.set()
        wait_for_idle(executor)


def test_cli_defaults_select_continuous_rtc_and_automatic_prefix():
    args = _build_parser().parse_args([])
    assert args.rtc and args.rtc_trigger_remaining is None and args.rtc_initial_delay_steps is None


def test_mid_request_starvation_discards_late_reply_and_uses_fresh_observation():
    with execution(50, trigger_remaining=1) as (executor, ws, clock, capture):
        gate = ws.gates[1] = Gate()
        first = executor.step(capture(observation(0)))
        actions = [int(first.action_row[0]), *take_steps(executor, clock, capture, 1, 49)]
        assert actions == list(range(50))
        gate.wait()
        assert ws.requests[1]["rtc_prefix_length"] == 1

        clock.advance(30 / 30)
        waiting = start_call(executor.step, capture(observation(50)))
        wait_until(lambda: executor._control_step == 51)
        gate.release.set()
        stale = waiting.result(timeout=2)
        assert stale.reason == "stale_discarded" and stale.action_row is None
        assert executor._next_exec_step == 50

        fresh = executor.step(capture(observation(51)))
        assert fresh.action_row[0] == 200
        assert_fresh_request(ws.requests[2], 51)


def test_queue_expiry_after_pause_without_inflight_request():
    with execution(50) as (executor, ws, clock, capture):
        assert executor.step(capture(observation(0))).action_row[0] == 0
        wait_for_idle(executor)
        clock.advance(2.0)
        assert executor.step(capture(observation(17))).action_row[0] == 100
        assert_fresh_request(ws.requests[1], 17)


@pytest.mark.parametrize("order", ["worker_returned_first", "control_checked_first", "early_merge_then_pause"])
def test_unexecuted_prefix_rows_keep_source_expiry_in_every_order(order):
    with execution(50, trigger_remaining=25, initial_delay_steps=4) as (executor, ws, clock, capture):
        gate = ws.gates[1] = Gate()
        assert executor.step(capture(observation(0))).action_row[0] == 0
        assert take_steps(executor, clock, capture, 1, 25) == list(range(1, 26))
        gate.wait()
        assert ws.requests[1]["rtc_prefix_length"] == 4
        np.testing.assert_array_equal(ws.requests[1]["rtc_action_prefix"][:, 0], [25, 26, 27, 28])

        if order == "early_merge_then_pause":
            clock.now = 1.50
            gate.release.set()
            wait_for_idle(executor)
            np.testing.assert_allclose(executor._queue_row_expires_at[:3], [50 / 30] * 3)
            assert executor._queue_row_expires_at[3] == pytest.approx(75 / 30)
            assert executor._queue[0, 0] == 26

        clock.now = 1.72
        if order == "worker_returned_first":
            gate.release.set()
            wait_for_idle(executor)
        elif order == "control_checked_first":
            waiting = start_call(executor.step, capture(observation(26)))
            wait_until(lambda: executor._queue is None)
            gate.release.set()
            result = waiting.result(timeout=2)
            assert result.reason == "stale_discarded" and result.action_row is None
        assert executor._next_exec_step == 26
        fresh = executor.step(capture(observation(66)))
        assert fresh.action_row[0] == 200
        assert_fresh_request(ws.requests[2], 66)


def test_prefix_overflow_discards_and_adapts_delay():
    with execution(12, trigger_remaining=8, initial_delay_steps=2) as (executor, ws, clock, capture):
        for index in (1, 2):
            ws.gates[index] = Gate()
        assert executor.step(capture(observation(0))).action_row[0] == 0
        assert take_steps(executor, clock, capture, 1, 6) == list(range(1, 7))
        ws.gates[1].wait()
        assert ws.requests[1]["rtc_prefix_length"] == 2
        ws.gates[1].release.set()
        wait_for_idle(executor)
        assert executor._queue_start_step == 0
        assert take_steps(executor, clock, capture, 7, 7) == [7]
        ws.gates[2].wait()
        assert ws.requests[2]["rtc_prefix_length"] == 3
        np.testing.assert_array_equal(ws.requests[2]["rtc_action_prefix"][:, 0], [7, 8, 9])
        assert ws.requests[2]["observation.images.left_wrist"][0, 0, 0] == 7


@pytest.mark.parametrize("prefix_conditioned", [True, False])
def test_zero_delay_omits_prefix_and_unconditioned_replies_replace_queue(prefix_conditioned):
    with execution(
        8, prefix_conditioned=prefix_conditioned, initial_delay_steps=0, trigger_remaining=4,
    ) as (executor, ws, clock, capture):
        assert executor.step(capture(observation(0))).action_row[0] == 0
        assert take_steps(executor, clock, capture, 1, 4) == [1, 2, 3, 4]
        wait_for_idle(executor)
        assert_fresh_request(ws.requests[0], 0)
        assert_fresh_request(ws.requests[1], 4)
        assert executor.step(capture(observation(5))).action_row[0] == 101
        wait_for_idle(executor)
        assert take_steps(executor, clock, capture, 6, 8) == [102, 103, 104]
        wait_for_idle(executor)
        assert len(ws.requests) >= 3
        if not prefix_conditioned:
            assert_fresh_request(ws.requests[2], 8)


def test_prefix_and_dispatch_share_sanitized_gripper_values_across_refills():
    with execution(8, trigger_remaining=6, grippers=(-0.08, 1.05)) as (executor, ws, clock, capture):
        assert executor.step(capture(observation(0))).action_row[18:].tolist() == [0.0, 1.0]
        rows = []
        for tick in range(1, 10):
            clock.advance(1 / 30)
            rows.append(executor.step(capture(observation(tick))).action_row)
            wait_for_idle(executor)
        for payload in ws.requests[1:]:
            tick = payload["observation.images.left_wrist"][0, 0, 0]
            prefix = payload["rtc_action_prefix"]
            np.testing.assert_array_equal(prefix[0], rows[tick - 1])
            np.testing.assert_array_equal(prefix[:, 18:], np.tile([0.0, 1.0], (len(prefix), 1)))
            command = action_vector_to_robot_dict(rows[tick - 1], BI_FLEXIV_LAYOUT)
            assert (command["left_gripper.pos"], command["right_gripper.pos"]) == (0.0, 1.0)
        assert len(ws.requests) >= 3


def test_reset_cancels_unpicked_pending_job():
    with execution(8, trigger_remaining=7) as (executor, ws, clock, capture):
        assert executor.step(capture(observation(0))).action_row[0] == 0
        worker = executor._worker
        with executor._cond:
            assert take_steps(executor, clock, capture, 1, 1) == [1]
            assert executor._pending_job is not None and executor._active_job is None
            executor.reset()
            assert executor._pending_job is None and executor._active_job is None
        assert len(ws.requests) == 1 and ws.resets == ["flexiv"]
        assert executor.step(capture(observation(2))).action_row[0] == 100
        assert executor._worker is worker


@pytest.mark.parametrize("old_reply", [
    None, {"action": None, "status": "task_required"}, {"server_timing": {"infer_ms": 5}},
])
def test_reset_discards_old_action_task_or_invalid_payload_and_reuses_worker(old_reply):
    with execution(8, console=True) as (executor, ws, clock, capture):
        gate = ws.gates[0] = Gate()
        if old_reply is not None:
            ws.replies[0] = old_reply
        worker = executor._worker
        old_step = start_call(executor.step, capture(observation(0)))
        gate.wait()
        reset = start_call(executor.reset)
        wait_until(lambda: executor._resetting)
        assert old_step.result(timeout=2).reason == "stopped"
        gate.release.set()
        reset.result(timeout=2)
        capture.reset()
        new_step = executor.step(capture(observation(10)))
        assert (new_step.reason, new_step.tick, new_step.action_row[0]) == ("ok", 0, 100)
        assert executor._worker is worker and worker.is_alive()
        assert not executor._waiting_for_task
        np.testing.assert_array_equal(ws.requests[1]["observation.images.head"][:, 0, 0, 0], [10] * 3)


@pytest.mark.parametrize("error", [
    PolicyProtocolError("text error"), PolicyConnectionError("peer closed"), ValueError("unexpected infer error"),
])
def test_transport_failure_clears_active_job_and_wakes_step_and_reset(error):
    with execution(8) as (executor, ws, clock, capture):
        gate = ws.gates[0] = Gate()
        ws.replies[0] = error
        step = start_call(executor.step, capture(observation()))
        gate.wait()
        gate.release.set()
        with pytest.raises(type(error)) as raised:
            step.result(timeout=2)
        assert raised.value is error and executor._active_job is None
        executor._worker.join(timeout=2)
        assert not executor._worker.is_alive()
        with pytest.raises(type(error)):
            executor.reset()


@pytest.mark.parametrize("rtc", [False, True])
def test_peer_close_blocks_cached_rows(rtc):
    with execution(8, rtc=rtc) as (executor, ws, clock, capture):
        assert executor.step(capture(observation())).action_row[0] == 0
        ws.open = False
        with pytest.raises(PolicyConnectionError, match="1001"):
            executor.step(capture(observation(1)))
        assert executor._next_exec_step == 1 and len(ws.requests) == 1


def test_single_step_routes_to_sync_and_accepts_positive_latency():
    with execution(1, rtc=True) as (executor, ws, clock, capture):
        assert isinstance(executor, SyncChunkExecutor)
        gate = ws.gates[0] = Gate()
        step = start_call(executor.step, capture(observation()))
        gate.wait()
        clock.advance(1.0)
        gate.release.set()
        assert step.result(timeout=2).last_infer_ms == 1000
        assert_fresh_request(ws.requests[0], 0)


@pytest.mark.parametrize("length,rtc", [(8, False), (1, True)])
def test_stop_during_blocking_sync_inference_dispatches_zero_actions(length, rtc):
    with execution(length, rtc=rtc) as (executor, ws, clock, capture):
        env = DryRunRobotEnv(BI_FLEXIV_LAYOUT)
        stop = threading.Event()
        gate = ws.gates[0] = Gate()
        assert isinstance(executor, SyncChunkExecutor)
        episode = start_call(
            lambda: run_episode(
                env, executor, BI_FLEXIV_LAYOUT, control_hz=30, max_steps=1, stop_event=stop, clock=clock,
                observations=SimpleNamespace(latest=lambda: capture(env.get_observation()), check_health=lambda: None),
            ),
        )
        gate.wait()
        stop.set()
        executor.request_stop()
        gate.release.set()
        assert episode.result(timeout=2) == 0
        assert env.sent_actions == []


def test_run_episode_checks_stop_even_if_step_returns_action():
    stop = threading.Event()
    env = DryRunRobotEnv(BI_FLEXIV_LAYOUT)

    def step(_obs):
        stop.set()
        return ExecutionResult(action_chunk(1)[0], 0)

    assert run_episode(
        env, SimpleNamespace(step=step), BI_FLEXIV_LAYOUT, control_hz=30, max_steps=1, stop_event=stop,
        observations=SimpleNamespace(latest=env.get_observation, check_health=lambda: None),
    ) == 0
    assert not env.sent_actions


def test_consecutive_stale_discards_timeout_with_latency():
    clock = ManualClock()
    stop = threading.Event()
    env = DryRunRobotEnv(BI_FLEXIV_LAYOUT)

    def step(_obs):
        clock.advance(0.5)
        return ExecutionResult(None, 0, "stale_discarded", last_infer_ms=500.0)

    with pytest.raises(TimeoutError, match=r"3 consecutive stale replies over 1.00 s .*500.0 ms"):
        run_episode(
            env, SimpleNamespace(step=step), BI_FLEXIV_LAYOUT, control_hz=30, max_steps=1, stop_event=stop,
            clock=clock, stale_retry_timeout_s=1.0,
            observations=SimpleNamespace(latest=env.get_observation, check_health=lambda: None),
        )
    assert not env.sent_actions


class FakeArm:
    def __init__(self, states):
        self._states = iter(states)
        self.moving = False

    def is_moving(self):
        self.moving = next(self._states, self.moving)
        return self.moving


class FakeRobot:
    def __init__(self, left, right, *, go_to_start=True, left_running=True, right_running=True):
        self.config = SimpleNamespace(go_to_start=go_to_start)
        self._left_cc = FakeArm(left)
        self._right_cc = FakeArm(right)
        self.left_rt_running = left_running
        self.right_rt_running = right_running
        self.reset_calls = self.action_calls = self.close_calls = 0

    @property
    def rt_moving(self):
        return self._left_cc.is_moving() | self._right_cc.is_moving()

    def reset_to_initial_position(self):
        self.reset_calls += 1

    def send_action(self, _action):
        self.action_calls += 1

    def disconnect(self):
        self.close_calls += 1


def real_env_with_fake_driver(robot, monkeypatch):
    clock = ManualClock()
    monkeypatch.setattr(bi_flexiv_module, "time", SimpleNamespace(monotonic=clock, sleep=clock.advance))
    env = BiFlexivRealEnv(robot.config)
    env._robot = robot
    env._connected = True
    return env


@pytest.mark.parametrize("go_to_start", [True, False])
def test_real_reset_refuses_pre_moving_arm_without_driver_reset_or_action(go_to_start, monkeypatch):
    robot = FakeRobot([True, False], [False], go_to_start=go_to_start)
    env = real_env_with_fake_driver(robot, monkeypatch)
    with pytest.raises(RuntimeError, match="already moving"):
        env.reset()
    assert robot.reset_calls == robot.action_calls == 0


def test_real_async_reset_refuses_mixed_rt_state(monkeypatch):
    robot = FakeRobot([False], [False], left_running=False)
    env = real_env_with_fake_driver(robot, monkeypatch)
    with pytest.raises(RuntimeError, match="both RT arms"):
        env.reset()
    assert robot.reset_calls == robot.action_calls == 0


@pytest.mark.parametrize("left,right,error,message", [
    ([False, True, False], [False], TimeoutError, "start"),
    ([False, True], [False, True, False], TimeoutError, "finish"),
    ([False, True, False, False], [False, False, True, False], None, ""),
])
def test_real_async_reset_checks_each_arm_start_and_completion(left, right, error, message, monkeypatch):
    robot = FakeRobot(left, right)
    env = real_env_with_fake_driver(robot, monkeypatch)
    if error:
        with pytest.raises(error, match=message):
            env.reset(start_timeout_s=0.021, move_timeout_s=0.021)
    else:
        env.reset(start_timeout_s=0.021, move_timeout_s=0.021)
        assert not robot.rt_moving
    assert robot.reset_calls == 1 and robot.action_calls == 0


def test_real_blocking_reset_succeeds_when_idle(monkeypatch):
    robot = FakeRobot([False], [False], go_to_start=False)
    env = real_env_with_fake_driver(robot, monkeypatch)
    env.reset()
    assert robot.reset_calls == 1 and robot.action_calls == 0


def test_teardown_continues_after_executor_close_failure(monkeypatch):
    calls = []
    robot = FakeRobot([False], [False])
    env = real_env_with_fake_driver(robot, monkeypatch)

    def fail():
        calls.append("executor")
        raise RuntimeError("close failed")

    failures = _cleanup(
        SimpleNamespace(close=fail), SimpleNamespace(close=lambda: calls.append("WebSocket")), env,
    )
    assert [str(error) for error in failures] == ["close failed"]
    assert calls == ["executor", "WebSocket"] and robot.close_calls == 1


def test_bi_rebot_real_env_reset_and_disconnect(monkeypatch):
    from robot_client.platforms import BiRebotRealEnv, bi_rebot_b601_rt as rebot_module

    clock = ManualClock()
    monkeypatch.setattr(rebot_module, "time", SimpleNamespace(monotonic=clock, sleep=clock.advance))

    class FakeRebot:
        def __init__(self):
            self._moving = iter([False, True, True, False])
            self.reset_calls = self.disconnect_calls = 0

        @property
        def rt_moving(self):
            return next(self._moving, False)

        def reset_to_initial_position(self):
            self.reset_calls += 1

        def disconnect(self, *, reset=True):
            self.disconnect_calls += 1

    robot = FakeRebot()
    env = BiRebotRealEnv(SimpleNamespace(reset_on_exit=True), go_to_start=True)
    env._robot = robot
    env.reset()
    assert robot.reset_calls == 0  # first reset already handled by connect(go_to_start=True)
    env.reset()
    assert robot.reset_calls == 1
    env.close()
    assert robot.disconnect_calls == 1


def test_bi_elite_real_env_reset_generation_and_error(monkeypatch):
    from robot_client.platforms import BiEliteRealEnv, bi_elite_cs66_rt as elite_module

    clock = ManualClock()
    monkeypatch.setattr(elite_module, "time", SimpleNamespace(monotonic=clock, sleep=clock.advance))

    class FakeElite:
        def __init__(self, error=""):
            self.reset_generation = 0
            self._moving = False
            self._error = error
            self.reset_calls = self.disconnect_calls = 0

        @property
        def rt_moving(self):
            return self._moving

        def reset_to_initial_position(self):
            self.reset_calls += 1
            self.reset_generation += 1

        def get_reset_status(self):
            return {"state": "error" if self._error else "done", "active": False, "error": self._error}

        def disconnect(self):
            self.disconnect_calls += 1

    ok_robot = FakeElite()
    env = BiEliteRealEnv(SimpleNamespace(), go_to_start=True)
    env._robot = ok_robot
    env.reset()
    assert ok_robot.reset_calls == 0
    env.reset()
    assert ok_robot.reset_calls == 1
    env.close()
    assert ok_robot.disconnect_calls == 1

    err_robot = FakeElite(error="joint limit exceeded")
    err_env = BiEliteRealEnv(SimpleNamespace(), go_to_start=True)
    err_env._robot = err_robot
    err_env.reset()
    with pytest.raises(RuntimeError, match="joint limit exceeded"):
        err_env.reset()
