"""Hardware-free scenarios shared by pytest and the standalone verifier."""

import asyncio
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
import errno
from functools import partial
import hmac
import http
import os
from pathlib import Path
from queue import Empty, Queue
import socket
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import websockets.asyncio.server as _ws_server
import websockets.frames
from websockets.sync.client import connect as websocket_connect

from robot_client import cli, ws_client
from robot_client.executor import create_executor
from robot_client.observations import ObservationBuffer
from robot_client.msgpack_numpy import Packer, unpackb
from robot_client.platforms import (
    BI_ELITE_LAYOUT,
    BI_FLEXIV_LAYOUT,
    BI_REBOT_LAYOUT,
    DryRunRobotEnv,
)
from robot_client.protocol import RobotLayout, parse_and_validate_metadata
from robot_client.ws_client import PolicyConnectionError, PolicyProtocolError, PolicyWebsocketClient


def build_server_metadata(model, robot_name: str | None = None) -> dict:
    selected_robot = robot_name or getattr(getattr(model, "data_config", None), "data_name", None)
    if not selected_robot or selected_robot == "multi":
        raise ValueError("robot_name is required when the checkpoint does not select one robot.")
    return {**model.get_metadata(), "robot_name": selected_robot}


class _LocalPolicyServer:
    """Minimal WebSocket policy server implementing the standard wire protocol for standalone tests."""

    def __init__(self, policy, host="127.0.0.1", port=0, metadata=None, api_key=None):
        self._policy = policy
        self._host = host
        self._port = port
        self._metadata = metadata or {}
        self._api_key = api_key if api_key else None
        self._active_connection = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="test-ws-policy")

    def close_executor(self):
        self._executor.shutdown(wait=False)

    def _process_request(self, connection, request):
        if request.path == "/healthz":
            return connection.respond(http.HTTPStatus.OK, "OK\n")
        if self._api_key is not None:
            auth = request.headers.get("Authorization", "")
            if not hmac.compare_digest(auth, f"Api-Key {self._api_key}"):
                return connection.respond(http.HTTPStatus.UNAUTHORIZED, "Unauthorized\n")
        return None

    async def start(self):
        return await _ws_server.serve(
            self._handler, self._host, self._port, compression=None, process_request=self._process_request,
        )

    async def _handler(self, websocket):
        if self._active_connection is not None:
            await websocket.close(code=1013, reason="Only one policy client is supported.")
            return
        self._active_connection = websocket
        packer = Packer()
        loop = asyncio.get_running_loop()
        try:
            await websocket.send(packer.pack(self._metadata))
            reset_received = False
            while True:
                obs = unpackb(await websocket.recv())
                is_reset = isinstance(obs, dict) and isinstance(obs.get("reset"), (bool, np.bool_)) and bool(obs["reset"])
                if not reset_received and not is_reset:
                    raise ValueError("The first request on a new connection must be a reset request.")
                started = time.monotonic()
                action = await loop.run_in_executor(self._executor, self._policy.infer, obs)
                infer_ms = (time.monotonic() - started) * 1000
                reset_received = True
                await websocket.send(packer.pack({**action, "server_timing": {"infer_ms": infer_ms}}))
        except websockets.ConnectionClosed:
            pass
        except Exception:
            try:
                await websocket.send("Inference request failed. See the policy server log for the traceback.")
                await websocket.close(
                    code=websockets.frames.CloseCode.INTERNAL_ERROR,
                    reason="Internal policy server error.",
                )
            except websockets.ConnectionClosed:
                pass
        finally:
            if self._active_connection is websocket:
                self._active_connection = None


def _resolve_server_class():
    external_repo = os.environ.get("POLICY_SERVER_REPO")
    if not external_repo:
        return _LocalPolicyServer
    repo = Path(external_repo).expanduser().resolve()
    sys.path.insert(0, str(repo))
    try:
        from deploy.websocket_policy_server import WebsocketPolicyServer
        return WebsocketPolicyServer
    finally:
        sys.path.remove(str(repo))


PolicyServerClass = _resolve_server_class()


class ManualClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class ManualCapture:
    """Deterministic capture source for executor-only tests (no device thread)."""
    def __init__(self, caps, clock):
        self.caps, self.clock = caps, clock
        self.reset()

    def reset(self):
        self.buffer = ObservationBuffer(self.caps)

    def __call__(self, raw):
        return self.buffer.append(raw, self.clock())


class Gate:
    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()

    def hold(self):
        self.entered.set()
        assert self.release.wait(4), "inference gate was not released"

    def wait(self):
        assert self.entered.wait(3), "inference did not reach the gate"


def start_call(fn, *args):
    future = Future()

    def call():
        try:
            future.set_result(fn(*args))
        except BaseException as exc:
            future.set_exception(exc)

    threading.Thread(target=call, daemon=True).start()
    return future


def wait_until(predicate, *, timeout=2.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("timed out waiting for test state")
        time.sleep(0.001)


def wait_for_idle(executor):
    with executor._cond:
        assert executor._cond.wait_for(
            lambda: executor._active_job is None and executor._pending_job is None, timeout=3,
        ), "RTC worker did not settle"


def observation(tick=0, layout: RobotLayout = BI_FLEXIV_LAYOUT):
    env = DryRunRobotEnv(layout)
    env._tick = tick
    return env.get_observation()


def action_chunk(length, start=0, grippers=(0.27, 0.81), layout: RobotLayout = BI_FLEXIV_LAYOUT):
    obs = observation(0, layout=layout)
    row = [obs[key] for key in layout.state_action_keys]
    result = np.tile(np.asarray(row, dtype=np.float32), (length, 1))
    result[:, 0] = np.arange(start, start + length)
    for idx, value in zip(layout.gripper_indices, grippers):
        result[:, idx] = value
    return result


_ALL_CANONICAL_LAYOUTS = {
    BI_FLEXIV_LAYOUT.name: BI_FLEXIV_LAYOUT,
    BI_REBOT_LAYOUT.name: BI_REBOT_LAYOUT,
    BI_ELITE_LAYOUT.name: BI_ELITE_LAYOUT,
}


class MockPolicy:
    def __init__(
        self, *, length=8, robot_name="flexiv", layout: RobotLayout | None = None,
        prefix_conditioned=True, policy_name="action_policy", console=False,
    ):
        self.layout = layout or _ALL_CANONICAL_LAYOUTS.get(robot_name, BI_FLEXIV_LAYOUT)
        self.data_config = SimpleNamespace(data_name=robot_name)
        self.length = length
        self.prefix_conditioned = prefix_conditioned
        self.policy_name = policy_name
        self.console = console
        self.task_ready = threading.Event()
        self.requests = []
        self.resets = []
        self.gates = {}
        self.failure_at = None
        self.invalid_reset = False

    def get_metadata(self):
        metadata = dict(
            policy_name=self.policy_name, use_length=self.length, checkpoint_chunk_size=self.length,
            action_output_dim=self.layout.action_dim, chunk_ret=True, prefix_conditioned=self.prefix_conditioned,
            rtc_training_max_delay_steps=4 if self.prefix_conditioned else 0,
            action_chunk_timebase="request_observation", history_memory=2, history_stride=2,
        )
        if self.console:
            metadata["task_source"] = "server"
        return metadata

    def infer(self, payload):
        if payload.get("reset"):
            self.resets.append(payload["robo_name"])
            assert payload["robo_name"] == self.data_config.data_name
            return {} if self.invalid_reset else {"action": None}

        sequence = len(self.requests)
        self.requests.append(payload)
        if sequence in self.gates:
            self.gates[sequence].hold()
        if sequence == self.failure_at:
            raise RuntimeError("mock policy failure")
        if self.console and not self.task_ready.is_set():
            return {"action": None, "status": "task_required"}

        first_wire_cam = self.layout.image_keys[0][1]
        image = payload[first_wire_cam]
        assert image.dtype == np.uint8 and image[0, 0, 1:].tolist() == [70, 121]
        state = payload["observation.state"]
        assert state.dtype == np.float32 and state.shape == (self.layout.action_dim,)
        tick = int(image[0, 0, 0])
        assert np.isclose(state[0], np.float32(0.45 + tick * 0.0001))
        chunk = action_chunk(self.length, tick, layout=self.layout)
        if "rtc_action_prefix" in payload:
            assert self.prefix_conditioned
            prefix = payload["rtc_action_prefix"]
            assert prefix.dtype == np.float32 and prefix.shape == (payload["rtc_prefix_length"], self.layout.action_dim)
            chunk[:len(prefix)] = prefix
        else:
            assert "rtc_prefix_length" not in payload
        return {"action": chunk}


class _MemoryListener:
    sockets = ()

    def __init__(self):
        self.serving = True
        self.loop = asyncio.get_running_loop()

    def get_loop(self):
        return self.loop

    def is_serving(self):
        return self.serving

    def close(self):
        self.serving = False

    async def wait_closed(self):
        pass


class _MemoryTransport(asyncio.Transport):
    def __init__(self, protocol, incoming):
        super().__init__()
        self.protocol = protocol
        self.incoming = incoming
        self.closing = False

    def set_write_buffer_limits(self, high=None, low=None):
        pass

    def pause_reading(self):
        pass

    def resume_reading(self):
        pass

    def write(self, data):
        self.incoming.put(bytes(data))

    def receive(self, data):
        if not self.closing:
            self.protocol.data_received(data)

    def can_write_eof(self):
        return True

    def write_eof(self):
        self.incoming.put(b"")

    def is_closing(self):
        return self.closing

    def close(self):
        if not self.closing:
            self.closing = True
            self.write_eof()
            self.protocol.connection_lost(None)

    abort = close


class _MemoryClientStream:
    def __init__(self):
        self.incoming = Queue()
        self.timeout = None
        self.loop = self.peer = None

    def settimeout(self, timeout):
        self.timeout = timeout

    def sendall(self, data):
        self.loop.call_soon_threadsafe(self.peer.receive, data)

    def recv(self, _size):
        try:
            return self.incoming.get(timeout=self.timeout)
        except Empty as exc:
            raise TimeoutError from exc

    def shutdown(self, how):
        self.loop.call_soon_threadsafe(self.peer.close)
        if how == socket.SHUT_RDWR:
            self.incoming.put(b"")

    def close(self):
        self.shutdown(socket.SHUT_RDWR)


def _requires_memory_transport():
    try:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
    except OSError as exc:
        if exc.errno not in (errno.EPERM, errno.EACCES):
            raise
        return True
    return False


class RunningPolicy:
    def __init__(self, policy, *, api_key=None):
        self.policy = policy
        self.service = PolicyServerClass(
            policy, host="127.0.0.1", port=0, metadata=build_server_metadata(policy), api_key=api_key,
        )
        self._ready = Future()
        self._finished = Future()
        self._stream = _MemoryClientStream() if _requires_memory_transport() else None
        self.transport = "in-process byte transport (loopback TCP unavailable)" if self._stream else "loopback TCP"
        self._thread = threading.Thread(target=self._run, name="test-policy-server", daemon=True)

    async def _serve(self):
        self._loop = asyncio.get_running_loop()
        self._shutdown = asyncio.Event()
        if self._stream:
            async def attach(factory, host, port, **kwargs):
                protocol = factory()
                transport = _MemoryTransport(protocol, self._stream.incoming)
                self._stream.loop, self._stream.peer = self._loop, transport
                protocol.connection_made(transport)
                return _MemoryListener()

            with patch.object(self._loop, "create_server", attach):
                server = await self.service.start()
        else:
            server = await self.service.start()
        self.port = server.sockets[0].getsockname()[1] if server.sockets else 8006
        self._ready.set_result(None)
        pulse = None
        if self._stream:
            async def wake_restricted_loop():
                while True:
                    await asyncio.sleep(0.002)

            pulse = asyncio.create_task(wake_restricted_loop())
        try:
            async with server:
                await self._shutdown.wait()
        finally:
            if pulse is not None:
                pulse.cancel()

    def _run(self):
        try:
            asyncio.run(self._serve())
            self._finished.set_result(None)
        except BaseException as exc:
            if not self._ready.done():
                self._ready.set_exception(exc)
            self._finished.set_exception(exc)
        finally:
            self.service.close_executor()

    def __enter__(self):
        self._thread.start()
        self._ready.result(timeout=4)
        return self

    def __exit__(self, *_):
        for gate in self.policy.gates.values():
            gate.release.set()
        self._loop.call_soon_threadsafe(self._shutdown.set)
        self._thread.join(timeout=5)
        assert not self._thread.is_alive(), "policy server leaked a thread"
        self._finished.result(timeout=1)

    @contextmanager
    def _client_transport(self):
        if not self._stream:
            yield
            return
        connect = partial(websocket_connect, sock=self._stream, unix=True)
        with (patch.object(ws_client, "connect", connect),
              patch("websockets.sync.client.connect", connect)):
            yield

    @contextmanager
    def client(self, **kwargs):
        with self._client_transport():
            client = PolicyWebsocketClient(port=self.port, recv_timeout=3, **kwargs)
        try:
            yield client
        finally:
            client.close()

    def run_cli(self, *args):
        with self._client_transport():
            return cli.main(["--port", str(self.port), *args])

    def disconnect(self):
        async def close_peer():
            await self.service._active_connection.close(code=1001, reason="mock server shutdown")

        asyncio.run_coroutine_threadsafe(close_peer(), self._loop).result(timeout=3)


@contextmanager
def executor_for(client, *, rtc=True, clock=None, layout: RobotLayout = BI_FLEXIV_LAYOUT, **options):
    caps = parse_and_validate_metadata(client.metadata, layout=layout)
    client.reset(caps.robot_name)
    clock = clock or ManualClock()
    executor = create_executor(client, caps, rtc_enabled=rtc, clock=clock, **options)
    try:
        yield executor, ManualCapture(caps, clock)
    finally:
        executor.close()
        if rtc and caps.use_length >= 2:
            assert not executor._worker.is_alive()


def verify_rtc(*, prefix_conditioned=True, robot_name="flexiv"):
    layout = _ALL_CANONICAL_LAYOUTS[robot_name]
    policy = MockPolicy(robot_name=robot_name, layout=layout, prefix_conditioned=prefix_conditioned)
    gate = policy.gates[1] = Gate()
    clock = ManualClock()
    with RunningPolicy(policy, api_key="mock-key") as server, server.client(api_key="mock-key") as client:
        with executor_for(client, clock=clock, trigger_remaining=3, layout=layout) as (executor, capture):
            actions = []
            for tick in range(23):
                result = executor.step(capture(observation(tick, layout=layout)))
                actions.append(int(result.action_row[0]))
                if tick == 5:
                    gate.wait()
                    gate.release.set()
                wait_for_idle(executor)
                clock.advance(1 / 30)
            assert actions == list(range(23)), actions
            assert len(policy.requests) >= 3
            assert all(("rtc_action_prefix" in req) == prefix_conditioned for req in policy.requests[1:])
            assert policy.resets == [robot_name]
        return server.transport


def verify_reset():
    policy = MockPolicy()
    gate = policy.gates[0] = Gate()
    with RunningPolicy(policy) as server, server.client() as client, executor_for(client) as (executor, capture):
        worker = executor._worker
        first = start_call(executor.step, capture(observation()))
        gate.wait()
        reset = start_call(executor.reset)
        wait_until(lambda: executor._resetting)
        assert first.result(timeout=2).reason == "stopped"
        gate.release.set()
        reset.result(timeout=2)
        capture.reset()
        result = executor.step(capture(observation(12)))
        assert result.tick == 0 and result.action_row[0] == 12
        assert executor._worker is worker and worker.is_alive()
        assert policy.resets == ["flexiv", "flexiv"]


def verify_sync():
    policy = MockPolicy(length=3)
    with RunningPolicy(policy) as server, server.client() as client, executor_for(client, rtc=False) as (executor, capture):
        results = [executor.step(capture(observation(tick))) for tick in range(8)]
        assert [int(result.action_row[0]) for result in results] == list(range(8))
        assert len(policy.requests) == 3
        assert all("rtc_action_prefix" not in req and "rtc_prefix_length" not in req for req in policy.requests)


def verify_text_error():
    policy = MockPolicy()
    policy.failure_at = 0
    with RunningPolicy(policy) as server, server.client() as client, executor_for(client) as (executor, capture):
        try:
            executor.step(capture(observation()))
        except PolicyProtocolError as exc:
            assert "text error" in str(exc)
        else:
            raise AssertionError("text error did not reach the executor")
        wait_until(lambda: "1011" in client.close_reason_summary())
        assert not client.is_open()
        assert executor._active_job is None
        executor._worker.join(timeout=2)
        assert not executor._worker.is_alive()


def verify_idle_disconnect():
    policy = MockPolicy()
    with RunningPolicy(policy) as server, server.client() as client, executor_for(client) as (executor, capture):
        assert executor.step(capture(observation())).action_row[0] == 0
        wait_for_idle(executor)
        assert len(executor._queue) > 1
        server.disconnect()
        wait_until(lambda: not client.is_open())
        try:
            executor.step(capture(observation(1)))
        except PolicyConnectionError as exc:
            assert "1001" in str(exc)
        else:
            raise AssertionError("an RTC cached row was dispatched after peer close")
        assert executor._next_exec_step == 1 and len(policy.requests) == 1


def verify_console_task():
    policy = MockPolicy(policy_name="vla", console=True)
    with RunningPolicy(policy) as server, server.client() as client, executor_for(client) as (executor, capture):
        for tick in range(5):
            assert executor.step(capture(observation(tick))).reason == "waiting_for_task"
            capture.clock.advance(1 / 30)
        policy.task_ready.set()
        assert executor.step(capture(observation(5))).action_row[0] == 5
        assert len(policy.requests) == 6
        for tick, payload in enumerate(policy.requests):
            assert "task" not in payload
            clip = payload["observation.images.head"]
            assert clip.dtype == np.uint8 and clip.shape == (3, 8, 10, 3)
            assert list(clip[:, 0, 0, 0]) == [max(0, tick - 4), max(0, tick - 2), tick]


def verify_dry_run_cli(*, recipe=None, robot_name="flexiv", layout=None):
    layout = layout or _ALL_CANONICAL_LAYOUTS[robot_name]
    policy = MockPolicy(length=8, robot_name=robot_name, layout=layout)
    cli_args = ["--dry-run", "--max-steps", "18", "--num-episodes", "2"]
    if recipe is not None:
        cli_args = ["--recipe", recipe, *cli_args]
    with RunningPolicy(policy) as server:
        assert server.run_cli(*cli_args) == 0
        assert policy.resets == [robot_name, robot_name]
        assert any("rtc_action_prefix" in payload for payload in policy.requests)
        assert not {"lerobot", "flexiv_rt", "draccus", "torch", "transformers", "openpi"} & sys.modules.keys()
        return server.transport
