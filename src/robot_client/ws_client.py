"""Synchronous policy WebSocket transport."""

from websockets.exceptions import WebSocketException
from websockets.protocol import State
from websockets.sync.client import connect

from .msgpack_numpy import Packer, unpackb


class PolicyClientError(RuntimeError):
    pass


class PolicyProtocolError(PolicyClientError):
    pass


class PolicyConnectionError(PolicyClientError):
    pass


class PolicyWebsocketClient:
    def __init__(
        self, host="127.0.0.1", port=8006, api_key=None, *, recv_timeout=10.0,
        max_size=64 * 1024 * 1024, ping_interval=20.0, ping_timeout=20.0,
    ):
        host = f"[{host}]" if ":" in host and not host.startswith("[") else host
        self._uri = f"ws://{host}:{port}"
        self._recv_timeout = recv_timeout
        self._packer = Packer()
        self._closed = False
        headers = {"Authorization": f"Api-Key {api_key}"} if api_key else None
        try:
            self._ws = connect(
                self._uri, compression=None, max_size=max_size, additional_headers=headers,
                ping_interval=ping_interval, ping_timeout=ping_timeout,
            )
        except (WebSocketException, OSError, TimeoutError) as exc:
            raise PolicyConnectionError(f"Could not connect to {self._uri}: {exc}") from exc
        try:
            self.metadata = self._receive("metadata")
        except BaseException:
            self.close()
            raise

    def is_open(self) -> bool:
        return self._ws.state is State.OPEN

    def close_reason_summary(self) -> str:
        return f"close code {self._ws.close_code}, reason {self._ws.close_reason or '(none)'}"

    def _receive(self, kind: str) -> dict:
        try:
            frame = self._ws.recv(timeout=self._recv_timeout)
        except (WebSocketException, OSError, TimeoutError) as exc:
            raise PolicyConnectionError(f"Could not receive policy {kind}: {exc}") from exc
        if isinstance(frame, str):
            raise PolicyProtocolError(f"Policy server sent a text error for {kind}: {frame}")
        try:
            decoded = unpackb(frame)
        except Exception as exc:
            raise PolicyProtocolError(f"Invalid msgpack policy {kind}: {exc}") from exc
        if not isinstance(decoded, dict):
            raise PolicyProtocolError(f"Expected a dictionary in policy {kind}.")
        return decoded

    def infer(self, payload) -> dict:
        try:
            data = self._packer.pack(payload)
        except Exception as exc:
            raise PolicyProtocolError(f"Could not pack policy request: {exc}") from exc
        try:
            self._ws.send(data)
        except (WebSocketException, OSError, TimeoutError) as exc:
            raise PolicyConnectionError(f"Could not send policy request: {exc}") from exc
        return self._receive("response")

    def reset(self, robo_name) -> None:
        response = self.infer({"reset": True, "robo_name": robo_name})
        if not isinstance(response, dict) or "action" not in response or response["action"] is not None:
            raise PolicyProtocolError("Policy reset response must contain action=None.")

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._ws.close()
