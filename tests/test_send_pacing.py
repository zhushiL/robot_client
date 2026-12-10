import socket
import struct
import sys
from types import SimpleNamespace

import pytest

from robot_client import ws_client
from robot_client.ws_client import PolicyConnectionError, PolicyWebsocketClient, _configure_send_pacing, _pacing_rate_bytes


@pytest.mark.skipif(sys.platform != 'linux', reason='Linux TCP pacing')
def test_real_tcp_socket_uses_byte_rate():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        _configure_send_pacing(sock, _pacing_rate_bytes(48))
        actual = struct.unpack('=Q', sock.getsockopt(socket.SOL_SOCKET, 47, 8))[0]
        assert actual == 48 * 1024**2


def test_pacing_failure_closes_websocket(monkeypatch):
    monkeypatch.setattr(ws_client.sys, 'platform', 'linux')
    closed = []
    def fail(*args):
        raise OSError('pacing unavailable')
    conn = SimpleNamespace(socket=SimpleNamespace(family=socket.AF_INET, setsockopt=fail), close=lambda: closed.append(True))
    monkeypatch.setattr(ws_client, 'connect', lambda *args, **kwargs: conn)
    with pytest.raises(PolicyConnectionError, match='TCP send pacing'):
        PolicyWebsocketClient()
    assert closed == [True]


@pytest.mark.parametrize('rate', [0, -1, float('nan'), float('inf'), 2**64])
def test_invalid_pacing_rejected_before_connection(monkeypatch, rate):
    def unexpected(*args, **kwargs):
        pytest.fail('invalid bandwidth must not open a connection')
    monkeypatch.setattr(ws_client, 'connect', unexpected)
    with pytest.raises(ValueError, match='send_bandwidth_mib'):
        PolicyWebsocketClient(send_bandwidth_mib=rate)


def test_memory_transport_does_not_require_socket_options():
    _configure_send_pacing(SimpleNamespace(), _pacing_rate_bytes(48))
