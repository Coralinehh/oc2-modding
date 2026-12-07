"""pytest 公共辅助：自动探测本地 127.0.0.1 回环 TCP 能力，避免受限沙箱环境卡死。"""

from __future__ import annotations

import functools
import socket

import pytest


@functools.lru_cache(maxsize=1)
def loopback_tcp_available() -> bool:
    """探测当前进程能否完成一次完整的 127.0.0.1 TCP 建连与收发。"""
    srv: socket.socket | None = None
    cli: socket.socket | None = None
    peer: socket.socket | None = None
    try:
        srv = socket.create_server(("127.0.0.1", 0))
        srv.settimeout(1.0)
        port = srv.getsockname()[1]
        cli = socket.create_connection(("127.0.0.1", port), timeout=1.0)
        peer, _ = srv.accept()
        return True
    except OSError:
        return False
    finally:
        for sock in (peer, cli, srv):
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass


def require_loopback_tcp() -> None:
    """在禁止本地回环 TCP 的环境中跳过依赖 FakeGame / socket 的集成用例。"""
    if not loopback_tcp_available():
        pytest.skip("当前环境禁止 127.0.0.1 回环 TCP，跳过 socket 集成测试")
