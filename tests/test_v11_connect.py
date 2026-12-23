"""Offline V11.1 launcher tests. No SSH server or real research data required."""

import http.client
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import v11_connect as v

CFG = {
    "user": "research",
    "server": "192.0.2.33",
    "port": 2222,
    "uu_port": 2224,
    "host_digest": "a" * 64,
}


def test_both_channels_pin_same_host_and_loopback():
    for mode, dst, port in [
        ("uu", "127.0.0.1", "2224"),
        ("tailscale", CFG["server"], "2222"),
    ]:
        args = v.ssh_args(CFG, mode, 38881)
        assert args[-2] == dst
        assert args[args.index("-p") + 1] == port
        assert "HostKeyAlias=[192.0.2.33]:2222" in args
        assert "ForwardAgent=no" in args
        assert "StrictHostKeyChecking=yes" in args
        assert "BatchMode=yes" in args
        assert args[args.index("-L") + 1] == "127.0.0.1:38881:127.0.0.1:18511"


@pytest.mark.parametrize(
    "values",
    [
        {"server": "127.0.0.1"},
        {"server": "bad; address"},
        {"host_digest": "invalid"},
        {"user": "-test"},
        {"uu_port": 0},
        {"port": 70000},
    ],
)
def test_invalid_profile(tmp_path, values):
    file = tmp_path / "cfg.json"
    file.write_text(json.dumps({**CFG, **values}))
    with pytest.raises(ValueError):
        v.profile(file)


def test_no_ssh_without_exact_route(monkeypatch):
    monkeypatch.setattr(v, "route_ok", lambda _: False)
    popen = Mock()
    monkeypatch.setattr(v.subprocess, "Popen", popen)
    with pytest.raises(v.Problem, match="单机路由"):
        v.Tunnel(CFG, "tailscale").open(lambda: False)
    popen.assert_not_called()


def test_uu_requires_mapping(monkeypatch):
    dial = Mock(side_effect=ConnectionRefusedError)
    monkeypatch.setattr(v.socket, "create_connection", dial)
    with pytest.raises(v.Problem, match="UU"):
        v.preflight(CFG, "uu")
    dial.assert_called_once_with(("127.0.0.1", 2224), timeout=1.6)


def make_factory(unavailable, attempts):
    class Dummy:
        def __init__(self, config, channel):
            self.mode = channel
            self.latency = 65
            self.worker = True
            self.proc = SimpleNamespace(poll=lambda: None)
            self.closed = False

        def open(self, cancelled):
            attempts.append(self.mode)
            if self.mode in unavailable:
                raise v.Problem("offline")

        def close(self):
            self.closed = True

        def probe(self):
            pass

    return Dummy


@pytest.mark.parametrize(
    "mode,down,expected",
    [
        ("auto", [], ["uu"]),
        ("auto", ["uu"], ["uu", "tailscale"]),
        ("tailscale", ["tailscale"], ["tailscale"]),
        ("uu", ["uu"], ["uu"]),
    ],
)
def test_choice(mode, down, expected):
    attempts = []
    m = v.Manager(CFG, make_factory(down, attempts))
    m.select(mode)
    m.attempt(m.version, mode)
    assert attempts == expected
    assert m.phase == ("waiting" if expected[-1] in down else "online")


def test_automatic_failover_and_exit():
    down, attempts = [], []
    manager = v.Manager(CFG, make_factory(down, attempts))
    manager.select("auto")
    worker = threading.Thread(target=manager.run, daemon=True)

    def wait(mode):
        for i in range(80):
            if manager.status()["channel"] == mode:
                return manager.current
            time.sleep(0.05)
        raise AssertionError("connection not ready")

    worker.start()
    try:
        old = wait("uu")
        down.append("uu")
        old.proc.poll = lambda: 255
        manager.wake.set()
        new = wait("tailscale")
        assert old.closed and new.worker
        manager.select(None)
        wait(None)
        assert new.closed
    finally:
        manager.stopping = True
        manager.wake.set()
        worker.join(4)


def test_requests_are_not_replayed():
    m = v.Manager(CFG)
    m.current = Mock()
    m.phase = "online"
    m.current.request.side_effect = ConnectionResetError
    with pytest.raises(ConnectionResetError):
        m.forward("POST", "/api/job/train", b"{}")
    m.current.request.assert_called_once()


def test_one_time_link_origin_and_authenticated_access(tmp_path, monkeypatch):
    (tmp_path / "index.html").write_text("<head></head>")
    monkeypatch.setattr(v, "DIST", tmp_path)
    m = v.Manager(CFG)
    m.forward = Mock(return_value=(200, b"{}"))
    server = v.LocalServer(m, port=0)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:

        def req(path, headers=None, post=False):
            c = http.client.HTTPConnection(v.HOST, server.server_port, timeout=4)
            try:
                c.request(
                    "POST" if post else "GET",
                    path,
                    b"{}" if post else None,
                    {"Content-Type": "application/json", **(headers or {})},
                )
                r = c.getresponse()
                return r.status, r.read()
            finally:
                c.close()

        assert b"dlt-manager" in req("/connect")[1]
        assert req("/api/state")[0] == 401
        assert req("/_link/status")[0] == 401
        assert (
            req("/_link/connect", {"Origin": "https://outside.invalid"}, True)[0] == 403
        )
        assert req("/", {"Host": "outside.invalid"})[0] == 403
        ticket = server.new_link().split("#ticket=")[1]
        header = {"X-Dlt-Launch": ticket}
        code, body = req("/_link/session", header, True)
        assert code == 200
        assert req("/_link/session", header, True)[0] == 401
        auth = {"Authorization": "Bearer " + json.loads(body)["token"]}
        assert req("/_link/status", auth)[0] == 200
        assert req("/api/state", auth)[0] == 200
        assert req("/api/../index", auth)[0] == 404
        m.forward.assert_called_once()
    finally:
        server.shutdown()
        worker.join(2)
        server.server_close()
