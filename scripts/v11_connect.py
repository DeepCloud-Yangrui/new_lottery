"""V11.1 local-only connection manager. Never retries an application request."""

from __future__ import annotations

import gzip
import http.client
import ipaddress
import json
import mimetypes
import os
from pathlib import Path
import queue
import re
import secrets
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "outputs/local_client/connection.json"
DIST = ROOT / "web/dist"
HOST = "127.0.0.1"
PORT = 18511
ORIGIN = f"http://{HOST}:{PORT}"
MODES = ("auto", "uu", "tailscale")
SYSTEM = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
TITLES = {"tailscale": "Tailscale", "uu": "UU"}


class Problem(Exception):
    """A diagnostic safe to show without exposing server paths or secrets."""


def profile(path=CONFIG):
    cfg = json.loads(path.read_text(encoding="utf-8-sig"))
    ip = ipaddress.IPv4Address(cfg["server"])
    if ip.is_loopback or ip.is_multicast or ip.is_unspecified:
        raise ValueError("服务器地址无效")
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9._-]{0,63}", cfg["user"]):
        raise ValueError("SSH 用户名无效")
    if not re.fullmatch(r"[a-f0-9]{64}", cfg["host_digest"]):
        raise ValueError("缺少已核验的 Linux 主机标识")
    for key in ["port", "uu_port"]:
        cfg[key] = int(cfg[key])
        if not 1 <= cfg[key] <= 65535:
            raise ValueError("端口无效")
    if cfg.get("key") and not Path(cfg["key"]).is_file():
        raise ValueError("指定的 SSH 私钥文件不存在")
    return cfg


def routes(mode):
    if mode not in MODES:
        raise ValueError("无效连接方式")
    return ("uu", "tailscale") if mode == "auto" else (mode,)


def route_ok(cfg):
    ip = str(ipaddress.IPv4Address(cfg["server"]))
    command = (
        "$ErrorActionPreference='Stop';"
        f"$r=Find-NetRoute -RemoteIPAddress '{ip}' | "
        "Where-Object { $_.DestinationPrefix } | Select-Object -First 1;"
        f"if ($r.InterfaceAlias -like 'Tailscale*' -and $r.DestinationPrefix -eq '{ip}/32')"
        "{exit 0};exit 1"
    )
    try:
        result = subprocess.run(
            [
                str(SYSTEM / "WindowsPowerShell/v1.0/powershell.exe"),
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                command,
            ],
            creationflags=HIDDEN,
            capture_output=True,
            timeout=10,
        )
        return result.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def preflight(cfg, mode):
    if mode == "tailscale":
        if not route_ok(cfg):
            raise Problem("未选中 Tailscale 单机路由，请检查两台电脑是否在线。")
    elif mode == "uu":
        try:
            with socket.create_connection((HOST, cfg["uu_port"]), timeout=1.6):
                pass
        except OSError:
            raise Problem("UU 原映射未开启或本地入口不可用。") from None
    else:
        raise Problem("请选择连接方式。")


def ssh_args(cfg, mode, port):
    if mode not in TITLES:
        raise Problem("未知通道")
    server = cfg["server"]
    address, remote = (HOST, cfg["uu_port"]) if mode == "uu" else (server, cfg["port"])
    alias = server if cfg["port"] == 22 else f'[{server}]:{cfg["port"]}'
    args = [
        str(SYSTEM / "OpenSSH/ssh.exe"),
        "-F",
        "none",
        "-4",
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "UpdateHostKeys=no",
        "-o",
        "ForwardAgent=no",
        "-o",
        "HostKeyAlias=" + alias,
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        "ConnectTimeout=12",
        "-o",
        "ServerAliveInterval=10",
        "-o",
        "ServerAliveCountMax=3",
        "-L",
        f"{HOST}:{port}:{HOST}:{PORT}",
        "-p",
        str(remote),
        "-l",
        cfg["user"],
    ]
    if mode == "tailscale":
        args.append("-C")
    if cfg.get("key"):
        args += ["-o", "IdentitiesOnly=yes", "-i", cfg["key"]]
    # A single verified SSH session owns the forward and a private pipe. No keys in argv.
    guard = (
        'test "$(hostname -s | tr "[:upper:]" "[:lower:]" | tr -d "\\n" | '
        'sha256sum | cut -d " " -f1)" = "' + cfg["host_digest"] + '" || exit 51; '
        'k="$HOME/.local/share/dlt-v11/access.key"; test -s "$k" || exit 52; '
        'cat "$k" && printf "\\n" && exec cat >/dev/null'
    )
    return args + [address, guard]


def free_port():
    with socket.socket() as s:
        s.bind((HOST, 0))
        return s.getsockname()[1]


class Tunnel:
    def __init__(self, cfg, mode):
        self.port = free_port()
        self.mode = mode
        self.cfg = cfg
        self.proc = None
        self.auth = ""
        self.latency = None
        self.worker = None

    def close(self):
        self.auth = ""
        proc = self.proc
        if not proc:
            return
        if proc.poll() is None:
            try:
                proc.stdin.close()
                proc.wait(timeout=1.2)
            except (OSError, subprocess.TimeoutExpired):
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=5)
        for f in (proc.stdout, proc.stderr, proc.stdin):
            if f:
                f.close()

    def request(self, method, path, body=None, timeout=18):
        if not self.auth or self.proc.poll() is not None:
            raise Problem("SSH 已断开。")
        connection = http.client.HTTPConnection(HOST, self.port, timeout=timeout)
        try:
            connection.request(
                method,
                path,
                body,
                {
                    "Authorization": "Bearer " + self.auth,
                    "Content-Type": "application/json",
                    "Accept-Encoding": "gzip",
                    "Host": f"{HOST}:{PORT}",
                },
            )
            res = connection.getresponse()
            payload = res.read()
            if res.getheader("Content-Encoding") == "gzip":
                payload = gzip.decompress(payload)
            return res.status, payload
        finally:
            connection.close()

    def open(self, cancelled):
        preflight(self.cfg, self.mode)
        if cancelled():
            raise Problem("已取消")
        self.proc = subprocess.Popen(
            ssh_args(self.cfg, self.mode, self.port),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=HIDDEN,
        )
        result = queue.Queue()

        def read():
            try:
                result.put(self.proc.stdout.readline(160).strip())
            except (OSError, ValueError):
                result.put(b"")

        threading.Thread(target=read, daemon=True).start()
        end = time.monotonic() + 24
        while not cancelled():
            if time.monotonic() > end:
                raise Problem("等待 SSH 响应超时，请检查远程内网和 VPN。")
            try:
                secret = result.get(timeout=0.2)
            except queue.Empty:
                continue
            if not re.fullmatch(rb"[A-Za-z0-9_-]{32,128}", secret):
                code = self.proc.poll()
                if code == 52:
                    raise Problem("服务器尚未初始化研究台密钥。")
                if code == 51:
                    raise Problem("研究主机身份校验未通过。")
                raise Problem("SSH 登录失败，请核对内网、VPN、用户密钥和主机指纹。")
            self.auth = secret.decode("ascii")
            self.probe()
            return
        raise Problem("已取消")

    def probe(self):
        if (
            self.mode == "tailscale"
            and self.latency is not None
            and not route_ok(self.cfg)
        ):
            raise Problem("Tailscale 路由已断开。")
        start = time.monotonic()
        status, data = self.request("GET", "/api/health", timeout=10)
        if status == 404:  # Original V11 servers do not have the small health endpoint.
            status, data = self.request("GET", "/api/state", timeout=22)
        if status != 200:
            raise Problem("研究台未就绪，请核对后端服务和访问密钥。")
        self.latency = round(1000 * (time.monotonic() - start))
        state = json.loads(data)
        if state["cutoff"] != "2026-10-31" or state["synthetic"]:
            raise Problem("未连接到正式研究环境。")
        self.worker = bool(state["worker"])


class Manager:
    def __init__(self, cfg, factory=Tunnel):
        self.cfg = cfg
        self.factory = factory
        self.lock = threading.RLock()
        self.wake = threading.Event()
        self.stopping = False
        self.mode = cfg.get("mode", "auto")
        if self.mode not in MODES:
            self.mode = "auto"
        self.version = 0
        self.current = None
        self.phase = "idle"
        self.desired = False
        self.attempts = {}
        self.wait = 0
        self.message = "选择连接方式，或使用自动模式。"

    def status(self):
        with self.lock:
            t = self.current
            return dict(
                phase=self.phase,
                mode=self.mode,
                channel=t.mode if t else None,
                latency=t.latency if t else None,
                worker=t.worker if t else None,
                message=self.message,
                attempts=dict(self.attempts),
                version=self.version,
            )

    def select(self, mode):
        with self.lock:
            if mode is not None and mode not in MODES:
                raise ValueError
            self.version += 1
            self.desired = bool(mode)
            if mode:
                self.mode = mode
            self.phase = "connecting" if mode else "idle"
            self.message = (
                "正在检查通道…" if mode else "已断开。服务器上已提交的任务会继续执行。"
            )
            self.attempts = {}
            self.wait = 0
            self.wake.set()

    def cancel(self, version):
        return self.stopping or self.version != version

    def attempt(self, version, mode):
        for name in routes(mode):
            with self.lock:
                if self.cancel(version):
                    return
                self.phase = "connecting"
                self.message = "正在通过 " + TITLES[name] + " 连接研究服务器…"
                self.attempts[name] = "正在连接"
            candidate = self.factory(self.cfg, name)
            try:
                candidate.open(lambda: self.cancel(version))
            except (
                Problem,
                OSError,
                ValueError,
                KeyError,
                http.client.HTTPException,
            ) as e:
                candidate.close()
                with self.lock:
                    if not self.cancel(version):
                        self.attempts[name] = (
                            str(e)
                            if isinstance(e, Problem)
                            else "未收到有效的 V11 服务响应。"
                        )
                continue
            with self.lock:
                if self.cancel(version):
                    candidate.close()
                    return
                self.current = candidate
                self.phase = "online"
                self.wait = 0
                self.message = "已通过 " + TITLES[name] + " 接入研究台。"
                self.attempts[name] = "已连接"
                return
        with self.lock:
            if not self.cancel(version):
                self.wait = min(60, 2 * self.wait or 8)
                self.phase = "waiting"
                self.message = f"通道暂不可用，{self.wait} 秒后重试。"

    def run(self):
        active = -1
        due = 0
        try:
            while not self.stopping:
                self.wake.wait(timeout=1)
                self.wake.clear()
                with self.lock:
                    v, mode, enabled = self.version, self.mode, self.desired
                    old = None
                    if active != v:
                        old, self.current = self.current, None
                        active = v
                        due = 0
                if old:
                    old.close()
                if not enabled:
                    continue
                t = self.current
                if not t:
                    if time.monotonic() >= due:
                        self.attempt(v, mode)
                        due = time.monotonic() + (12 if self.current else self.wait)
                    continue
                try:
                    if t.proc.poll() is not None:
                        raise Problem("SSH 已断开")
                    if time.monotonic() >= due:
                        t.probe()
                        due = time.monotonic() + 15
                except (Problem, OSError, ValueError, http.client.HTTPException):
                    with self.lock:
                        self.current = None
                        if not self.cancel(v):
                            self.message = "连接中断，正在重连。已发送的操作不会重发。"
                            self.phase = "connecting"
                            self.version += 1
                            self.attempts = {}
                    t.close()
                    self.wake.set()
        finally:
            if self.current:
                self.current.close()
                self.current = None

    def forward(self, method, path, body):
        with self.lock:
            t = self.current if self.phase == "online" else None
        if not t:
            raise Problem("尚未连接，请返回连接中心。")
        # Exactly one upstream invocation even when the channel drops mid-request.
        code, payload = t.request(method, path, body)
        if path == "/api/state" and code == 200:
            t.worker = bool(json.loads(payload)["worker"])
        return code, payload


def open_tab(url):
    if os.name == "nt":
        os.startfile(url)
    else:
        webbrowser.open(url)


class LocalServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def __init__(self, manager, host=HOST, port=PORT):
        super().__init__((host, port), Handler)
        self.manager = manager
        self.origin = "http://" + HOST + ":" + str(self.server_port)
        self.ticket = None
        self.token = secrets.token_urlsafe(32)
        self.recent = time.monotonic()

    def new_link(self):
        with self.manager.lock:
            self.ticket = secrets.token_urlsafe(32)
            self.deadline = time.monotonic() + 60
            return self.origin + "/connect#ticket=" + self.ticket

    def service_actions(self):
        if time.monotonic() - self.recent > 3600 and not self.manager.stopping:
            self.manager.stopping = True
            threading.Thread(target=self.shutdown, daemon=True).start()


class Handler(BaseHTTPRequestHandler):
    server: LocalServer

    def log_message(self, *args):
        pass

    def setup(self):
        self.request.settimeout(30)
        super().setup()

    def respond(self, code, value, kind="application/json"):
        data = (
            value
            if isinstance(value, bytes)
            else json.dumps(value, ensure_ascii=False).encode()
        )
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; object-src 'none'; frame-ancestors 'none'; base-uri 'none'",
        )
        self.end_headers()
        self.wfile.write(data)

    def handle_one_request(self):
        try:
            super().handle_one_request()
        except (ConnectionError, TimeoutError):
            self.close_connection = True

    def do_GET(self):
        self.dispatch()

    def do_POST(self):
        self.dispatch()

    def dispatch(self):
        s = self.server
        m = s.manager
        post = self.command == "POST"
        origin = self.headers.get("Origin")
        if (
            self.headers.get("Host") != s.origin[7:]
            or origin not in (None, s.origin)
            or self.headers.get("Sec-Fetch-Site") not in (None, "none", "same-origin")
        ):
            return self.respond(403, {})
        path = self.path
        if not post:
            route = urlsplit(path).path
            file = None
            if route in ("/", "/connect"):
                file = DIST / "index.html"
            elif re.fullmatch(r"/assets/[A-Za-z0-9_.-]+\.(js|css|svg|woff2)", route):
                file = DIST / route[1:]
            if file and file.is_file():
                mime = {
                    ".js": "text/javascript",
                    ".css": "text/css",
                    ".html": "text/html; charset=utf-8",
                }
                data = file.read_bytes()
                if file.suffix == ".html":
                    data = data.replace(
                        b"<head>", b'<head><meta name="dlt-manager" content="1">', 1
                    )
                return self.respond(
                    200,
                    data,
                    mime.get(
                        file.suffix,
                        mimetypes.guess_type(file.name)[0]
                        or "application/octet-stream",
                    ),
                )
        if (
            post
            and path == "/_link/open"
            and origin is None
            and self.headers.get("X-Dlt-Launcher") == "1"
        ):
            # Reopen in the owner's default browser, never return an authentication link to the caller.
            open_tab(s.new_link())
            return self.respond(200, {"opened": True})
        length = self.headers.get("Content-Length", "0")
        if (
            self.headers.get("Transfer-Encoding")
            or not length.isdigit()
            or len(length) > 7
            or int(length) > 1048576
        ):
            return self.respond(413, {})
        if post and self.headers.get_content_type() != "application/json":
            return self.respond(415, {})
        data = self.rfile.read(int(length)) if post else None
        if post and path == "/_link/session":
            with m.lock:
                supplied = self.headers.get("X-Dlt-Launch", "").encode()
                if (
                    not s.ticket
                    or time.monotonic() > s.deadline
                    or not secrets.compare_digest(supplied, s.ticket.encode())
                ):
                    return self.respond(
                        401, {"detail": "启动链接已失效，请重新双击启动器。"}
                    )
                s.ticket = None
                s.recent = time.monotonic()
                return self.respond(200, {"token": s.token})
        if not secrets.compare_digest(
            self.headers.get("Authorization", "").encode(),
            ("Bearer " + s.token).encode(),
        ):
            return self.respond(401, {"detail": "本机会话已过期，请重新双击启动器。"})
        s.recent = time.monotonic()
        if not post and path == "/_link/status":
            return self.respond(200, m.status())
        if post and path in ("/_link/connect", "/_link/disconnect", "/_link/exit"):
            if path == "/_link/connect":
                try:
                    mode = json.loads(data)["mode"]
                    if mode not in MODES:
                        raise ValueError
                except (KeyError, ValueError, TypeError):
                    return self.respond(400, {})
                m.select(mode)
            else:
                m.select(None)
            self.respond(200, m.status())
            if path == "/_link/exit":
                threading.Thread(target=s.shutdown, daemon=True).start()
            return
        if not re.fullmatch(r"/api/[a-zA-Z0-9_/-]+(?:\?[a-zA-Z0-9_%&=.+-]*)?", path):
            return self.respond(404, {})
        try:
            code, result = m.forward(self.command, path, data)
        except (OSError, Problem, ValueError, http.client.HTTPException):
            return self.respond(
                503,
                {
                    "detail": (
                        "连接中断，提交结果未知。重连后请先查看任务记录，请勿重复提交。"
                        if post
                        else "研究服务暂时不可用，请检查连接中心。"
                    )
                },
            )
        self.respond(code, result)


def serve(server, launch=True):
    manager = server.manager
    worker = threading.Thread(target=manager.run, daemon=True)
    worker.start()
    try:
        if launch:
            open_tab(server.new_link())
        server.serve_forever()
    finally:
        server.server_close()
        manager.stopping = True
        manager.wake.set()
        worker.join(18)


def main():
    if not (DIST / "index.html").is_file():
        raise Problem("缺少网页文件，请先在 web 目录运行 npm run build。")
    if not CONFIG.is_file():
        raise Problem("缺少本地连接配置。请参考 V11 使用说明初始化连接信息。")
    manager = Manager(profile())
    try:
        server = LocalServer(manager)
    except OSError:
        conn = http.client.HTTPConnection(HOST, PORT, timeout=4)
        try:
            conn.request("POST", "/_link/open", headers={"X-Dlt-Launcher": "1"})
            response = conn.getresponse()
            if response.status == 200 and json.loads(response.read()).get("opened"):
                return
        except (OSError, ValueError, http.client.HTTPException):
            pass
        finally:
            conn.close()
        raise Problem("本机 18511 已被其他进程占用。请检查已有 SSH 隧道。") from None
    serve(server)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        if sys.platform != "win32":
            raise
        import ctypes

        msg = (
            str(exc)
            if isinstance(exc, Problem)
            else "连接中心启动失败，请核对配置、端口和 Python 环境。"
        )
        ctypes.windll.user32.MessageBoxW(0, msg, "大乐透研究台", 0x10)
        sys.exit(1)
