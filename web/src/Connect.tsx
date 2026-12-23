import React, { useEffect, useState } from "react";
import {
  ArrowRight,
  ArrowUpRight,
  Cable,
  Check,
  CircleAlert,
  CircleDot,
  LoaderCircle,
  Monitor,
  Network,
  Orbit,
  Power,
  Radio,
  Server,
  Unplug,
  Waypoints,
  Zap,
} from "lucide-react";
import "./connect.css";

const options = [
  {
    id: "auto",
    icon: Waypoints,
    name: "自动选择",
    note: "优先 UU，失败时切换到 Tailscale",
  },
  { id: "uu", icon: Zap, name: "UU 远程", note: "使用已开启的本机端口映射" },
  {
    id: "tailscale",
    icon: Network,
    name: "Tailscale",
    note: "通过远程电脑的单机路由连接",
  },
] as const;
type Mode = (typeof options)[number]["id"];
type Link = {
  phase: "idle" | "connecting" | "waiting" | "online";
  mode: Mode;
  channel: "uu" | "tailscale" | null;
  latency: number | null;
  message: string;
  worker: boolean | null;
  attempts: Record<string, string>;
  version: number;
};
const labels = {
  idle: "未连接",
  connecting: "正在连接",
  waiting: "等待重连",
  online: "已连接",
};
const names = { uu: "UU", tailscale: "Tailscale", auto: "自动" };
export const managed = !!document.querySelector('meta[name="dlt-manager"]');

async function link(action: string, body?: unknown, ticket?: string) {
  const response = await fetch("/_link/" + action, {
    method: body === undefined ? "GET" : "POST",
    cache: "no-store",
    headers: {
      "Content-Type": "application/json",
      ...(ticket
        ? { "X-Dlt-Launch": ticket }
        : { Authorization: "Bearer " + (sessionStorage.getItem("lab") || "") }),
    },
    body: JSON.stringify(body),
  });
  if (!response.ok)
    throw new Error(
      response.status === 401
        ? "请重新双击桌面启动器，获取本次访问权限。"
        : "连接中心暂时没有响应。",
    );
  return response.json();
}

export function LinkBadge({ refresh }: { refresh: () => void }) {
  const [state, set] = useState<Link | null>(null);
  const [lost, offline] = useState(false);
  useEffect(() => {
    let active = true,
      previous: number | undefined;
    async function poll() {
      try {
        const next: Link = await link("status");
        if (!active) return;
        set(next);
        offline(false);
        if (next.phase === "online") {
          if (previous !== undefined && previous !== next.version) refresh();
          previous = next.version;
        }
      } catch {
        if (active) offline(true);
      }
    }
    poll();
    const id = setInterval(poll, 4000);
    return () => {
      active = false;
      clearInterval(id);
    };
  }, []);
  const up = state?.phase === "online" && state.channel && !lost;
  return (
    <>
      <button
        className={"routeBadge" + (up ? "" : " lost")}
        title="连接中心 · 切换通信方式"
        onClick={() => location.assign("/connect")}
      >
        <Radio size={15} />
        {up
          ? names[state.channel!] + " · " + state.latency + " ms"
          : lost
            ? "本机已离线"
            : state
              ? labels[state.phase]
              : "连接中心"}
      </button>
      {up ? (
        <span className={state.worker ? "status" : "muted"}>
          {state.worker ? "工作进程在线" : "工作进程离线"}
        </span>
      ) : (
        <span className="muted">工作进程待确认</span>
      )}
    </>
  );
}

export function Connect() {
  const [status, set] = useState<Link | null>(null);
  const [mode, pick] = useState<Mode>("auto");
  const [error, fail] = useState("");
  const [pending, lock] = useState(false);
  const [closed, close] = useState(false);
  const ready = status?.phase === "online";
  const same = status?.mode === mode;
  const connecting = status?.phase === "connecting";
  const live = ready && status?.channel ? names[status.channel] : null;
  useEffect(() => {
    document.title = "连接中心 · 大乐透研究台";
    let active = true,
      timer: number;
    async function start() {
      const ticket = new URLSearchParams(location.hash.slice(1)).get("ticket");
      if (ticket) {
        history.replaceState(null, "", "/connect");
        const { token } = await link("session", {}, ticket);
        sessionStorage.setItem("lab", token);
      }
      let snapshot: Link = await link("status");
      const pref = localStorage.getItem("dlt-mode");
      const selected: Mode =
        pref === "uu" || pref === "tailscale" || pref === "auto"
          ? pref
          : snapshot.mode;
      if (ticket && snapshot.phase === "idle")
        snapshot = await link("connect", { mode: selected });
      if (!active) return;
      pick(snapshot.mode);
      set(snapshot);
      timer = window.setInterval(async () => {
        try {
          const next: Link = await link("status");
          if (active) {
            set((old) => (old && old.version > next.version ? old : next));
            fail("");
          }
        } catch {
          if (active) fail("连接中心已退出，请重新双击启动器。");
        }
      }, 1600);
    }
    start().catch((e) => fail(e.message));
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, []);

  async function update(action: "connect" | "disconnect" | "exit") {
    lock(true);
    try {
      if (action === "exit") close(true);
      const next = await link(action, action === "connect" ? { mode } : {});
      if (action === "connect") localStorage.setItem("dlt-mode", mode);
      set(next);
      fail("");
    } catch (e) {
      close(false);
      fail(e instanceof Error ? e.message : "操作未完成");
    } finally {
      lock(false);
    }
  }

  if (closed)
    return (
      <div className="entry">
        <div className="portal">
          <Orbit />
          <h1>本机连接已关闭</h1>
          <p>可以关闭此标签页。已提交的服务器任务仍会继续执行。</p>
        </div>
      </div>
    );
  return (
    <div className="entry">
      <div className="portal">
        <header>
          <div>
            <Orbit /> 大乐透研究台 <b>V11.1</b>
          </div>
          {status && (
            <button onClick={() => update("exit")} disabled={pending}>
              <Power />
              退出启动器
            </button>
          )}
        </header>
        <div className="portTitle">
          <div>
            <div className="kicker">DLT　/　CONNECTION</div>
            <h1>连接研究服务器</h1>
          </div>
          <div className={ready ? "status" : "amber"}>
            {status ? labels[status.phase] : "连接中心"}
          </div>
        </div>
        <div
          className={
            "flow " + (ready ? "up" : "") + (connecting ? " pulse" : "")
          }
          aria-label="连接路径"
        >
          <div>
            <i>
              <Monitor />
            </i>
            <strong>这台电脑</strong>
            <small>本地浏览器</small>
          </div>
          <em />
          <div>
            <i>
              <Radio />
            </i>
            <strong>{live || names[mode]}</strong>
            <small>
              {live ? status?.latency + " ms 往返" : "远程电脑中转"}
            </small>
          </div>
          <em />
          <div>
            <i>
              <Server />
            </i>
            <strong>Linux 服务器</strong>
            <small>
              {!ready
                ? "等待连接"
                : status.worker
                  ? "工作进程在线"
                  : "工作进程离线"}
            </small>
          </div>
        </div>
        <div className="modeLabel">
          <strong>通信方式</strong>
          <small>连接成功后保持当前通道</small>
        </div>
        <div className="switches">
          {options.map(({ id, name, note, icon: Icon }) => (
            <button
              key={id}
              aria-pressed={mode === id}
              onClick={() => pick(id)}
              className={mode === id ? "chosen" : ""}
            >
              <div>
                <Icon />
                {name}
                {mode === id ? <Check /> : <CircleDot />}
              </div>
              <small>{note}</small>
            </button>
          ))}
        </div>
        <div className="summary" role="status">
          {error ? (
            <span className="amber">
              <CircleAlert />
              {error}
            </span>
          ) : (
            <span>
              <Cable />
              {same
                ? status?.message || "正在验证本地会话…"
                : "选中后点击下方按钮切换，服务器上的任务不受影响。"}
            </span>
          )}
          {Object.entries(status?.attempts || {})
            .filter(([, v]) => !["已连接", "正在连接"].includes(v))
            .map(([k, v]) => (
              <small key={k}>
                {k === "uu" ? "UU" : "Tailscale"} · {v}
              </small>
            ))}
        </div>
        <div className="goRow">
          {status && status.phase !== "idle" && (
            <button disabled={pending} onClick={() => update("disconnect")}>
              <Unplug />
              断开
            </button>
          )}
          <button
            className="primary"
            disabled={pending || !!error || !status || (connecting && same)}
            onClick={() =>
              ready && same ? location.assign("/") : update("connect")
            }
          >
            {ready && same ? (
              <>
                进入研究台
                <ArrowUpRight />
              </>
            ) : connecting && same ? (
              <>
                <LoaderCircle className="spin" />
                连接中
              </>
            ) : (
              <>
                {ready ? "切换通道" : "立即连接"}
                <ArrowRight />
              </>
            )}
          </button>
        </div>
        <div className="entryFoot">
          <span>SSH 加密连接 · 仅限本机访问</span>
          <span>研究模拟 · 无购彩功能</span>
        </div>
      </div>
    </div>
  );
}
