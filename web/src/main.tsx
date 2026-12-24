import React, { useEffect, useState, useRef, lazy, Suspense } from "react";
import { createRoot } from "react-dom/client";
import {
  Orbit,
  LayoutDashboard,
  Database,
  CalendarRange,
  SlidersHorizontal,
  ChartNoAxesCombined,
  LockKeyhole,
  ArrowRight,
  RotateCw,
  X,
  ShieldCheck,
  Activity,
  Clock3,
  ChevronLeft,
  ChevronRight,
  Cpu,
} from "lucide-react";
import { preview, dependent, includesDate } from "./control.mjs";
import "./style.css";
import { Connect, LinkBadge, managed } from "./Connect";

const Plot = lazy(() => import("./plot"));
type Draw = {
  issue: number;
  day: string;
  balls?: number[];
  events: string[];
  batch: number;
};
type Params = {
  c: number;
  iterations: number;
  tol: number;
  window: number;
  factors: number[];
  interactions: number[];
};
type Version = {
  id: string;
  parent: string;
  extra: number[];
  stamp: string;
  end: number;
  day: string;
  active: boolean;
  count: number;
  params: Params;
  metrics: any;
  signature: string;
  missing: number;
  commit: string;
  sha: string;
  scored: number;
  job: number;
};
type State = {
  synthetic: boolean;
  draws: Draw[];
  versions: Version[];
  jobs: any[];
  cutoff: string;
  defaults: Params;
  ids: number[];
  names: string[];
  pairs: number[][];
  prediction: any;
  simulation: any;
  sync: any;
  success: string;
  pending: number[];
  worker: boolean;
};
type Props = {
  s: State;
  go: (n: number) => void;
  act: (url: string, body?: any) => Promise<any>;
};
const pages = ["研究概览", "数据同步", "开奖历史", "重新训练", "版本与评估"];
const icons = [
  LayoutDashboard,
  Database,
  CalendarRange,
  SlidersHorizontal,
  ChartNoAxesCombined,
];
const jobs = {
  sync: "同步数据",
  train: "模型训练",
  predict: "严格核验",
  simulate: "研究模拟",
  score: "预留期评估",
};
const pad = (n: number) => String(n).padStart(2, "0");
const issue = (n: number) => String(n).padStart(5, "0");
const fmt = (v: number, p = 2) =>
  v == null
    ? "—"
    : v.toLocaleString("zh-CN", {
        minimumFractionDigits: p,
        maximumFractionDigits: p,
      });
const time = (v: string) => (v ? v.slice(0, 19).replace("T", " ") : "尚无记录");
const toggle = (a: number[], v: number) =>
  a.includes(v) ? a.filter((x) => x !== v) : [...a, v];
const busy = (s: State) =>
  ["queued", "running", "cancel"].includes(s.jobs[0]?.state);
const reserved = (s: State) =>
  s.draws.filter((d) => d.day > s.cutoff).reverse();
const ready = (s: State) =>
  s.draws.some((d) => d.day === s.cutoff) && !s.pending.length;
const label = (v: Version) => v.id + (v.active ? " · 当前" : "");
const btn = (msg: string, fn: () => void, disabled = false) => (
  <button className="primary" disabled={disabled} onClick={fn}>
    {msg}
    <ArrowRight size={17} />
  </button>
);
const fragment = new URLSearchParams(location.hash.slice(1)).get("key");
if (fragment) {
  sessionStorage.setItem("lab", fragment);
  history.replaceState(null, "", location.pathname);
}
async function api(url: string, body?: any) {
  const r = await fetch("/api/" + url, {
    method: body === undefined ? "GET" : "POST",
    headers: {
      Authorization: "Bearer " + (sessionStorage.getItem("lab") || ""),
      "Content-Type": "application/json",
    },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (r.status === 401) {
    sessionStorage.removeItem("lab");
    throw Error("访问密钥无效，请重新连接");
  }
  const data = await r.json();
  if (!r.ok)
    throw Error(typeof data.detail === "string" ? data.detail : "请检查输入");
  return data;
}
function Balls({ balls }: { balls?: number[] }) {
  return balls ? (
    <div className="balls">
      {balls.map((n, i) => (
        <b key={i} className={i < 5 ? "" : "back"}>
          {pad(n)}
        </b>
      ))}
    </div>
  ) : (
    <span className="muted">
      <LockKeyhole size={14} /> 预留期 · 点击查看
    </span>
  );
}
function Modal({ title, close, children }) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    ref.current?.showModal();
  }, []);
  return (
    <dialog ref={ref} onCancel={close}>
      <div className="spread">
        <h2>{title}</h2>
        <button aria-label="关闭" onClick={close}>
          <X size={18} />
        </button>
      </div>
      {children}
    </dialog>
  );
}
function Stat({ name, value, hint }: { name: string; value: any; hint: any }) {
  return (
    <section className="stat">
      <small>{name}</small>
      <strong>{value}</strong>
      <span>{hint}</span>
    </section>
  );
}
function Home({ s, go, act }: Props) {
  const [simulate, setSimulate] = useState(!s.prediction);
  const v = s.versions.find((v) => v.active),
    p = simulate ? s.simulation : s.prediction,
    recent = s.draws[0],
    n = reserved(s).length;
  const [index, setIndex] = useState<number | null>(null);
  const k = p ? (index ?? p.top[0] - 1) : 0;
  return (
    <>
      <article className="hero">
        <div className="eyebrow">DLT　 /　 RESEARCH LAB　　11.1</div>
        <h1>前区多因子研究台</h1>
        <p>查看开奖历史，验证概率模型。每个实验都有独立的数据边界。</p>
        <div className="flex">
          {btn(
            !recent ? "同步最新数据" : !v ? "准备首次训练" : "进入训练设置",
            () => go(recent ? 3 : 1),
          )}
          <button onClick={() => go(2)}>查看开奖历史</button>
        </div>
        <div className="orbits">
          {[0, 1, 2].map((i) => (
            <i key={i} />
          ))}
          <b>35</b>
          <small>FRONT</small>
        </div>
      </article>
      <div className="stats">
        <Stat
          name="最新开奖"
          value={recent ? issue(recent.issue) + " 期" : "—"}
          hint={recent?.day || "等待首次同步"}
        />
        <Stat
          name="基础历史"
          value={(s.draws.length - n).toLocaleString() + " 期"}
          hint={"截至 " + s.cutoff}
        />
        <Stat name="原始预留" value={n + " 期"} hint="11 月起默认不加入训练" />
        <Stat
          name="当前模型"
          value={v?.id || "未训练"}
          hint={v ? "训练至 " + v.day : "基础版本 B0"}
        />
      </div>
      <section>
        <div className="spread">
          <h2>
            <Activity />
            下一期概率
          </h2>
          <div className="forecast-modes" role="group" aria-label="预测模式">
            {[true, false].map((mode) => (
              <button
                key={String(mode)}
                aria-pressed={simulate === mode}
                onClick={() => {
                  setSimulate(mode);
                  setIndex(null);
                }}
              >
                {mode ? "研究模拟" : "严格核验"}
              </button>
            ))}
          </div>
        </div>
        <div className="spread forecast-action">
          <div>
            <strong>
              {recent ? `输入截至 ${recent.issue} 期 · ${recent.day}` : "请先同步数据"}
              {v && `　模型 ${v.id}`}
            </strong>
            <p>
              {simulate
                ? "仅模拟下一次开奖，不核验在售期号和停售时间，不计入正式前瞻。"
                : "仅在官方在售期号和停售时间核验通过后保存预测。"}
            </p>
            <small>
              {s.pending.length
                ? "历史数据有待复核的修订，暂时无法计算。"
                : `使用已同步的开奖历史（含 ${n} 期预留数据），记录输入用途，不训练、不评分。`}
            </small>
          </div>
          {simulate ? (
            <button
              className="primary"
              disabled={!v || busy(s) || !ready(s) || !!p}
              onClick={() => act("job/simulate", { version: v?.id, through: recent.issue })}
            >
              {p ? "当前模拟已保存" : "生成模拟结果"}
            </button>
          ) : (
            <button
              disabled={!v || busy(s) || !ready(s)}
              onClick={() => act("job/predict", { version: v?.id })}
            >
              核验并生成预测
            </button>
          )}
        </div>
        <p>前区单号边际概率　·　均匀参考 14.29%　·　合计 5</p>
        {p ? (
          <>
            <div className="spread">
              <strong>
                {simulate ? "研究模拟 · 未核验期号" : `第 ${p.issue} 期`} · {p.version}
              </strong>
              <small>
                输入截至 {p.through} 期　{time(p.stamp)}
              </small>
            </div>
            <Plot
              labels={p.p.map((_, i) => pad(i + 1))}
              values={p.p.map((n) => +(100 * n).toFixed(3))}
              baseline={100 / 7}
              onPoint={setIndex}
            />
            <div className="flex">
              概率前五{" "}
              {p.top.map((n) => (
                <button key={n} onClick={() => setIndex(n - 1)}>
                  {pad(n)} · {fmt(100 * p.p[n - 1])}%
                </button>
              ))}
            </div>
            <h3>
              {pad(k + 1)} 号 · 与均匀参考差 {fmt(100 * (p.p[k] - 1 / 7), 3)}{" "}
              个百分点
            </h3>
            <small>主要因子贡献（校正前的对数几率分值）</small>
            <div className="chips">
              {p.contributions[k]
                .map((x, i) => ({ x, i }))
                .sort((a, b) => Math.abs(b.x) - Math.abs(a.x))
                .slice(0, 4)
                .map((t) => (
                  <span key={t.i}>
                    {p.names[t.i]}　{fmt(t.x, 4)}
                  </span>
                ))}
            </div>
          </>
        ) : (
          <div className="empty">
            <Orbit size={38} />
            <h3>{!v ? "等待首个模型" : simulate ? "尚未生成模拟结果" : "尚未生成当前期预测"}</h3>
            {simulate
              ? "生成后可查看 35 个前区号码的概率、排名前五的号码和因子贡献。"
              : "未查到在售期时，可手动切换到研究模拟。"}
          </div>
        )}
      </section>
      <section>
        <div className="spread">
          <h2>近期开奖记录</h2>
          <button onClick={() => go(2)}>全部记录</button>
        </div>
        {s.draws.slice(0, 4).map((r) => (
          <div key={r.issue} className="spread row">
            <span>
              {r.issue} 期　{r.day}
            </span>
            {r.balls ? (
              <Balls balls={r.balls} />
            ) : (
              <button onClick={() => go(2)}>预留期 · 在历史页查看</button>
            )}
          </div>
        ))}
      </section>
    </>
  );
}
function Sync({ s, act }: Props) {
  const t = s.sync;
  return (
    <>
      <header>
        <h1>数据同步</h1>
        <p>从中国体彩网获取大乐透官方记录。核对无误后一次性写入数据库。</p>
      </header>
      <section className="hero">
        <div className="eyebrow">OFFICIAL DATA　 /　 85</div>
        <h2>上次成功同步　{time(s.success)}</h2>
        <p>最近记录自动复核。全量复核会重新下载所有分页。</p>
        <div className="flex">
          {btn(
            busy(s) ? "任务进行中" : "同步最新数据",
            () => act("job/sync", {}),
            busy(s),
          )}
          <button
            disabled={busy(s)}
            onClick={() => act("job/sync", { full: true })}
          >
            <RotateCw />
            全量复核
          </button>
        </div>
      </section>
      <div className="stats">
        {["新增期次", "重复记录", "新增预留", "待复核"].map((name, i) => (
          <Stat
            key={i}
            name={name}
            value={
              [t.added, t.repeated, t.reserved, s.pending.length][i] ?? "—"
            }
            hint={i === 3 ? "累计冲突" : "最近一次批次"}
          />
        ))}
      </div>
      <section>
        <h2>
          <ShieldCheck />
          训练集保护
        </h2>
        <p>
          同步不触发训练或评估。2026 年 11 月起的记录默认隐藏号码，B0
          原版保持不变。
        </p>
        <p>
          {s.pending.length
            ? "待人工核对日期或号码的期次　" + s.pending.join("、")
            : ready(s)
              ? "已包含 10 月 31 日开奖。首训将再次核对连续性。"
              : "尚缺十月底完整数据，首训锁定。"}
        </p>
        <small>最近批次 {t.batch || "—"}　原始响应 SHA-256</small>
        <code>{t.digest || "—"}</code>
      </section>
      <section>
        <h2>
          <Clock3 />
          近期任务
        </h2>
        {s.jobs.map((j) => (
          <div className="row spread" key={j.id}>
            <small>
              {time(j.stamp)} · {jobs[j.kind]}
            </small>
            <span>{j.progress}</span>
          </div>
        ))}
      </section>
    </>
  );
}
function HistoryView({ s, act }: Props) {
  const [q, setQ] = useState(""),
    [start, setStart] = useState(""),
    [end, setEnd] = useState(""),
    [page, setPage] = useState(0);
  const [detail, setDetail] = useState<any>(null),
    [calendar, setCalendar] = useState(false);
  const [month, setMonth] = useState(s.draws[0]?.day.slice(0, 7) || "2026-10");
  const list = s.draws.filter((r) => includesDate(r, q.trim(), start, end));
  const num = new Date(
    Number(month.slice(0, 4)),
    Number(month.slice(5)),
    0,
  ).getDate();
  const offset = (new Date(month + "-01T12:00").getDay() + 6) % 7;
  async function open(r: Draw) {
    setDetail(await act("draw/" + r.issue, {}));
  }
  return (
    <>
      <header className="spread">
        <h1>开奖历史</h1>
        <button onClick={() => setCalendar(!calendar)}>
          <CalendarRange />
          {calendar ? "切换列表" : "按日历查看"}
        </button>
      </header>
      <section>
        <div className="flex filters" onChange={() => setPage(0)}>
          <input
            placeholder="期号或日期"
            value={q}
            onChange={(e) => setQ(e.target.value)}
          />
          {calendar ? (
            <input
              type="month"
              value={month}
              onChange={(e) => setMonth(e.target.value || month)}
            />
          ) : (
            <>
              <input
                type="date"
                aria-label="从"
                value={start}
                onChange={(e) => setStart(e.target.value)}
              />{" "}
              至
              <input
                type="date"
                aria-label="到"
                value={end}
                onChange={(e) => setEnd(e.target.value)}
              />
            </>
          )}
          <button
            onClick={() => {
              setQ("");
              setStart("");
              setEnd("");
              setPage(0);
            }}
          >
            重置
          </button>
        </div>
        <p>打开预留期会记录已查看状态。仅查看不会把它加入训练。</p>
        {calendar ? (
          <div className="calendar">
            {[..."一二三四五六日"].map((d) => (
              <small key={d}>{d}</small>
            ))}
            {Array.from({ length: offset + num }, (_, i) => {
              const d = i - offset + 1,
                r = list.find((r) => r.day === month + "-" + pad(d));
              return d < 1 ? (
                <span key={i} />
              ) : (
                <button key={i} disabled={!r} onClick={() => r && open(r)}>
                  {d}
                  <small>{r ? issue(r.issue) : ""}</small>
                </button>
              );
            })}
          </div>
        ) : (
          <>
            {list.slice(page * 15, page * 15 + 15).map((r) => (
              <button className="draw" key={r.issue} onClick={() => open(r)}>
                <b>{issue(r.issue)} 期</b>
                <small>
                  {r.day}　周{"日一二三四五六"[new Date(r.day).getUTCDay()]}
                </small>
                <Balls balls={r.balls} />
                <small>
                  {r.events.join(" · ") || (!r.balls ? "预留" : "基础历史")}
                </small>
                <ChevronRight />
              </button>
            ))}
            <div className="spread">
              <small>共 {list.length} 期</small>
              <div className="flex">
                <button disabled={!page} onClick={() => setPage(page - 1)}>
                  <ChevronLeft />
                </button>
                {page + 1} / {Math.ceil(list.length / 15) || 1}
                <button
                  disabled={(page + 1) * 15 >= list.length}
                  onClick={() => setPage(page + 1)}
                >
                  <ChevronRight />
                </button>
              </div>
            </div>
          </>
        )}
      </section>
      {detail && (
        <Modal
          title={"第 " + issue(detail.issue) + " 期"}
          close={() => setDetail(null)}
        >
          <p>
            {detail.day}　周{"日一二三四五六"[new Date(detail.day).getUTCDay()]}
            　·　中国体育彩票
          </p>
          <Balls balls={detail.balls} />
          <p>获取时间　{time(detail.stamp)}</p>
          <small>
            {detail.revisions.length
              ? "修订待核批次 " + detail.revisions.join("、")
              : "无待核修订"}
          </small>
          <code>{detail.source}</code>
          <code>SHA-256　{detail.digest}</code>
        </Modal>
      )}
    </>
  );
}
function Training({ s, go, act }: Props) {
  const [parent, setParent] = useState(
    s.versions.find((v) => v.active)?.id || "",
  );
  const base = s.versions.find((v) => v.id === parent);
  const [extra, setExtra] = useState<number[]>(base?.extra || []),
    [p, setP] = useState<Params>(base?.params || s.defaults);
  const [advanced, setAdvanced] = useState(false),
    [confirm, setConfirm] = useState(false);
  const r = reserved(s),
    { holes, remaining, affected } = preview(r, extra);
  const update = (a: Partial<Params>) => setP({ ...p, ...a });
  const select = (v: Version) => {
    setParent(v.id);
    setP(v.params);
    setExtra(v.extra);
  };
  const valid =
    !!p.factors.length &&
    p.c >= 0.01 &&
    p.c <= 10 &&
    p.iterations >= 100 &&
    p.iterations <= 2000 &&
    Number.isInteger(p.iterations) &&
    p.tol >= 0.000001 &&
    p.tol <= 0.001;
  const disabled =
    busy(s) || !ready(s) || !valid || (!base && !!s.versions.length);
  const inputs = (
    <>
      <div className="spread">
        <label htmlFor="c">正则化参数 C</label>
        <input
          type="number"
          id="c"
          min=".01"
          max="10"
          step=".01"
          value={p.c || ""}
          onChange={(e) => update({ c: +e.target.value })}
        />
      </div>
      <input
        aria-label="正则强度"
        type="range"
        min="-2"
        max="1"
        step=".01"
        value={Math.log10(p.c || 0.01)}
        onChange={(e) => update({ c: +(10 ** +e.target.value).toFixed(4) })}
      />
      <small>0.01 到 10，越小越限制极端权重。</small>
      <div className="spread">
        <label htmlFor="iterations">最大迭代次数</label>
        <input
          id="iterations"
          type="number"
          value={p.iterations || ""}
          min={100}
          max={2000}
          step={100}
          onChange={(e) => update({ iterations: +e.target.value })}
        />
      </div>
      <label className="spread">
        启用因子交互
        <input
          className="switch"
          type="checkbox"
          checked={!!p.interactions.length}
          onChange={(e) =>
            update({
              interactions: e.target.checked
                ? dependent(p.factors, s.pairs, [0, 1, 2])
                : [],
            })
          }
        />
      </label>
    </>
  );
  return (
    <>
      <header className="spread">
        <div>
          <h1>{base ? "创建训练版本" : "训练原始模型 B0"}</h1>
          <p>
            {base
              ? "选择要加入的新期次，调整参数。原始模型和测试记录会一直保留。"
              : "首训仅使用截至 2026 年 10 月 31 日的核验历史，方案已锁定。"}
          </p>
        </div>
        {base && (
          <label>
            复制配置　
            <select
              value={parent}
              onChange={(e) =>
                select(s.versions.find((v) => v.id === e.target.value)!)
              }
            >
              {s.versions.map((v) => (
                <option key={v.id} value={v.id}>
                  {label(v)}
                </option>
              ))}
            </select>
          </label>
        )}
      </header>
      <article className="hero strip">
        <div className="spread">
          <h3>
            <LockKeyhole />
            原始训练集已锁定
          </h3>
          <small>按官方开奖日划分　·　北京时间</small>
        </div>
        <div className="timeline">
          <span>截至 {s.cutoff}</span>
          <span className="green">已选 {extra.length} 期</span>
          <span className="purple">剩余 {remaining.length} 期可比较</span>
        </div>
        <div className="rail">
          <i />
          {r.length ? (
            r.map((d) => (
              <b
                key={d.issue}
                className={
                  extra.includes(d.issue)
                    ? "include"
                    : holes.includes(d)
                      ? "gap"
                      : ""
                }
                title={d.day}
              />
            ))
          ) : (
            <b />
          )}
        </div>
        <div className="timeline">
          <small>B0　{(s.draws.length - r.length).toLocaleString()} 期</small>
          <small>11 月起默认预留</small>
        </div>
      </article>
      <div className="columns training">
        <section>
          <div className="spread">
            <h2>选择新增期次</h2>
            <button
              disabled={!base || !extra.length}
              onClick={() => setExtra([])}
            >
              清空
            </button>
          </div>
          <p>默认隐藏号码。勾选后仅影响新版本，连续选期可以减少缺失特征。</p>
          <label className="flex">
            连续选至{" "}
            <select
              disabled={!base}
              value=""
              onChange={(e) =>
                setExtra(
                  r
                    .filter((d) => d.issue <= +e.target.value)
                    .map((d) => d.issue),
                )
              }
            >
              <option value="" disabled>
                选择截止期次
              </option>
              {r.map((d) => (
                <option key={d.issue} value={d.issue}>
                  {d.issue} · {d.day}
                </option>
              ))}
            </select>
          </label>
          <div className="selectlist">
            <div className="choice cap">
              <span />
              期号<span>开奖日</span>
              <span>用途</span>
            </div>
            {r.map((d) => (
              <label
                key={d.issue}
                className={
                  "choice " + (extra.includes(d.issue) ? "chosen" : "")
                }
              >
                <input
                  type="checkbox"
                  disabled={!base}
                  checked={extra.includes(d.issue)}
                  onChange={() =>
                    setExtra(toggle(extra, d.issue).sort((a, b) => a - b))
                  }
                />
                <b>{d.issue}</b>
                <span>{d.day}</span>
                <span
                  className={
                    extra.includes(d.issue)
                      ? "green"
                      : holes.includes(d)
                        ? "amber"
                        : "purple"
                  }
                >
                  {extra.includes(d.issue)
                    ? "加入训练"
                    : holes.includes(d)
                      ? "跳过"
                      : "留作测试"}
                </span>
              </label>
            ))}
          </div>
          {!r.length && <p>还没有预留记录。</p>}
          {!!holes.length && (
            <p className="amber">
              已跳过 {holes.length} 期，影响 {affected}{" "}
              期的历史因子。跳过期不能参与新版评估。
            </p>
          )}
          <p>
            {remaining.length
              ? "新版最早可从 " + remaining[0].issue + " 期开始回放。"
              : "暂无可比较数据。"}
            评估须单独确认。
          </p>
        </section>
        <section className="settings">
          <div className="spread">
            <h2>训练参数</h2>
            <button disabled={!base} onClick={() => setP(s.defaults)}>
              恢复默认
            </button>
          </div>
          <p>多因子逻辑回归　·　共享权重</p>
          <fieldset disabled={!base}>{inputs}</fieldset>
          <div className="spread">
            输入因子
            <b>
              {p.factors.length} 项基础 + {p.interactions.length} 项交互
            </b>
          </div>
          <button className="wide" onClick={() => setAdvanced(true)}>
            <SlidersHorizontal />
            调整因子与高级参数
          </button>
        </section>
      </div>
      <div className="spread foot">
        <div>
          <b>{base ? "将创建独立的实验版本" : "将冻结基础版本"}</b>
          <p>
            {!valid
              ? "请核对因子、迭代次数与参数范围"
              : !ready(s)
                ? "数据未齐或修订待核，请先完成同步。"
                : "确认清单后才会提交到研究服务器。"}
          </p>
        </div>
        {ready(s)
          ? btn("检查并确认训练", () => setConfirm(true), disabled)
          : btn("前往同步", () => go(1))}
      </div>
      {advanced && (
        <Modal title="因子与高级参数" close={() => setAdvanced(false)}>
          <p>
            {base
              ? "关闭基础因子后，相关交互也会关闭。"
              : "B0 参数固定，训练新版本时可以修改。"}
          </p>
          <fieldset disabled={!base}>
            <div className="checkgrid">
              {s.ids.map((f, i) => (
                <label key={f}>
                  <input
                    type="checkbox"
                    checked={p.factors.includes(f)}
                    onChange={() => {
                      const factors = toggle(p.factors, f);
                      update({
                        factors,
                        interactions: dependent(
                          factors,
                          s.pairs,
                          p.interactions,
                        ),
                      });
                    }}
                  />
                  {s.names[i]}
                </label>
              ))}
            </div>
            <h3>交互项</h3>
            {s.pairs.map((pair, i) => (
              <label className="row" key={i}>
                <input
                  type="checkbox"
                  disabled={!pair.every((f) => p.factors.includes(f))}
                  checked={p.interactions.includes(i)}
                  onChange={() =>
                    update({ interactions: toggle(p.interactions, i) })
                  }
                />
                {pair.map((f) => s.names[s.ids.indexOf(f)]).join(" × ")}
              </label>
            ))}
            <label className="spread">
              收敛容差
              <input
                type="number"
                min=".000001"
                max=".001"
                step=".000001"
                value={p.tol || ""}
                onChange={(e) => update({ tol: +e.target.value })}
              />
            </label>
            <label className="spread">
              训练目标数量
              <select
                value={p.window}
                onChange={(e) => update({ window: +e.target.value })}
              >
                <option value="0">全部</option>
                <option value="1000">最近 1,000 期</option>
                <option value="2000">最近 2,000 期</option>
              </select>
            </label>
          </fieldset>
          <div className="flex">
            <button
              onClick={() => {
                localStorage.setItem("preset", JSON.stringify(p));
                setAdvanced(false);
              }}
              disabled={!valid || !base}
            >
              保存配置到本机
            </button>
            {base && localStorage.getItem("preset") && (
              <button
                onClick={() =>
                  setP(JSON.parse(localStorage.getItem("preset")!))
                }
              >
                载入配置
              </button>
            )}
            {btn("完成", () => setAdvanced(false))}
          </div>
        </Modal>
      )}
      {confirm && (
        <Modal title="确认训练清单" close={() => setConfirm(false)}>
          <p>
            {parent || "原始 B0"}　·　基础边界 {s.cutoff}　·　加入{" "}
            {extra.length} 期
          </p>
          <code>{extra.join("、") || "仅使用基础历史"}</code>
          <p>
            跳过 {holes.length} 期，后续可比较 {remaining.length}{" "}
            期。使用过的期次会永久保留使用记录。
          </p>
          <p>历史验证固定截止十月底。新模型训练完成后不会自动开启预留成绩。</p>
          <code>{JSON.stringify(p)}</code>
          {base && (
            <p>
              相对 {parent} 改动　
              {Object.keys(p)
                .filter(
                  (k) =>
                    JSON.stringify(p[k]) !== JSON.stringify(base.params[k]),
                )
                .join("、") || "参数未变"}
              　·　新增 {extra.filter((i) => !base.extra.includes(i)).length}{" "}
              期，移除 {base.extra.filter((i) => !extra.includes(i)).length} 期
            </p>
          )}
          {btn(
            "提交训练",
            async () => {
              setConfirm(false);
              await act("job/train", {
                parent: parent || null,
                extra,
                params: p,
              });
            },
            disabled,
          )}
        </Modal>
      )}
    </>
  );
}
function Metric({ r, name }) {
  if (!r)
    return (
      <section>
        <h2>{name}</h2>
        <p>尚无共同的已评分数据。</p>
      </section>
    );
  return (
    <section>
      <h2>{name}</h2>
      <p>
        {r.start} 至 {r.end}　·　{r.n} 期
      </p>
      <div className="row spread">
        Brier 误差<b>{fmt(r.brier, 6)}</b>
      </div>
      <div className="row spread">
        相对均匀增益<b>{fmt(r.gain, 6)}</b>
      </div>
      <small>
        {r.ci
          ? "95% 描述区间　" + r.ci.map((x) => fmt(x, 6)).join(" ~ ")
          : "数据不足，暂不展示区间"}
      </small>
      <div className="row spread">
        平均秩相关<b>{fmt(r.ic, 5)}</b>
      </div>
      {["full", "small"].map((k) => {
        const a = r[k];
        return (
          <div key={k}>
            <h3>{k === "full" ? "全奖级税后模拟" : "前区 0–3 个小奖模拟"}</h3>
            {a.net == null ? (
              <small>计奖资料不足，仅 {a.verified} 期可核验</small>
            ) : (
              <>
                <div className="spread">
                  净额 / ROI
                  <b>
                    {fmt(a.net)} 元　{fmt(100 * a.roi)}%
                  </b>
                </div>
                <small>
                  支出 {fmt(a.cost)}　回收 {fmt(a.reward)} 元
                </small>
                <p>
                  最大回撤 {fmt(a.drawdown)} 元　最长连亏 {a.streak} 期
                </p>
                <small>
                  较同日随机期望每组差额　
                  {a.edge == null ? "缺少浮奖证据" : fmt(a.edge) + " 元"}
                </small>
              </>
            )}
          </div>
        );
      })}
      <details>
        <summary>查看概率校准</summary>
        {r.calibration.map(([n, p, y], i) => (
          <p key={i}>
            {n} 个单号　平均预测 {fmt(p * 100)}%　实际 {fmt(y * 100)}%
          </p>
        ))}
      </details>
    </section>
  );
}
function Compare({ s, act, go }: Props) {
  const [l, left] = useState(s.versions[0]?.id),
    [r, right] = useState("B0"),
    [mode, setMode] = useState("history");
  const [scores, setScores] = useState<any[]>([]),
    [view, setView] = useState<any>(null),
    [confirm, setConfirm] = useState(false);
  const a = s.versions.find((v) => v.id === l),
    b = s.versions.find((v) => v.id === r);
  useEffect(() => {
    let valid = true;
    if (a && b && mode === "score") {
      setScores([]);
      api("compare?left=" + l + "&right=" + r)
        .then((d) => {
          if (valid) setScores(d);
        })
        .catch(() => setScores([]));
    }
    return () => {
      valid = false;
    };
  }, [l, r, mode, a?.scored, b?.scored]);
  if (!a || !b)
    return (
      <section className="empty">
        <Cpu />
        <h2>还没有模型版本</h2>
        {btn("查看训练设置", () => go(3))}
      </section>
    );
  const [u, v] = mode === "score" ? scores : [a.metrics.model, b.metrics.model];
  const eligible = reserved(s).filter((d) => d.issue > a.end);
  return (
    <>
      <header>
        <h1>版本与评估</h1>
        <p>
          已有记录按回顾性分析展示。查看与调参痕迹可在开奖历史查询。评估与训练分开操作。
        </p>
      </header>
      <div className="columns">
        {[a, b].map((item, k) => (
          <section key={k}>
            <div className="spread">
              <select
                aria-label={k ? "右侧版本" : "左侧版本"}
                value={item.id}
                onChange={(e) => (k ? right : left)(e.target.value)}
              >
                {s.versions.map((w) => (
                  <option key={w.id} value={w.id}>
                    {label(w)}
                  </option>
                ))}
              </select>
              <button
                disabled={item.active}
                onClick={() => act("activate/" + item.id, {})}
              >
                {item.active ? "当前版本" : "切换到此版"}
              </button>
            </div>
            <p>
              训练至 {item.day} · {item.count} 个训练目标 · 新增{" "}
              {item.extra.length} 期
            </p>
            <button
              onClick={async () => setView(await act("manifest/" + item.id))}
            >
              数据和参数清单
            </button>
          </section>
        ))}
      </div>
      <section>
        <div className="spread">
          <h2>比较范围</h2>
          <div className="tabs">
            <button
              className={mode === "history" ? "active" : ""}
              onClick={() => setMode("history")}
            >
              历史验证
            </button>
            <button
              className={mode === "score" ? "active" : ""}
              onClick={() => setMode("score")}
            >
              已有预留成绩
            </button>
          </div>
        </div>
        <p>
          左侧独有期次　
          {a.extra.filter((i) => !b.extra.includes(i)).join("、") || "无"}
          　·　右侧独有期次　
          {b.extra.filter((i) => !a.extra.includes(i)).join("、") || "无"}
        </p>
        <p>
          不同参数　
          {Object.keys(a.params)
            .filter(
              (k) =>
                JSON.stringify(a.params[k]) !== JSON.stringify(b.params[k]),
            )
            .join("、") || "无"}
        </p>
        <p>
          {mode === "history"
            ? "只在十月底以前比较相同配置的四段历史验证。新增训练期次的效果需另看预留期。"
            : "仅比较两个版本均已评分的共同日期。已查看、参与调参或既往接触不明的记录按历史回顾理解。"}
        </p>
        {mode === "history" && (
          <details>
            <summary>左侧配置与固定对照</summary>
            {["model", "plain", "freq", "uniform"].map((k, i) => (
              <div className="spread row" key={k}>
                {["当前配置", "去交互项", "平滑频率", "均匀概率"][i]}
                <b>{fmt(a.metrics[k].brier, 6)}</b>
              </div>
            ))}
            <p>四段增益　{a.metrics.folds.map((n) => fmt(n, 6)).join(" / ")}</p>
            <p>
              {a.metrics.passed
                ? "通过历史验证门槛，仍需独立验证。"
                : "未确认可靠改善，不扩展搜索。"}
            </p>
          </details>
        )}
        <div className="spread">
          <small>
            {a.id} 已评分 {a.scored} 期，共 {eligible.length} 期可回放
          </small>
          <button
            disabled={busy(s) || eligible.length <= a.scored || !ready(s)}
            onClick={() => setConfirm(true)}
          >
            评估预留期 · {a.id}
          </button>
        </div>
      </section>
      {u && v && (
        <section>
          <h2>前五名命中分布</h2>
          <small>每期恰中 0–5 个的次数　·　青色为左侧，紫色为右侧</small>
          <Plot
            labels={["0 个", "1 个", "2 个", "3 个", "4 个", "5 个"]}
            values={u.hits}
            other={v.hits}
          />
        </section>
      )}
      <div className="columns">
        <Metric r={u} name={l} />
        <Metric r={v} name={r} />
      </div>
      {view && (
        <Modal title={view.meta.id + " 版本清单"} close={() => setView(null)}>
          <pre>{JSON.stringify(view, null, 2)}</pre>
        </Modal>
      )}
      {confirm && (
        <Modal title="确认查看预留成绩" close={() => setConfirm(false)}>
          <p>
            将用冻结版本 {a.id} 逐期回放 {a.end} 期之后新增的{" "}
            {eligible.length - a.scored}{" "}
            期。先前已公布的号码会用于滚动特征，权重不会更新。
          </p>
          <p className="amber">
            结果一经查看就会记录。根据这些结果继续调参后，同一批数据无法再作为独立验证。
          </p>
          {btn("确认评估", async () => {
            setConfirm(false);
            setMode("score");
            await act("job/score", { version: l });
          })}
        </Modal>
      )}
    </>
  );
}
function App() {
  const [page, go] = useState(0),
    [s, set] = useState<State | null>(null),
    [error, err] = useState("");
  const [token, setToken] = useState(sessionStorage.getItem("lab") || "");
  const [key, edit] = useState("");
  function fail(e) {
    err(e.message);
    if (!sessionStorage.getItem("lab")) {
      setToken("");
      set(null);
    }
  }
  const load = () => api("state").then(set).catch(fail);
  useEffect(() => {
    if (token) load();
  }, [token]);
  useEffect(() => {
    if (s && busy(s)) {
      const t = setTimeout(load, 1600);
      return () => clearTimeout(t);
    }
  }, [s]);
  async function act(url, body?) {
    try {
      err("");
      const d = await api(url, body);
      if (body !== undefined) await load();
      return d;
    } catch (e) {
      fail(e);
      return null;
    }
  }
  if (!s)
    return (
      <div className="login">
        <section>
          <Orbit size={39} />
          <div className="eyebrow">PRIVATE ACCESS　 /　 V11.1</div>
          <h1>大乐透研究台</h1>
          {token ? (
            <p>正在连接研究服务器…</p>
          ) : managed ? (
            <button
              className="primary"
              onClick={() => location.assign("/connect")}
            >
              返回连接中心
            </button>
          ) : (
            <form
              onSubmit={(e) => {
                e.preventDefault();
                sessionStorage.setItem("lab", key.trim());
                setToken(key.trim());
                err("");
              }}
            >
              <p>请输入私有研究环境的访问密钥。</p>
              <input
                type="password"
                aria-label="访问密钥"
                autoComplete="off"
                value={key}
                onChange={(e) => edit(e.target.value)}
                required
              />
              <button className="primary">
                进入工作台 <ArrowRight />
              </button>
            </form>
          )}
          {error && (
            <p className="amber">
              {error} <button onClick={() => location.reload()}>刷新</button>
              {managed && token && (
                <button onClick={() => location.assign("/connect")}>
                  连接中心
                </button>
              )}
            </p>
          )}
        </section>
      </div>
    );
  const Body = [Home, Sync, HistoryView, Training, Compare][page],
    task = s.jobs[0],
    missingSchedule = task?.kind === "predict" && task.state === "failed" &&
      /双源公告日程|两份公告也未覆盖/.test(task.progress);
  return (
    <div className="shell">
      <aside>
        <div className="brand">
          <Orbit />
          大乐透研究台
        </div>
        <small className="eyebrow">WORKSPACE　/　11.1</small>
        <nav>
          {pages.map((name, i) => {
            const Icon = icons[i];
            return (
              <button
                key={name}
                className={page === i ? "active" : ""}
                onClick={() => {
                  go(i);
                  window.scrollTo(0, 0);
                }}
              >
                <Icon />
                {name}
              </button>
            );
          })}
        </nav>
        <footer>
          <div className="flex">
            <LockKeyhole />
            私有研究环境
          </div>
          <small>仅模拟 · 无购彩功能</small>
        </footer>
      </aside>
      <main>
        <div className="bar spread">
          <span className={s.synthetic ? "amber" : ""}>
            {s.synthetic ? "合成演示数据" : "模型实验室"}　/　{pages[page]}
          </span>
          <div className="flex">
            {managed ? (
              <LinkBadge refresh={load} />
            ) : (
              <span className={s.worker ? "status" : "muted"}>
                {s.worker ? "工作进程在线" : "工作进程离线"}
              </span>
            )}
            <button title="刷新页面数据" onClick={load}>
              <RotateCw />
            </button>
          </div>
        </div>
        {error && (
          <div className="alert spread">
            <span>{error}</span>
            <button onClick={() => err("")}>关闭</button>
          </div>
        )}
        {task && (
          <div
            className={"task spread " + (busy(s) ? "working" : "")}
            role="status"
          >
            <span>
              #{task.id}　{jobs[task.kind]}　·　{missingSchedule
                ? "当时未能核实在售期和停售时间，未保存预测。可在研究概览中手动生成模拟结果。"
                : task.progress}
              {task.result?.added != null
                ? "　新增 " + task.result.added + " 期"
                : ""}
              {task.result?.version ? "　" + task.result.version : ""}
            </span>
            {busy(s) ? (
              <button onClick={() => act("cancel/" + task.id, {})}>
                取消任务
              </button>
            ) : (
              ["cancelled", "failed"].includes(task.state) &&
              !missingSchedule && !["score", "simulate"].includes(task.kind) && (
                <button onClick={() => act("retry/" + task.id, {})}>
                  重试
                </button>
              )
            )}
          </div>
        )}
        <Suspense fallback={<p>加载图表…</p>}>
          <Body
            key={page === 3 && s.versions.length ? 1 : 0}
            {...{ s, go, act }}
          />
        </Suspense>
        <div className="note">
          历史验证仅供研究，不能证明未来收益。所有日期均按北京时间显示。
        </div>
      </main>
    </div>
  );
}
createRoot(document.getElementById("root")!).render(
  managed &&
    (location.pathname === "/connect" || !sessionStorage.getItem("lab")) ? (
    <Connect />
  ) : (
    <App />
  ),
);
