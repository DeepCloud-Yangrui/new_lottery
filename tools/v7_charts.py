"""Self-contained, read-only figures for the server's exact V7 result."""

import json
from html import escape


def pct(value):
    return f"{float(value)*100:.3f}%"


def start(title, subtitle, height):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="{height}" viewBox="0 0 1080 {height}" role="img" aria-label="{escape(title)}">',
        '<style>text{font-family:"Microsoft YaHei","Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums}</style>',
        '<rect width="100%" height="100%" fill="#f7f8f5"/>',
        text(48, 42, "V7    /    500 元亏损限额     ·     单期 132 元", 16, "#236d6a", True),
        text(48, 91, title, 31, bold=True),
        text(48, 127, subtitle, 18, "#536674"),
    ]


def text(x, y, s, size=16, color="#182f42", bold=False, anchor="start"):
    return f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" fill="{color}" text-anchor="{anchor}">{escape(str(s))}</text>'


def accounts(row):
    t = row["t"]
    svg = start(
        f"第 {t} 次机会结束后，每 100 个账户的去向",
        "按精确概率折算，含所有提前停止的账户。小数表示理论比例。",
        435,
    )
    x = 48
    for i, (key, label, color) in enumerate(
        [
            ("loss", "期末亏损", "#b54c32"),
            ("tie", "期末持平", "#798695"),
            ("profit", "期末盈利", "#027d70"),
        ]
    ):
        width = 984 * float(row[key])
        svg.append(f'<rect x="{x}" y="166" width="{width}" height="30" fill="{color}"/>')
        x += width
        col = 48 + 333 * i
        svg.extend(
            [
                text(col, 242, label, 19, color, True),
                text(col, 292, f"{100*float(row[key]):.3f} 个", 36, bold=True),
            ]
        )
    svg.extend(
        [
            text(
                48,
                353,
                "期间曾经盈利   "
                + pct(row["ever"])
                + "        曾盈利后期末亏损   "
                + pct(row["ever_loss"]),
                21,
                bold=True,
            ),
            text(
                48,
                398,
                "下方两项有重叠，分母均为全部初始账户。以上是条件模型结果，不能当作未来收益预测。",
                17,
                "#536674",
            ),
            "</svg>",
        ]
    )
    return "".join(svg)


def reach(rows):
    n = len(rows)
    svg = start(
        "每次机会开始时，仍可参与的账户比例",
        "账户不重置。因剩余额度不足而停止后，所有后续机会均不再参与。",
        485,
    )

    def x(t):
        return 102 + 914 * (t - 1) / (n - 1)

    def y(q):
        return 397 - 224 * float(q)

    for i in range(5):
        yy = y(i / 4)
        svg.extend(
            [
                f'<path d="M102 {yy} H1016" stroke="#d5dfdd"/>',
                text(86, yy + 6, f"{i*25}%", 16, "#536674", anchor="end"),
            ]
        )
    pts = [(x(r["t"]), y(r["reach"])) for r in rows]
    line = f"M{pts[0][0]} {pts[0][1]}" + "".join(f"H{u} V{v}" for u, v in pts[1:])
    svg.append(f'<path d="{line} L1016 397 H102 Z" fill="#c0e3db" opacity=".55"/>')
    svg.append(f'<path d="{line}" fill="none" stroke="#027d70" stroke-width="3"/>')
    ticks = [1, 10, 20, 30, 37, 50, 60, 70, 80, 90, n] if n > 30 else [1, 4, 10, 15, 20, 25, n]
    for t in sorted({v for v in ticks if v <= n}):
        svg.append(text(x(t), 426, t, 16, "#536674", anchor="middle"))
    for t, anchor in ((4, "start"), (n, "end")):
        if t > n or (t == n and anchor == "start"):
            continue
        u, v = pts[t - 1]
        svg.extend(
            [
                f'<circle cx="{u}" cy="{v}" r="5" fill="#027d70"/>',
                text(
                    u + (12 if anchor == "start" else -8),
                    v - 17,
                    f'第 {t} 次   {pct(rows[t-1]["reach"])}',
                    18,
                    bold=True,
                    anchor=anchor,
                ),
            ]
        )
    svg.extend(
        [
            text(
                102, 465, "横轴为从首次参与起算的机会序号，纵轴分母为全部初始账户。", 16, "#536674"
            ),
            "</svg>",
        ]
    )
    return "".join(svg)


def publish(out, series, smoke):
    label = "synthetic · 合成试跑" if smoke else "历史顺序 · 26014–26116"
    main = next(iter(series.values()))
    horizon = min(30, len(main))
    first = accounts(main[horizon - 1])
    second = reach(main)
    (out / "accounts.svg").write_text(first, encoding="utf8")
    (out / "reach.svg").write_text(second, encoding="utf8")
    names = {
        "history": label,
        "fixture": label,
        "A": "A 基础档",
        "B": "B 上浮档",
        "C": "C 基础档加派",
        "D": "D 上浮档加派",
    }
    options = "".join(f'<option value="{s}">{names[s]}</option>' for s in series)
    graphs = "".join(
        f'<div id="chart-{s}" {"hidden" if i else ""}>{reach(rows)}</div>'
        for i, (s, rows) in enumerate(series.items())
    )
    data = {k: [{f: float(v) for f, v in r.items()} for r in rows] for k, rows in series.items()}
    doc = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>V7 · 账户风险</title><style>
body{margin:auto;padding:28px 4vw;background:#e8efed;color:#182f42;font:16px/1.6 "Microsoft YaHei",sans-serif;max-width:1080px}
h1{font-size:clamp(24px,4vw,36px);margin:0}h2{font-size:21px;margin:0}p{margin:8px 0 18px}svg{width:100%;height:auto;display:block;border-radius:16px}
section{padding:22px;background:white;border-radius:16px;margin:18px 0}label{display:inline-block;margin:8px 22px 12px 0}
select,input{font:inherit;accent-color:#027d70;vertical-align:middle}select{padding:5px}input{width:min(340px,55vw)}
#grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(185px,1fr));gap:14px}
b{display:block;color:#036c60;font-size:24px}small{display:block;color:#536674;margin-top:12px}
</style><h1>500 元亏损限额下的账户风险</h1>
<p>@@LABEL@@　·　每期一组，立即结算。以下为约定假设下的精确概率，显示值已取整。</p>
@@FIRST@@
<section><h2>逐期查看</h2><label>场景 <select id="mode">@@OPTIONS@@</select></label>
<label>第 <output id="point"></output> 次 <input aria-label="机会序号" id="step" type="range" min="1" max="@@MAX@@" value="@@T@@"></label>
<div id="grid" aria-live="polite"></div>
<small>档位固定的压力测试只覆盖 30 次机会，不代表连续可享受同一待遇。已停止按当期开始前判断，无力继续按结算后判断。</small></section>
@@GRAPHS@@
<p>下方曲线随场景切换。顶部账户去向固定为历史主窗口，便于比较。逐期小数见 risk.csv，精确分数见 exact.json。</p>
<script>
const series=@@DATA@@;
const mode=document.getElementById("mode"), step=document.getElementById("step");
function update(){
const a=series[mode.value];step.max=a.length;
const r=a[Number(step.value)-1];document.getElementById("point").value=step.value;
for(const name in series)document.getElementById("chart-"+name).hidden=name!==mode.value;
const labels={reach:"本期仍可参与",stopped:"本期已停止",profit:"期末盈利",loss:"期末亏损",tie:"期末持平",cannot_next:"结算后无力继续",ever:"期间曾盈利",ever_loss:"曾盈利后期末亏损",loss300:"累计亏损至少 300 元",loss400:"累计亏损至少 400 元",mean_plays:"平均参与次数",median_plays:"参与次数中位数"};
document.getElementById("grid").innerHTML=Object.entries(labels).map(([k,v])=>{
const value=k.endsWith("plays")?r[k].toFixed(2):r[k]===0?"0%":r[k]<0.000005?"<0.001%":(r[k]*100).toFixed(3)+"%";
return "<div>"+v+"<b>"+value+"</b></div>"}).join("")}
mode.onchange=step.oninput=update;update()
</script></html>"""
    for key, value in dict(
        LABEL=label,
        FIRST=first,
        OPTIONS=options,
        MAX=len(main),
        T=horizon,
        GRAPHS=graphs,
        DATA=json.dumps(data),
    ).items():
        doc = doc.replace("@@" + key + "@@", str(value))
    (out / "report.html").write_text(doc, encoding="utf8")
