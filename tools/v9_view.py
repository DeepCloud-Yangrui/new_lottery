"""Render the verified V9 summary tables as a self-contained offline page."""

import csv
import json
from pathlib import Path

ROOT = Path("outputs/v9")
NAMES = """5期频率 10期频率 20期频率 50期频率 100期频率 全期频率 5与50期差 100期标准偏差
10期动量 30期动量 20与100期差 指数频率 频率加速度 20期与全期差
当前遗漏 平均间隔 相对遗漏 间隔标准差 遗漏百分位 间隔90分位
块频率波动 间隔变异 多周期一致性 出现熵 跨段稳定性
上期共现 最大两号偏差 两号稳定性 最大三号偏差 正偏差总量 邻居变动 条件频率""".split()


def render():
    with (ROOT / "S2/screen.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    with (ROOT / "S2/correlation.csv").open() as f:
        corr = [list(map(float, r)) for r in csv.reader(f)]
    for name, r in zip(NAMES, rows, strict=True):
        r["name"] = name
        for k in ["layers", "decay", "folds", "ci", "gain_ci"]:
            r[k] = json.loads(r[k])
    assert len(rows) == 32 and all(len(r) == 32 for r in corr) and len(corr) == 32
    data = json.dumps([rows, corr], ensure_ascii=False, allow_nan=False)
    page = """<!doctype html><html lang="zh-CN"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>V9 · 因子复核</title>
<style>
*{box-sizing:border-box}body{font:16px/1.65 "Microsoft YaHei",sans-serif;color:#162e42;background:#edf2f1;margin:auto;max-width:1100px;padding:30px 4vw;font-variant-numeric:tabular-nums}
h1{font-size:clamp(23px,4vw,36px);margin:10px 0}h2{font-size:19px;margin:0 0 12px}b{color:#006354}
section{border-radius:15px;background:white;padding:24px;margin:16px 0}
select{padding:8px;border:1px solid #abbcb9;border-radius:6px;background:white;font:inherit}svg{width:100%;display:block}small{color:#425b6d}.two{display:grid;grid-template-columns:1fr 1fr;gap:22px}
#grid{display:grid;grid-template-columns:repeat(32,1fr);gap:1px;max-width:670px;margin:auto}button{border:0;aspect-ratio:1;padding:0;cursor:pointer}button:focus,button:hover{outline:2px solid #0e2035;z-index:1}
#read{min-height:48px}a{color:#006354}@media(max-width:710px){.two{grid-template-columns:1fr}section{padding:14px}}
</style>
<b>V9　/　历史复核　·　20129–26042</b>
<h1>32 项号码因子，没有一项通过主检验</h1>
<p>800 期历史　·　9,999 轮公平随机重放　·　Holm 校正阈值 0.05</p>
<section><label>查看因子　<select id="pick"></select></label><p id="desc"></p>
<div class="two"><div><h2>每层 7 个号码的平均命中数</h2><svg id="layer" viewBox="0 0 420 248"></svg><small>按原值由高到低排列。虚线为每层随机均值 1。纵轴放大了相对差异。</small></div>
<div><h2>与不同未来期次的平均 Rank IC</h2><svg id="decay" viewBox="0 0 420 248"></svg><small>统一使用 781 个起点。虚线为零。各点只描述历史，不能用来改选预测期。</small></div></div>
<p id="cash"></p></section>
<section><h2>因子相关矩阵</h2>
<p>横纵轴从左至右、从上至下均为 F001–F032。<b>绿色为正相关</b>，<span style="color:#ad4327">橙色为负相关</span>，色深代表强度。点选方格查看对应行因子。</p>
<div id="grid"></div><p id="read" aria-live="polite"></p></section>
<small>分层与金额仅作回顾。小奖账将命中 4、5 个的回收归零并保留成本。F008 是一致性检查，检验值固定为 1。<a href="S2/screen.csv">完整指标表</a>　<a href="S2/economics.csv">双向收益表</a></small>
<script>
const [rows,corr]=DATA, el=id=>document.getElementById(id), fmt=(v,n=4)=>Number(v).toFixed(n);
function draw(id,a,labels,base,span){
 const y=v=>119-(v-base)*81/span;
 let h='<path d="M4 119 H416" stroke="#79918c" stroke-dasharray="4 4"/>';
 a.forEach((v,i)=>{const x=43+83*i,b=y(v);
 h+='<rect x="'+(x-23)+'" y="'+Math.min(119,b)+'" width="46" height="'+Math.abs(b-119)+'" rx="3" fill="'+(v>=base?'#14796b':'#c46038')+'"/>';
 h+='<text x="'+x+'" y="'+(v>=base?b-10:b+20)+'" font-size="15" text-anchor="middle">'+fmt(v)+'</text><text x="'+x+'" y="242" text-anchor="middle">'+labels[i]+'</text>'});
 el(id).innerHTML=h;
}
const pick=el('pick');
rows.forEach((r,i)=>pick.add(new Option(r.id+' · '+r.name,i)));
function update(){
 const r=rows[+pick.value];
 el('desc').textContent='平均 Rank IC '+fmt(r.mean)+'　95% 描述区间 ['+r.ci.map(x=>fmt(x)).join(', ')+']　校正后 p 值 '+fmt(r.holm);
 draw('layer',r.layers,['高','次高','中','次低','低'],1,Math.max(.1,...r.layers.map(x=>Math.abs(x-1))));
 draw('decay',r.decay,[1,3,5,10,20].map(x=>'第'+x+'期'),0,Math.max(.025,...r.decay.map(Math.abs)));
 el('cash').textContent='按历史方向取'+(r.direction=='high'?'高':'低')+'分组，每组小奖平均净额 '+fmt(r.small_net,2)+' 元，与均匀基准相差 '+fmt(r.gain,2)+' 元。';
}
pick.onchange=update;pick.value=0;update();
corr.forEach((line,i)=>line.forEach((c,j)=>{
 const b=document.createElement('button'),msg=rows[i].id+' '+rows[i].name+' × '+rows[j].id+' '+rows[j].name+'　'+fmt(c);
 b.title=msg;b.setAttribute('aria-label',msg);b.style.background='rgba('+(c>0?'4,107,92':'191,71,34')+','+(.06+.94*Math.abs(c))+')';
 b.onmouseenter=b.onfocus=()=>el('read').textContent=msg;b.onclick=()=>{pick.value=i;update();el('read').textContent=msg};
 el('grid').appendChild(b);
}));el('read').textContent='将指针移到方格上或用键盘聚焦，查看两项因子的相关系数。';
</script></html>"""
    (ROOT / "report.html").write_text(page.replace("=DATA,", "=" + data + ","), encoding="utf8")


if __name__ == "__main__":
    render()
