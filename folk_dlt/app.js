'use strict'

;(() => {
  const $ = id => document.getElementById(id)
  const form = $('profile')
  const slot = $('content')
  const modal = $('dialog')
  const pad = n => String(n).padStart(2,'0')
  const modeName = mode => mode==='solar' ? '真太阳时' : '北京时间'
  const columnNames = ['年柱','月柱','日柱','时柱']
  const {chartFor,comparePillars} = FolkChart
  const {cast,derive,trigrams} = FolkNumbers
  const {dayStatus,calendar} = FolkSchedule
  const heading = (title,aside='') => '<div class="heading"><h2>'+title+'</h2>'+aside+'</div>'
  const demoBtn = '<button class="link" id="demo">查看历史示例 ↗</button>'
  let today, gua, personal

  function openDialog(title,html) {
    $('dialogTitle').textContent=title
    $('dialogBody').innerHTML=html
    modal.showModal()
    modal.scrollTop=0
  }
  modal.querySelector('.close').onclick=()=>modal.close()
  modal.addEventListener('close',()=>{ $('dialogBody').replaceChildren() })
  function symbol(lines,line) {
    return '<span class="hex" aria-hidden="true">'+lines.map((v,i)=>
      '<i class="'+(v?'yang':'yin')+(line===i+1?' moving':'')+'"></i>').join('')+'</span>'
  }
  function dayText(day) {
    return {off:'非例行开奖日',manual:'常规开奖日 · 待核对',closed:'公告休市',conflict:'日程冲突',
      open:day.issue?'公告期号 '+day.issue:'公告开奖日'}[day.status]
  }
  function showToday() {
    const {date,weekday}=today
    $('birth').max=date
    $('scheduleNote').textContent='规则 v1 · 日程核对至 '+calendar.checked+(today.expired?' · 期次表已过期':' · 请以最新公告为准')
    $('today').innerHTML=`
      <div class="today-date">${date.replaceAll('-',' / ')}　周${'日一二三四五六'[weekday]}<span class="sep"></span>${gua.lunar}</div>
      <div class="gua">${symbol(gua.bits,gua.line)}${gua.name}
        <span class="change">变</span>${symbol(gua.after)}${gua.changed}</div>
      <div class="day-status"><span>${dayText(today)}</span>午时起卦 · ${'一二三四五六'[gua.line-1]}爻动</div>`
  }
  function castText(g) {
    return `<p>${g.lunar}，取北京时间午时。年支${g.yearBranch}取 ${g.yearNumber}，农历月取 ${g.month}，日取 ${g.day}，相加得 ${g.sum}。午时取 7。</p>
      <p>上卦　${g.sum} 除以 8，取 ${g.upper}（${trigrams[g.upper-1]}）<br>
      下卦　${g.sum+7} 除以 8，取 ${g.lower}（${trigrams[g.lower-1]}）<br>
      动爻　${g.sum+7} 除以 6，取 ${g.line}</p>
      <p>以上取余数，整除时取除数。${g.name}自下往上第 ${g.line} 爻阴阳翻转，得到${g.changed}。</p>`
  }
  $('castBtn').onclick=()=>openDialog('今日起卦',castText(gua))
  $('helpBtn').onclick=()=>openDialog('使用说明',`
    <h3>1　出生资料</h3>
    <p>填写东八区公历出生时间，夏令时关闭。真太阳时使用出生地东经度数，例如东经 105°30′ 填 105.5。勿填写现居地经度。没有经度时可选择北京时间。公历生日支持 1901 年起。</p>
    <h3>2　核对本命盘</h3>
    <p>八字用立春和节令分年、月，紫微用正月初一分年，闰月十六起按次月排盘。晚子时日柱归当日。可填已有八字，用于对照两种排盘口径。修改资料需重新排盘。</p>
    <h3>3　今日推演</h3>
    <p>固定按北京午时起卦。仅当天开放手动模拟，常规日为周一、三、六，休市除外。周历不证明实际开奖或是否已开奖。日程核对截至 ${calendar.checked}，期次资料范围至 ${calendar.end}，另含 2026 和 2027 年公告休市日期。请以最新公告为准。</p>
    <p>按四柱的六十甲子序号、宫位地支、卦数与公历日期取数。点号码查看算式。七步映射为自定规则，不代表中奖概率。</p>
    <h3>4　隐私</h3><p>资料只供当前页面计算。清空、关闭或刷新后不再保留。公开示例使用固定历史日期，与个人资料分开。</p>`)

  function timing(t) {
    const near=t.near?' · 临近'+t.near.join('／')+'时分界，请核对出生时间和经度':''
    return t.date+' '+t.time+' · '+t.branch+'时'+near
  }
  function chartDetails(c) {
    const {times:t}=c
    const minutes=n=>(n>=0?'+':'−')+Math.abs(n).toFixed(2)+' 分钟'
    return `<p>北京时间　${timing(t.clock)}</p>`+
      (t.solar?`<p>经度修正 ${minutes(t.correction)}　均时差 ${minutes(t.equation)}<br>真太阳时　约 ${timing(t.solar)}</p>`:'')+
      `<p>采用${modeName(c.mode)} · ${c.lunar} · ${c.element}<br>${c.pillars.join('　')}</p>
      <div class="palaces">${c.palaces.map(p=>`<div class="${p.body?'body-palace':''}">
        <b>${p.name}${p.name.endsWith('宫')?'':'宫'} · ${p.branch}${p.body?'（身）':''}</b>
        <span>${p.stars.join('、')||'无主星'}</span></div>`).join('')}</div>`
  }
  function showChart(c) { openDialog('本命十二宫',chartDetails(c)) }
  function error(message='') {
    $('error').textContent=message
    $('error').hidden=!message
  }
  function renderEmpty() {
    if (!gua) {
      slot.textContent='今日历法暂不可用，请核对系统日期或重新打开页面。'
      return
    }
    slot.innerHTML=heading('我的推演',demoBtn)+`
      <div class="empty">${symbol(gua.bits,gua.line)}<h3>等待排盘</h3>
        <p>填写出生资料后，可核对四柱与本命十二宫。</p></div>`
    $('demo').onclick=showDemo
  }
  function invalidate() {
    personal=null
    if (modal.open) modal.close()
    $('dialogBody').replaceChildren()
    error()
    $('optional').textContent=form.elements.mode.value==='clock'?'选填':''
    renderEmpty()
  }
  function clearPersonal() {
    form.reset()
    invalidate()
  }
  function checkDay() {
    const current=dayStatus()
    if (today?.date===current.date) return false
    // Expire the old chart before attempting any calculation for a new day.
    today=null
    gua=null
    invalidate()
    try {
      gua=cast(current.date)
      today=current
      showToday()
      $('castBtn').disabled=false
      renderEmpty()
    } catch {
      $('today').textContent='今日起卦失败，已清除旧结果。'
      $('castBtn').disabled=true
    }
    return true
  }

  function describe(s) {
    const head=s.zone+'第 '+s.step+' 次取数'
    const terms=[s.dateNumber,...s.pillars,s.palaceNumber,...s.terms]
    const left=s.remaining.length
    return `<div class="trace-title"><b>${pad(s.value)} 的由来</b><span>${head}</span></div>
      <div class="terms">
        <div><small>${s.pillarNames}</small><b>${s.pillars.join(' + ')}</b></div>
        <div><small>${s.place}在${s.branch}</small><b>${s.palaceNumber}</b></div>
        <div><small>${s.source}</small><b>${s.terms.join(' + ')}</b></div>
      </div>
      <p class="formula">${terms.join(' + ')} = ${s.total}</p>
      <p class="method">合计除以 ${left} 取余，整除取 ${left}。剩余号码中第 <b>${s.index}</b> 个是 <b>${pad(s.value)}</b>。</p>
      <details><summary>查看剩余号码</summary><p class="pool">${s.remaining.map(n=>n===s.value?'<b>'+pad(n)+'</b>':pad(n)).join(' ')}</p></details>`
  }
  function renderBalls(c,date,demo) {
    const r=derive(c,date)
    const title=demo?'历史示例':'今日模拟'
    const action=demo?'<button id="return" class="link">返回我的推演</button>':'<button id="return" class="link">返回核盘</button>'
    const zone=(name,nums)=>`<div class="zone"><span>${name}</span><div class="balls">${nums.map(n=>{
      const index=r.steps.findIndex(s=>s.zone===name && s.value===n)
      return `<button class="ball" data-index="${index}" aria-label="${name} ${pad(n)}" aria-pressed="false">${pad(n)}</button>`
    }).join('')}</div></div>`
    slot.innerHTML=heading(title,action)+`
      <div class="caption"><span class="badge">${demo?'公开样例':today.status==='manual'?'手动确认':'公告日期'}</span>
        ${date}　${r.gua.name} → ${r.gua.changed}</div>
      <div class="ticket">${zone('前区',r.front)}${zone('后区',r.back)}</div>
      <div class="explain"><div id="trace"></div></div>
      <div class="actions"><button class="link" id="viewChart">${demo?'样例命盘':'本命十二宫'}</button>
      <button class="link" id="allSteps">查看七步推演 <svg class="icon"><use href="#arrow"/></svg></button></div>`
    $('return').onclick=()=>{
      if (checkDay()) return
      personal?renderChart():renderEmpty()
    }
    $('viewChart').onclick=()=>showChart(c)
    $('allSteps').onclick=()=>openDialog(title+' · 七步推演',castText(r.gua)+r.steps.map(s=>'<section class="record">'+describe(s)+'</section>').join(''))
    const balls=slot.querySelectorAll('.ball')
    function choose(el) {
      for (const b of balls) b.setAttribute('aria-pressed',String(b===el))
      $('trace').innerHTML=describe(r.steps[Number(el.dataset.index)])
    }
    for (const b of balls) b.onclick=()=>{ if(!checkDay()) choose(b) }
    choose(balls[demo?2:0])
  }
  function showDemo() {
    if (!today) return
    try {
      const c=chartFor({date:'2000-08-16',time:'04:00',gender:'女'},'clock')
      renderBalls(c,'2025-11-01',true)
    } catch(e) { invalidate(); error(e.message) }
  }

  function renderChart() {
    const {chart:c,choices,diffs}=personal
    const chosen=c.times[c.mode]
    const conflict=diffs && diffs[0].length>0
    const unique=diffs && diffs.filter(d=>d.length===0).length===1 && diffs.length===2
    const enabled=['manual','open'].includes(today.status)
    const near=chosen.near?`<p class="warn">接近${chosen.near.join('／')}时分界，请核对经度和生时。</p>`:''
    const times=choices.map((other,i)=>{
      const t=other.times[other.mode]
      const clockDate=other.times.clock.date
      const shift=t.date===clockDate?'':t.date<clockDate?'前一日 ':'次日 '
      const note=diffs?(diffs[i].length ? diffs[i].map(k=>columnNames[k]).join('、')+'不同':'与参考八字一致'+(unique?' · 推荐':'')):''
      return `<button class="compare" data-mode="${other.mode}" aria-pressed="${!i}">
        <b>${modeName(other.mode)}　${shift}${other.mode==='solar'?'约 '+t.time:t.time.slice(0,5)} · ${t.branch}时</b>
        <span>${other.pillars.join(' ')}　命${other.positions[0]} 身${other.positions[1]}</span>
        ${note?'<small class="'+(diffs[i].length?'warn':'match')+'">'+note+'</small>':''}</button>`
    }).join('')
    const confirm=conflict?'<label class="confirm"><input type="checkbox" id="confirmMode">已核对差异，本次使用'+modeName(c.mode)+'</label>':''
    const manual=today.status==='manual'?'<label class="confirm"><input type="checkbox" id="confirmDay">已核对今日开奖安排，仅作日期模拟</label>':''
    slot.innerHTML=heading('我的推演',demoBtn)+`
      <p class="caption">${c.lunar} · ${c.element}　命宫在${c.positions[0]}，身宫在${c.positions[1]}</p>
      <div class="pillars">${c.pillars.map((p,i)=>'<div><small>'+columnNames[i]+'</small><b>'+p+'</b></div>').join('')}</div>
      <div class="options">${times}</div>${near}
      <div class="actions"><button class="link" id="viewChart">查看时间修正与十二宫 ↗</button></div>
      <hr><p class="day-note">${dayText(today)}${today.status==='manual'?'，休市情况未核实。':''}
      ${!enabled&&today.next?' · 下个候选日 '+today.next:''}</p>
      ${enabled?confirm+manual+'<button id="generate" class="primary">生成今日模拟</button>':''}`
    $('demo').onclick=showDemo
    $('viewChart').onclick=()=>showChart(c)
    for(const btn of slot.querySelectorAll('.compare')) btn.onclick=()=>{
      if (btn.dataset.mode===c.mode || checkDay()) return
      form.elements.mode.value=btn.dataset.mode
      readChart()
    }
    if (!enabled) return
    const generate=$('generate')
    const sync=()=>{generate.disabled=!!slot.querySelector('input:not(:checked)')}
    for (const box of slot.querySelectorAll('input')) box.onchange=sync
    sync()
    generate.onclick=()=>{
      if (checkDay() || generate.disabled || personal?.chart!==c) return
      try { renderBalls(c,today.date,false) } catch(e){ invalidate(); error(e.message) }
    }
  }

  function readChart() {
    checkDay()
    if (!today) return
    invalidate()
    try {
      const input={date:$('birth').value,time:$('clock').value,gender:form.elements.gender.value,
        longitude:$('longitude').value.trim()}
      const mode=form.elements.mode.value
      const chart=chartFor(input,mode)
      const choices=[chart]
      if (input.longitude) choices.push(chartFor(input,mode==='solar'?'clock':'solar'))
      const diffs=comparePillars(choices,$('reference').value)
      personal={chart,choices,diffs}
      renderChart()
      if (window.innerWidth<800) $('result').scrollIntoView({block:'start'})
    } catch(e) { error(e.message) }
  }
  form.onsubmit=e=>{ e.preventDefault(); readChart() }
  form.addEventListener('input',invalidate)
  $('reset').onclick=clearPersonal
  window.addEventListener('pagehide',clearPersonal)
  window.addEventListener('pageshow',e=>{ if (e.persisted) clearPersonal(); checkDay() })
  window.addEventListener('focus',checkDay)
  document.addEventListener('visibilitychange',checkDay)
  setInterval(checkDay,1000)
  checkDay()
  clearPersonal()
  showDemo()
})()
