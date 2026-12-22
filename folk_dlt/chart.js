'use strict'

// These are local, pinned UMD bundles. The page and tests load the same bytes.
const FolkChart = (() => {
  const node = typeof module !== 'undefined' && module.exports
  if (node && !globalThis.self) globalThis.self = globalThis
  const solar = node ? require('./vendor/lunar').Solar : globalThis.Solar
  const astro = (node ? require('./vendor/iztro.min') : globalThis.iztro).astro
  astro.config({ yearDivide: 'normal', dayDivide: 'current' })
  const branches = '子丑寅卯辰巳午未申酉戌亥'
  const cycle = Array.from({length:60}, (_,i) => '甲乙丙丁戊己庚辛壬癸'[i%10] + branches[i%12])
  const dayMs = 86400000

  // A UTC container for local wall-clock fields. Never read the host's time zone.
  function moment(ms) {
    const t = new Date(ms)
    const date = t.toISOString().slice(0,10)
    if (date < '1901-01-01' || date > '2099-12-31') throw Error('排盘日期须在 1901 至 2099 年内')
    const hour = t.getUTCHours()
    const minute = t.getUTCMinutes()
    const index = Math.floor((hour+1)/2)
    const near = hour%2 && minute < 5 ? [branches[index-1], branches[index%12]]
      : !(hour%2) && minute >= 55 ? [branches[index], branches[(index+1)%12]]
      : (hour === 23 && minute >= 55 || !hour && minute < 5) ? ['晚子','早子'] : null
    return { date, hour, minute, time:t.toISOString().slice(11,19), index, branch:branches[index%12], near }
  }

  function birthTimes({date, time, longitude}, now = Date.now()) {
    if (!/^\d{4}-\d\d-\d\d$/.test(date) || !/^([01]\d|2[0-3]):[0-5]\d$/.test(time))
      throw Error('请完整填写公历出生日期和时分')
    const ms = Date.parse(date+'T'+time+':00Z')
    if (!Number.isFinite(ms) || moment(ms).date !== date) throw Error('出生日期无效')
    if (ms > Number(now)+8*3600000) throw Error('出生时间不能晚于当前北京时间')
    const clock = moment(ms)
    if (longitude == null || longitude === '') return { clock }
    if (!/^\d+(\.\d+)?$/.test(String(longitude)) || longitude <= 0 || longitude > 180)
      throw Error('东经度数应大于 0 且不超过 180')
    const y = Number(date.slice(0,4))
    const start = Date.UTC(y,0)
    // NOAA fractional year, including leap years. Keep full precision at boundaries.
    const g = 2*Math.PI * (ms - start - dayMs/2) / (Date.UTC(y+1,0) - start)
    const equation = 229.18 * (0.000075 + 0.001868*Math.cos(g) - 0.032077*Math.sin(g)
      - 0.014615*Math.cos(2*g) - 0.040849*Math.sin(2*g))
    const correction = 4*(Number(longitude)-120)
    return { clock, equation, correction, solar:moment(ms + (equation+correction)*60000) }
  }

  function lunarAt(t) {
    return solar.fromYmdHms(...t.date.split('-').map(Number), t.hour,t.minute,0).getLunar()
  }

  function positionsFor(palaces) {
    const names = ['命宫','兄弟','夫妻','子女','财帛','疾厄','迁移','仆役','官禄','田宅','福德','父母']
    const stars = ['紫微','天机','太阳','武曲','天同','廉贞','天府','太阴','贪狼','巨门','天相','天梁','七杀','破军']
    const complete = (actual,expected) => {
      const set = new Set(actual)
      return actual.length===expected.length && expected.every(v=>set.has(v))
    }
    if (!complete(palaces.map(p=>p.branch),[...branches]) ||
        !complete(palaces.map(p=>p.name),names) ||
        !complete(palaces.flatMap(p=>p.stars),stars))
      throw Error('十二宫、地支或十四主星不完整或重复，已停止计算')
    const one = predicate => {
      const hits = palaces.filter(predicate)
      if (hits.length !== 1) throw Error('宫位或主星定位异常，请核对命盘')
      return hits[0].branch
    }
    return [one(p=>p.name==='命宫'),one(p=>p.body),one(p=>p.name==='财帛'),
      ...['紫微','天府','武曲','太阴'].map(star => one(p=>p.stars.includes(star)))]
  }

  function chartFor(input, mode) {
    if (!['clock','solar'].includes(mode)) throw Error('请选择排盘时间口径')
    const times = birthTimes(input)
    const t = times[mode]
    if (!t) throw Error('真太阳时需要填写出生地东经度数')
    if (!['男','女'].includes(input.gender)) throw Error('请选择排盘性别')
    // Solar terms refer to absolute instants. Only day/hour use the shifted clock.
    const original = lunarAt(times.clock).getEightChar()
    const l = lunarAt(t)
    const adjusted = l.getEightChar()
    adjusted.setSect(2)
    const pillars = [original.getYear(),original.getMonth(),adjusted.getDay(),adjusted.getTime()]
    const a = astro.bySolar(t.date,t.index,input.gender,true,'zh-CN')
    const r = a.rawDates.lunarDate
    const month=(r.isLeap?-1:1)*r.lunarMonth
    if (l.getYear()!==r.lunarYear || l.getMonth()!==month || l.getDay()!==r.lunarDay) {
      const label=(y,m,d)=>y+'年'+(m<0?'闰':'')+Math.abs(m)+'月'+d+'日'
      throw Error('农历生日不一致，已停止计算。历法库 '+label(l.getYear(),l.getMonth(),l.getDay())+
        '，排盘库 '+label(r.lunarYear,month,r.lunarDay))
    }
    const palaces = a.palaces.map(p=>({
      name:p.name, branch:p.earthlyBranch, body:p.isBodyPalace, stars:p.majorStars.map(s=>s.name)
    }))
    return {mode,times,pillars,palaces,positions:positionsFor(palaces),lunar:a.lunarDate,element:a.fiveElementsClass}
  }

  function comparePillars(charts, reference) {
    const raw = reference.replace(/\s/g,'')
    if (!raw) return null
    const ref = raw.match(/../g)
    if (raw.length !== 8 || !ref.every(p=>cycle.includes(p)))
      throw Error('参考八字需为四组有效的六十甲子干支')
    return charts.map(c=>c.pillars.flatMap((p,i)=>p===ref[i]?[]:[i]))
  }
  return {birthTimes, chartFor, comparePillars, lunarAt, positionsFor, cycle, branches}
})()
if (typeof module !== 'undefined') module.exports = FolkChart
