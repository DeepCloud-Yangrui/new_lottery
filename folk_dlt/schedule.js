'use strict'

const FolkSchedule = (() => {
  const calendar = {
    checked:'2026-12-21', start:'2026-12-01', end:'2027-01-31',
    // Positive evidence for specific dates only. The weekday rule never supplies an issue.
    rows:[],
    closures:[
      {year:2026,source:'https://www.mof.gov.cn/gp/xxgkml/zhs/202512/t20251225_3980248.htm',
        intervals:[['02-14','02-23'],['10-01','10-04']]},
      {year:2027,source:'https://zhs.mof.gov.cn/zhengcefabu/202612/t20261210_4006271.htm',
        intervals:[['02-04','02-13'],['10-01','10-04']]}
    ]
  }
  function lookup(t,cal) {
    const date=t.toISOString().slice(0,10)
    const expired=!cal || date<cal.start || date>cal.end
    const rows=expired?[]:cal.rows.filter(r=>r.date===date)
    // Published closures remain binding even after the short issue list expires.
    for (const c of cal?.closures || []) {
      if (c.year===t.getUTCFullYear() && c.intervals.some(([s,e])=>date.slice(5)>=s && date.slice(5)<=e))
        rows.push({status:'closed',source:c.source})
    }
    const issues=new Set(rows.map(r=>r.issue).filter(Boolean))
    const weekday=t.getUTCDay()
    let status=[1,3,6].includes(weekday)?'manual':'off'
    if (rows.length) status=rows[0].status
    if (rows.some(r=>r.status!==status) || issues.size>1) status='conflict'
    return {date,weekday,expired,status,issue:status==='open'?[...issues][0]||null:null,
      sources:rows.map(r=>r.source)}
  }
  function dayStatus(now=Date.now(),cal=calendar) {
    const t=new Date(Number(now)+8*3600000)
    const current=lookup(t,cal)
    for(let i=0;i<366;i++){
      t.setUTCDate(t.getUTCDate()+1)
      const r=lookup(t,cal)
      if (r.status==='manual'||r.status==='open') return {...current,next:r.date}
    }
    return {...current,next:null}
  }
  return {calendar,dayStatus}
})()
if(typeof module !== 'undefined') module.exports=FolkSchedule
