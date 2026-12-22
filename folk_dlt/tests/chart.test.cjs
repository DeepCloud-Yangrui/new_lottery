const test = require('node:test')
const assert = require('node:assert/strict')
const { birthTimes, chartFor, comparePillars } = require('../chart')
const sample = { date: '2000-08-16', time: '04:00', gender: '女' }

test('公开样例 · 四柱与十二宫', () => {
  const c = chartFor(sample, 'clock')
  assert.deepEqual(c.pillars, ['庚辰','甲申','丙午','庚寅'])
  assert.deepEqual(c.positions, ['午','戌','寅','午','戌','寅','亥'])
  assert.equal(c.element, '木三局')
  assert.deepEqual(c.palaces.map(p => p.branch + p.stars.join('')), [
    '寅武曲天相','卯太阳天梁','辰七杀','巳天机','午紫微','未',
    '申破军','酉','戌廉贞天府','亥太阴','子贪狼','丑天同巨门'
  ])
})
test('合成经度跨时辰、闰年跨日、临界提醒', () => {
  const input = {...sample, time:'09:20', longitude:105}
  const t = birthTimes(input)
  assert.equal(t.correction, -60)
  assert.ok(t.equation < -3 && t.equation > -6)
  assert.equal(t.solar.hour, 8)
  assert.equal(chartFor(input,'solar').pillars[3], '壬辰')
  assert.equal(chartFor(input,'clock').pillars[3], '癸巳')
  const prev = birthTimes({...input, date:'2000-03-01', time:'00:25'}).solar
  assert.equal(prev.date,'2000-02-29')
  assert.deepEqual(birthTimes({...input,time:'09:01'}).clock.near, ['辰','巳'])
  assert.equal(birthTimes({...input,time:'12:58'}).solar.near, null)
  const late = chartFor({...sample,time:'23:59'}, 'clock')
  assert.equal(late.pillars[2], '丙午')
  assert.equal(late.pillars[3][1], '子')
})
test('立春交节前后用同一出生瞬间判断年月，太阳时只修正日时', () => {
  for (const [time, pair] of [['16:20','癸卯乙丑'],['16:30','甲辰丙寅']]) {
    const input={...sample,date:'2024-02-04',time,longitude:105}
    for(const mode of ['clock','solar'])
      assert.equal(chartFor(input,mode).pillars.slice(0,2).join(''),pair)
  }
})
test('闰月十五和十六使用不同命宫，保留原始农历生日', () => {
  const [a,b]=['2025-08-08','2025-08-09'].map(date => chartFor({...sample,date},'clock'))
  assert.match(a.lunar,/闰六月十五/)
  assert.match(b.lunar,/闰六月十六/)
  assert.notEqual(a.positions[0],b.positions[0])
})
test('拒绝无效日期、时分、经度、未知模式、未来时间', () => {
  for (const patch of [{date:'2001-02-29'},{date:'2100-02-01'},{time:'24:00'},{time:'1:5'},{longitude:190},{longitude:'0x20'}])
    assert.throws(()=>birthTimes({...sample,...patch}))
  assert.throws(()=>chartFor(sample,'solar'),/经度/)
  assert.throws(()=>chartFor(sample,'unknown'))
  assert.throws(()=>chartFor({...sample,gender:''},'clock'))
})
test('参考八字只用于逐柱比对，支持空白、单一、两者或均不匹配',()=>{
  const a=chartFor(sample,'clock'), b=chartFor({...sample,longitude:100,time:'03:20'},'solar')
  assert.deepEqual(comparePillars([a,b], ''),null)
  assert.deepEqual(comparePillars([a,b], a.pillars.join(' ')),[[],[3]])
  assert.deepEqual(comparePillars([a,b], b.pillars.join('')),[[3],[]])
  assert.deepEqual(comparePillars([a,a],a.pillars.join('')), [[],[]])
  assert.deepEqual(comparePillars([a,b],'甲子甲子丙午甲子'),[[0,1,3],[0,1,3]])
  assert.throws(()=>comparePillars([a],'甲丑乙丑丙寅丁卯'),/六十甲子/)
})
test('历法冲突时列出原始农历年、月、日及闰月标志',()=>{
  const {Solar} = require('../vendor/lunar')
  const actual=Solar.fromYmdHms
  const l=actual(2000,8,16,4,0,0).getLunar()
  try {
    Solar.fromYmdHms=()=>({getLunar:()=>({...l,getMonth:()=>-7})})
    assert.throws(()=>chartFor(sample,'clock'),/历法库 2000年闰7月17日.*排盘库 2000年7月17日/)
  } finally { Solar.fromYmdHms=actual }
})
