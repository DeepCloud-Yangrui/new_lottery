const test = require('node:test')
const assert = require('node:assert/strict')
const {chartFor} = require('../chart')
const {cast,derive,wrap} = require('../numbers')
const c = chartFor({date:'2000-08-16', time:'04:00',gender:'女'},'clock')
const d = '2025-11-01'
test('本卦、四爻动、变卦、七步原始记录及展示顺序',()=>{
  const r = derive(c,d)
  assert.deepEqual([r.gua.name,r.gua.line,r.gua.changed],['火泽睽',4,'山泽损'])
  assert.deepEqual(r.steps.map(s=>s.total), [20251128,20251135,20251151,20251142,20251222,20251181,20251157])
  assert.deepEqual(r.steps.map(s=>s.index), [23,21,8,6,7,5,3])
  assert.deepEqual(r.steps.map(s=>s.value), [23,21,8,6,9,5,3])
  assert.deepEqual(r.front,[6,8,9,21,23])
  assert.deepEqual(r.back,[3,5])
  assert.deepEqual(r.steps[4].remaining.slice(0,7),[1,2,3,4,5,7,9])
  assert.deepEqual(r,derive(c,d))
})
test('六爻自下而上、整除、跨区同号、组内不重复',()=>{
  assert.equal(wrap(16,8),8)
  const lines=new Set()
  let cross=false
  for(let day=1; day<=28; day++){
    const date='2025-11-'+String(day).padStart(2,'0')
    const g=cast(date)
    lines.add(g.line)
    assert.deepEqual(g.bits.map((b,i)=>i===g.line-1?1-b:b),g.after)
    const r=derive(c,date)
    for(const [zone,values,limit,n] of [['前区',r.front,35,5],['后区',r.back,12,2]]){
      assert.equal(new Set(values).size,n)
      for(const v of values){
        assert.ok(v>=1 && v<=limit)
        assert.equal(r.steps.filter(s=>s.zone===zone && s.value===v).length,1)
      }
    }
    if(r.back.some(b=>r.front.includes(b))) cross=true
  }
  assert.equal(lines.size,6)
  assert.ok(cross)
})
test('缺星、重复落宫或非法日期时停止',()=>{
  assert.throws(()=>derive({...c,palaces:c.palaces.map(p=>({...p,stars:[]}))},d))
  assert.throws(()=>derive({...c,palaces:[...c.palaces,c.palaces[0]]},d))
  assert.throws(()=>cast('2025-02-30'))
})
test('农历年支按春节切换，闰月按同月号',()=>{
  assert.equal(cast('2024-02-09').yearBranch,'卯')
  assert.equal(cast('2024-02-10').yearBranch,'辰')
  assert.equal(cast('2025-08-09').month,6)
})
test('十二宫必须齐全，宫名地支和主星须唯一',()=>{
  for (const mutate of [
    ps=>ps.splice(5,1), ps=>ps[4].branch='', ps=>ps[4].branch='申',
    ps=>ps[5].name=ps[6].name, ps=>ps[5].name='未知',
    ps=>ps[4].stars.push('紫微'), ps=>ps[0].body=true
  ]){
    const chart=structuredClone(c)
    mutate(chart.palaces)
    assert.throws(()=>derive(chart,d),/宫|星/)
  }
})
