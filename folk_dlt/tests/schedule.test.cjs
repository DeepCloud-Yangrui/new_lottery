const {test} = require('node:test')
const assert = require('node:assert/strict')
const {dayStatus,calendar}=require('../schedule')
const day=(d,cal=calendar)=>dayStatus(Date.parse(d+'T06:30:00Z'),cal)
test('北京时间零点切换，不受系统时区影响',()=>{
  const a=dayStatus(Date.parse('2026-12-21T15:59:59Z'))
  const b=dayStatus(Date.parse('2026-12-21T16:00:00Z'))
  assert.deepEqual([a.date,a.status],['2026-12-21','manual'])
  assert.deepEqual([b.date,b.status,b.next],['2026-12-22','off','2026-12-23'])
  for(const d of ['2026-12-23','2026-12-26','2027-01-02']){
    assert.equal(day(d).status,'manual')
    assert.equal(day(d).issue,null)
  }
})
test('休市公告优先于星期，跳过已知休市候选日',()=>{
  assert.equal(day('2027-02-06').status,'closed')
  assert.equal(day('2027-02-06').next,'2027-02-15')
  assert.equal(day('2027-10-04').status,'closed')
  assert.equal(day('2026-12-21',null).status,'manual')
})
test('调期、公告冲突、覆盖过期',()=>{
  const row={date:'2026-12-22',status:'open',issue:'示例期',source:'合成公告'}
  const cal={...calendar,rows:[row]}
  assert.equal(day(row.date,cal).issue,row.issue)
  assert.equal(day(row.date,cal).status,'open')
  assert.equal(day(row.date,{...cal,rows:[row,{...row,status:'closed'}]}).status,'conflict')
  assert.equal(day(row.date,{...cal,rows:[row,{...row,issue:'另一示例'}]}).status,'conflict')
  assert.equal(day(row.date,{...cal,end:'2026-12-21'}).status,'off')
  assert.equal(day('2027-05-03').expired,true)
})
