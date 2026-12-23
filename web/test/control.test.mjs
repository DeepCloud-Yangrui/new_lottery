import test from "node:test";
import assert from "node:assert/strict";
import { preview, dependent, includesDate } from "../src/control.mjs";
const dates = [1, 2, 3, 4]
  .map((issue) => ({ issue, day: "2026-11-0" + issue }))
  .reverse();
test("跳过的早期记录不进入测试", () => {
  let plan = preview(dates, [1, 3]);
  assert.deepEqual(
    plan.remaining.map((r) => r.issue),
    [4],
  );
  assert.equal(plan.affected, 1);
  assert.equal(preview(dates, []).remaining.length, 4);
  assert.equal(preview(dates, [4]).remaining.length, 0);
});
test("隐藏因子关闭相应的交互", () =>
  assert.deepEqual(
    dependent(
      [1, 2],
      [
        [1, 2],
        [2, 3],
      ],
      [0, 1],
    ),
    [0],
  ));
test("日期和期号交集", () =>
  assert.equal(
    dates.filter((r) => includesDate(r, "3", "2026-11-02", "2026-11-03"))
      .length,
    1,
  ));
