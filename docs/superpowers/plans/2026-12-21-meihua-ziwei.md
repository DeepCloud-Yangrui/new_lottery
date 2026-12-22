# 一日一卦 · 离线自动排盘实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**目标**　让用户在本地核对两种出生时间口径，按选定的四柱与本命盘生成可逐步复算的开奖日 5+2 民俗模拟。

**架构**　独立目录 `folk_dlt/` 内提供双击打开的 HTML 和本地脚本。排盘、卦象、取数和日程使用纯函数，界面只管理输入与显示。运行时无服务器、网络请求和持久存储。

**技术**　浏览器原生 HTML、CSS、JavaScript，离线分发 lunar-javascript 和 iztro。开发时用 Node.js 24 的内置测试框架，记录依赖版本、许可证与文件校验值。

**设计**　[自动排盘与七步取数](../specs/2026-12-21-meihua-ziwei-design.md)

## 全局约束

- 个人生辰、经度和对照八字只在页面内存中使用。样例只用设计稿的公开资料或合成数据。
- 东八区，夏令时关闭。出生时刻可切换北京时间与近似真太阳时，开奖日按北京时间 12:00 起卦。晚子时归当日，闰月十五及之前按本月、此后按次月排紫微。
- 仅在当天手动模拟一组，前区 01–35 取 5，后区 01–12 取 2。保留「仅供民俗娱乐，不作为购彩依据」。不接入购彩、计奖、定时任务、部署、已有模型或前瞻记录。

## 重点复核

1. 经度修正跨时辰或跨日，节气边界仍按同一出生瞬间判定。
2. 两套盘都与参考不符时，不能拼接或自动覆盖。
3. 分区排序后同号仍能指向各自的取数步骤。
4. 休市、临时调期、日程过期和北京时间换日不能留下可误读的旧结果。
5. 浏览器后退、刷新和断网使用不能恢复个人资料或触发远程加载。

### 1. 本命盘核对

新增 `folk_dlt/chart.js`、`folk_dlt/vendor/` 与 `folk_dlt/tests/chart.test.cjs`。

- [x] 先写 `node --test folk_dlt/tests/chart.test.cjs`。公开样例应得庚辰、甲申、丙午、庚寅及命午身戌。合成输入覆盖东经 105° 跨时辰、跨日、闰年、交节前后、晚子时、闰月十五与十六、非法日期、缺经度、两种口径与参考的四种匹配组合。首次运行确认缺失模块失败。
- [x] 锁定并离线提供排盘库与许可证。实现 `birthTimes(input)` 返回钟表与太阳时及修正分钟数，`chartFor(input, mode)` 返回四柱、原始农历日期、十二宫与主星、命身财帛三宫地支，`comparePillars(charts, reference)` 逐柱给出差异。检查修正前后的范围及两库历法一致性。
- [x] 重跑本组测试，逐宫核对公开样例。检查出生时间校正没有改动交节瞬间。

### 2. 起卦与 5+2 推演

新增 `folk_dlt/numbers.js` 与 `folk_dlt/tests/numbers.test.cjs`。

- [x] 先用 `node --test folk_dlt/tests/numbers.test.cjs` 验证缺失模块失败。断言样例上离下兑、四爻动、变艮上兑下，七步依次取 23、21、08、06、09、05、03。覆盖整除、六个动爻、跨区同号与取数后排序。
- [x] 实现 `cast(date)` 给出农历、上下卦、动爻和变卦，`derive(chart, date)` 按设计第 5 节返回分区升序号码和带区名、原始位置、算式、剩余列表的七步记录。缺星或宫位冲突时报错。
- [x] 重跑本组，核对每个位置和每个加数，确认复算一致。

### 3. 当日日程

新增 `folk_dlt/schedule.js` 与 `folk_dlt/tests/schedule.test.cjs`。

- [x] 先运行 `node --test folk_dlt/tests/schedule.test.cjs` 确认失败。固定时钟覆盖北京时间零点前后一秒、周一三六、休市、调期、冲突和过期。
- [x] 实现 `dayStatus(now, calendar)`，返回北京时间日期、状态、公告依据和可选期号。逐日核对发布当月及次月现有公告，缺证据的常规日保留手动核对提示。不得猜测期号。
- [x] 重跑本组，在不同设备时区下核对相同瞬间的状态一致。

### 4. 离线页面与交付验收

新增 `folk_dlt/index.html`、`style.css`、`app.js`、`README.md` 与 `tests/ui.test.cjs`，各路径均相对 `folk_dlt/`。

- [x] 先为离线资源、清除、切换口径、换日和公开样例隔离写检查，运行 `node --test folk_dlt/tests/ui.test.cjs` 确认失败。
- [x] 依次接入资料输入、时间对照、四柱核盘、十二宫视图、当日卦象和逐号解释。页面加载、修改、跨日、清除和历史恢复均按设计清理状态。提供独立的公开样例入口和启动说明。
- [x] 运行 `node --test folk_dlt/tests/*.test.cjs` 和 `python -m pytest tests/ -q`。断网打开本地文件，以桌面和窄屏核查排盘、换日、清空、后退和错误提示。对照公开样例，确认所有脚本来自本地，未写入个人资料。
