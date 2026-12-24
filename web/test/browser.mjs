import { chromium } from "playwright-core";
import { spawn } from "node:child_process";
import fs from "node:fs";
import assert from "node:assert/strict";
import { setTimeout as pause } from "node:timers/promises";
const port = Number(process.env.TEST_PORT || 18971);
const addr = "http://127.0.0.1:" + port;
const server = spawn(
  process.env.PYTHON || "python",
  ["web/test/fixture.py", String(port)],
  { cwd: "..", stdio: "inherit", windowsHide: true },
);
let browser;
try {
  for (let i = 0; i < 90; i++) {
    await pause(400);
    if (server.exitCode !== null) throw Error("测试服务退出");
    if (
      await fetch(addr)
        .then((r) => r.ok)
        .catch(() => false)
    )
      break;
  }
  browser = await chromium.launch({
    channel: process.env.BROWSER_CHANNEL || "chrome",
    headless: true,
  });
  const page = await browser.newPage({
    viewport: { width: 1440, height: 945 },
  });
  page.setDefaultTimeout(65000);
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  const btn = (name) => page.getByRole("button", { name, exact: true });
  const text = (s) => page.getByText(s, { exact: true });
  const snap = async (name) => {
    await page.evaluate(() => window.scrollTo(0, 0));
    await pause(500);
    await page.screenshot({
      path: "../outputs/lab-ui/" + name + ".png",
      fullPage: true,
    });
  };
  await page.goto(addr);
  await page.getByLabel("访问密钥").fill("synthetic-fixture-only-".repeat(2));
  await btn("进入工作台").click();
  await btn("数据同步").click();
  await btn("同步最新数据").click();
  await page
    .getByRole("status")
    .getByText(/同步数据.*已完成/)
    .waitFor();
  await btn("开奖历史").click();
  await page.locator(".draw").first().click();
  await page.locator("dialog .balls").waitFor();
  await btn("关闭").click();
  await btn("按日历查看").click();
  await snap("history");
  await btn("重新训练").click();
  await btn("检查并确认训练").click();
  await btn("提交训练").click();
  await text("创建训练版本").waitFor();
  const boxes = page.locator(".choice input");
  await boxes.nth(0).check();
  await boxes.nth(2).check();
  await page.getByText(/已跳过 1 期/).waitFor();
  await btn("调整因子与高级参数").click();
  await page.getByLabel("近5期频率", { exact: true }).uncheck();
  await btn("完成").click();
  await snap("train");
  await page.setViewportSize({ width: 390, height: 844 });
  await snap("mobile");
  assert.equal(
    await page.evaluate(() => document.documentElement.scrollWidth),
    390,
  );
  await btn("检查并确认训练").click();
  await btn("提交训练").click();
  await page.getByText(/模型训练.*已完成.*R/).waitFor();
  await page.setViewportSize({ width: 1440, height: 960 });
  await btn("版本与评估").click();
  await page.locator(".chart canvas").waitFor();
  await snap("versions");
  await page.getByRole("button", { name: /评估预留期/ }).click();
  await btn("确认评估").click();
  await page.getByText(/预留期评估.*已完成/).waitFor();
  await page.getByLabel("左侧版本").selectOption("B0");
  await page.getByRole("button", { name: "评估预留期 · B0" }).click();
  await btn("确认评估").click();
  await page.getByText(/预留期评估.*已完成.*B0/).waitFor();
  await page.getByLabel("左侧版本").selectOption("R3");
  await page.locator(".chart canvas").waitFor();
  await page.getByText(/共 6 期可回放/).waitFor();
  await btn("切换到此版").click();
  await btn("研究概览").click();
  await btn("严格核验").click();
  await btn("核验并生成预测").click();
  await page.getByText(/当时未能核实在售期/).waitFor();
  assert.equal(await btn("重试").count(), 0);
  await btn("研究模拟").click();
  await btn("生成模拟结果").click();
  await page.getByText(/研究模拟 · 未核验期号 · R3/).waitFor();
  await page.locator(".chart canvas").waitFor();
  assert.equal(await page.getByRole("button", { name: / · .*%/ }).count(), 5);
  await btn("严格核验").click();
  await text("尚未生成当前期预测").waitFor();
  await btn("研究模拟").click();
  await snap("home");
  await page.setViewportSize({ width: 390, height: 844 });
  await snap("simulation-mobile");
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 390);
  assert.deepEqual(errors, []);
  console.log("Synthetic browser flow passed");
} finally {
  await browser?.close();
  server.kill();
}
