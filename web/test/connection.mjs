// Explicit opt-in, read-only deployment check. This never submits a server job.
import { chromium } from "playwright-core";
import { spawn } from "node:child_process";
import { createInterface } from "node:readline";
import assert from "node:assert/strict";
import fs from "node:fs";
if (process.env.DLT_VERIFY_LINKS !== "1")
  throw Error("仅在已配置的个人工作站显式开启此项检查");
const py = String.raw`
from scripts.v11_connect import *
import sys
m=Manager(profile())
srv=LocalServer(m,port=0)
print(srv.new_link(),flush=True)
threading.Thread(target=lambda: (sys.stdin.readline(),srv.shutdown()),daemon=True).start()
serve(srv,launch=False)
`;
const proc = spawn(
  process.env.PYTHON || "python",
  ["-B", "-X", "utf8", "-c", py],
  { cwd: "..", stdio: ["pipe", "pipe", "inherit"], windowsHide: true },
);
let browser;
try {
  const lines = createInterface({ input: proc.stdout });
  const link = (await lines[Symbol.asyncIterator]().next()).value;
  if (!link?.startsWith("http://127.0.0.1:")) throw Error("无法启动验证环境");
  browser = await chromium.launch({
    channel: process.env.BROWSER_CHANNEL || "chrome",
    headless: true,
  });
  const page = await browser.newPage({
    viewport: { width: 1240, height: 820 },
  });
  const problems = [];
  page.on("pageerror", (e) => problems.push(e.name));
  page.on("request", (r) => {
    if (r.url().includes("/api/") && r.method() !== "GET")
      problems.push("Unexpected write");
  });
  page.setDefaultTimeout(95000);
  const btn = (name) => page.getByRole("button", { name, exact: true });
  const screenshot = (name) =>
    page.screenshot({
      path: "../outputs/lab-ui/" + name + ".png",
      fullPage: true,
    });
  fs.mkdirSync("../outputs/lab-ui", { recursive: true });
  await page.goto(link);
  await btn("进入研究台").waitFor();
  assert(!page.url().includes("#"));
  console.log("auto", await page.locator(".flow strong").nth(1).textContent());
  await screenshot("connection");
  await page.setViewportSize({ width: 390, height: 844 });
  await screenshot("connection-mobile");
  assert.equal(
    await page.evaluate(() => document.documentElement.scrollWidth),
    390,
  );
  await page.setViewportSize({ width: 1240, height: 820 });
  await btn("进入研究台").click();
  await btn("研究概览").waitFor();
  await page.locator(".bar .routeBadge:not(.lost)").waitFor();
  await screenshot("connected-home");
  await page.locator(".routeBadge").click();
  for (const [mode, caption] of [
    ["Tailscale", "Tailscale"],
    ["UU", "UU 远程"],
  ]) {
    await btn("进入研究台").waitFor();
    await page.getByRole("button", { name: new RegExp("^" + caption) }).click();
    await btn("切换通道").click();
    await btn("进入研究台").waitFor();
    assert.equal(await page.locator(".flow strong").nth(1).textContent(), mode);
    console.log(mode, "verified");
  }
  await btn("断开").click();
  await btn("立即连接").waitFor();
  await btn("退出启动器").click();
  await page.getByText("本机连接已关闭").waitFor();
  assert.deepEqual(problems, []);
  console.log("PASS live connection center + read-only dashboard");
} finally {
  await browser?.close();
  proc.stdin.end();
}
