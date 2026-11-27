#!/usr/bin/env node
// SPDX-License-Identifier: Apache-2.0
//
// check_page.mjs -- 用无头浏览器把打包好的页面从头到尾"看"一遍
//                   The automated look at the built page in a headless browser
//
// [中文]
//   打开 bundle.html，像一个人那样用它，再检查下面这些事；任何一件不成立就说出是哪一件，并以退出码 1 结束：
//     1. 外壳：顶栏不透明，有名称、成熟度徽标、三个模式、一个语言开关和一个主题开关；页脚有许可证
//        第 2.12 条的说明（概括该条的意思：未经 NVIDIA 事先书面许可，不得向第三方分发或披露它的性能、
//        基准、精度或功能数据）和数据出处；"样例数据"横幅出现与否和页脚写的数据来源一致；
//     2. 工作台在 1440x900 和 1920x1080 上不需要滚动页面：项目列表里的每一行都点一遍，舞台的每一块都放得下，
//        每个选择都有一句由数据算出来的话，页面上没有 NaN / undefined；
//     3. 每个三维视图都画出来了（--gl none 时：每个视图都用文字说明为什么画不出来）；浏览器提供 WebGL
//        而有视图启动失败，就算不成立，一个视图都没启动时也一样；
//     4. 页面上的数字自洽：每个体系卡片上的 ON ÷ OFF 等于同一张卡片上印出来的两个 ns/day 相除；
//     5. 验证面板不撒谎：标了 PASS 的行一定有测到的数值；
//     6. 真实的输入事件：拖动旋转三维视图（比赛里拖一个视图，另一个跟着转），拖动播放条和 λ 滑块，
//        点热力学循环上的箭头切换腿，空格 / Home / End / 方向键，项目列表里的上下键；
//     7. 下载：PDB、PNG、CSV、JSON 四个文件真的落到磁盘上，内容像它该有的样子；
//     8. 演示的七幕每一幕都有一句话，第 1 幕和第 5 幕里装着工作台的三维视图；Esc 回到工作台；
//     9. 报告的九节都在、都画出来了，只在自己的区域里滚动；
//    10. 全程没有一处"未能绘制"，控制台没有错误、警告和未捕获的异常。
//   此外还有：静止时不再请求动画帧；炼金变换的标签不压在原子上，溶剂支里它的引线落在一个看得见的原子上；
//   小图表里的每一段文字都在图内（六位数的刻度、另一种语言的坐标轴标题也一样）；标题面板里带标记的范围
//   一定带着警示符号；CSV 每一行都带着这次测量的标记；较小的窗口、中文页面、打印版式。完整的清单在 README 里。
//   加 --shots DIR 时把看到的每一屏存成图片：工作台的每一类选择、演示的每一幕、报告的每一节，
//   深色 / 浅色、中文 / 英文、1440x900 / 1920x1080 各一张。
//   默认用软件渲染（SwiftShader，在 CPU 上画），不碰 GPU；--gl gpu 改用硬件 WebGL，--gl none 关掉 WebGL。
//   只需要 Node 22 以上和一个 Chrome / Chromium / Edge（环境变量 CHROME 可以指定路径）。没有别的依赖。
//   用任何一次完整的运行构建出来的页面都能检查：正式结果、run_all.sh --quick 的结果（只有两个参照体系，
//   没有基准蛋白）、合成样例。浏览器启动时不给它网络（页面本来就不需要）；它的配置目录和下载目录建在
//   系统临时目录里，检查结束时删掉，失败或被打断时也一样（下载下来的是页面导出的结果）。
//   退出码：0 全部成立；1 有一项不成立；2 没法开始（Node 太旧、找不到浏览器、找不到页面）。
//
// [English]
//   Opens bundle.html, uses it the way a person would, and checks the following; if one does not
//   hold it says which and exits with 1:
//     1. the shell: an opaque top bar with the name, the maturity badge, the three modes, one
//        language switch and one theme switch; the licence note (section 2.12, summed
//        up: performance, benchmark, accuracy or functionality data must not be
//        distributed or disclosed to third parties without NVIDIA's prior written permission)
//        and the provenance of the data in the footer; the "sample data" banner is there exactly
//        when the footer says the data is a sample;
//     2. the workbench needs no page scroll at 1440x900 and 1920x1080: every row of the project
//        list is clicked, every block of the stage fits, every selection states a sentence
//        computed from the data, and no text reads NaN or undefined;
//     3. every 3D view is drawn (with --gl none: every view says in words why it is not); a
//        browser that offers WebGL and a view that fails to start is a failure, also when no
//        view at all starts;
//     4. the numbers agree with each other: on every system card, ON / OFF is the quotient of
//        the two ns/day values printed on the same card, to the precision they are printed with;
//     5. the validation panel does not lie: a row marked PASS has a measured value;
//     6. real input events: a drag turns a 3D view (in the race a drag in one view turns the
//        other too), the scrubber and the lambda slider are dragged, an arrow of the thermodynamic
//        cycle switches the leg, space / Home / End / arrows, up / down in the project list;
//     7. the downloads: PDB, PNG, CSV and JSON really arrive on disk and look like what they are;
//     8. each of the seven scenes of the story states a sentence, scenes 1 and 5 hold the
//        workbench's 3D views, and Escape returns to the workbench;
//     9. the nine sections of the report are there and drawn, and the report scrolls inside its
//        own area only;
//    10. nothing anywhere says "not drawn", and the console has no error, warning or exception.
//   Beyond these: no animation frame at rest, and playback that stops in a hidden document; the
//   label of the alchemical change off its atoms,
//   and on the solvent leg its leader on an atom that can be seen; every text of a small chart
//   inside its drawing (a tick label of six digits, an axis title in the other language); no
//   flagged range in the headline panel without the warning sign; the marks of a run on every row
//   of its CSV; smaller windows, the page in Chinese, the print layout. The README has the list.
//   With --shots DIR every screen that is looked at is saved: each kind of selection of the
//   workbench, each scene of the story, each section of the report, in dark and light, Chinese
//   and English, at 1440x900 and 1920x1080.
//   Software rendering (SwiftShader, on the CPU) by default, so the GPU is never touched; --gl gpu
//   uses hardware WebGL instead, --gl none switches WebGL off.
//   Needs Node 22 or newer and a Chrome / Chromium / Edge (CHROME in the environment can name
//   it). No other dependency.
//   A page built from any complete run can be checked: the final results, the results of
//   run_all.sh --quick (two reference systems and no benchmark protein), the synthetic sample.
//   The browser is started without a network (the page needs none); its profile and the folder
//   its downloads arrive in are made in the system's temporary directory and removed when the
//   check ends, also when it fails or is interrupted (the downloads are exports of the results).
//   Exit code: 0 everything holds; 1 something does not; 2 the check could not start (a Node.js
//   that is too old, no browser, no page).
//
// 用法 / usage:
//   node scripts/check_page.mjs                       # ./bundle.html, software GL
//   node scripts/check_page.mjs [PAGE.html] [--gl gpu|software|none] [--shots DIR] [--quick]
//     --shots DIR   save a picture of every screen that is looked at
//     --quick       one theme, one language, one size (a fast check after a small change)
//     --gpu         the same as --gl gpu
import { spawn } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

// The driver below speaks to the browser over the WebSocket that Node has built in from version 22 on.
if (typeof WebSocket === "undefined" || Number(process.versions.node.split(".")[0]) < 22) {
  console.error(`check_page: Node.js 22 or newer is needed (found ${process.version}); nothing was checked.`);
  process.exit(2);
}

const here = dirname(fileURLToPath(import.meta.url));
const args = process.argv.slice(2);
const option = (name) => {
  const at = args.indexOf(name);
  return at >= 0 ? args[at + 1] : null;
};
const valued = new Set(["--shots", "--gl"]);
const positional = args.filter((arg, index) => !arg.startsWith("--") && !valued.has(args[index - 1]));
const shots = option("--shots") ? resolve(option("--shots")) : null;
const quick = args.includes("--quick");
const glMode = args.includes("--gpu") ? "gpu" : (option("--gl") ?? "software");
if (!["gpu", "software", "none"].includes(glMode)) {
  console.error(`check_page: --gl must be gpu, software or none (got "${glMode}")`);
  process.exit(2);
}
const bundle = resolve(positional[0] ?? join(here, "..", "bundle.html"));
if (!existsSync(bundle)) {
  console.error(`check_page: ${bundle} does not exist; build it first (bash build.sh)`);
  process.exit(2);
}

const CHROME = [
  process.env.CHROME,
  "C:/Program Files/Google/Chrome/Application/chrome.exe",
  "C:/Program Files (x86)/Google/Chrome/Application/chrome.exe",
  "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
  "/usr/bin/google-chrome",
  "/usr/bin/chromium",
  "/usr/bin/chromium-browser",
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
].find((path) => path && existsSync(path));
if (!CHROME) {
  console.error("check_page: no Chrome, Chromium or Edge found; set CHROME to its path");
  process.exit(2);
}

// ---- a minimal DevTools-protocol driver -----------------------------------------------------------
const port = 9300 + Math.floor(Math.random() * 500);
const GL_FLAGS = {
  // on a laptop with two GPUs a browser gives a page the integrated one unless told otherwise
  gpu: ["--enable-gpu", "--use-angle=d3d11", "--ignore-gpu-blocklist", "--force_high_performance_gpu"],
  software: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"],
  none: ["--disable-gpu", "--disable-3d-apis"],
};
// The page needs no network, and the check gives the browser none: no proxy, and no host name
// resolves. A fresh profile otherwise fetches components and on-device models in the background,
// tens of megabytes of them, and with downloads allowed they land beside the files the page hands
// out. A page that did ask for something from the network would fail to get it here, and say so
// in the console, which the last check reads.
const NO_NETWORK = ["--disable-component-update", "--disable-background-networking", "--disable-sync", "--disable-default-apps", "--disable-extensions", "--no-pings", "--no-proxy-server", "--host-resolver-rules=MAP * ~NOTFOUND", "--disable-features=OptimizationGuideModelDownloading,OptimizationHintsFetching,OptimizationTargetPrediction,OptimizationHints,Translate,MediaRouter"];
// Two folders in the system's temporary directory belong to a run: the browser's profile and the
// folder the downloads arrive in (they are exports of the page's results). Both are removed when
// the run ends, however it ends: checks passed or failed, an error, Ctrl-C.
const profile = mkdtempSync(join(tmpdir(), "cupo-check-"));
const downloads = mkdtempSync(join(tmpdir(), "cupo-downloads-"));
const child = spawn(CHROME, ["--headless=new", ...GL_FLAGS[glMode], "--hide-scrollbars", "--mute-audio", "--no-first-run", "--no-default-browser-check", ...NO_NETWORK, `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`, "about:blank"], { stdio: "ignore" });
const wait = (ms) => new Promise((done) => setTimeout(done, ms));
let cleaned = false;
/** Stop the browser and remove the two folders of this run. Safe to call twice; runs on every way out. */
function cleanUp() {
  if (cleaned) return;
  cleaned = true;
  try {
    child.kill();
  } catch {
    // already gone
  }
  for (const folder of [downloads, profile]) {
    try {
      // the browser's helper processes let go of the profile a moment after the browser is gone
      rmSync(folder, { recursive: true, force: true, maxRetries: 40, retryDelay: 250 });
    } catch (error) {
      console.error(`check_page: could not remove ${folder} (${error.code ?? error.message}); remove it by hand`);
    }
  }
}
process.on("exit", cleanUp);
for (const [signal, code] of [["SIGINT", 130], ["SIGTERM", 143], ["SIGHUP", 129]]) process.on(signal, () => process.exit(code));
let version = null;
for (let i = 0; i < 100 && !version; i++) {
  await wait(150);
  try {
    version = await (await fetch(`http://127.0.0.1:${port}/json/version`)).json();
  } catch {
    // not up yet
  }
}
if (!version) {
  console.error("check_page: the browser did not start");
  process.exit(2);
}
const socket = new WebSocket(version.webSocketDebuggerUrl);
await new Promise((done, fail) => {
  socket.onopen = done;
  socket.onerror = fail;
});
let nextId = 1;
const pending = new Map();
const listeners = new Set();
socket.onmessage = (event) => {
  const message = JSON.parse(event.data);
  if (message.id && pending.has(message.id)) {
    const { done, fail } = pending.get(message.id);
    pending.delete(message.id);
    if (message.error) fail(new Error(message.error.message));
    else done(message.result);
  } else for (const listener of listeners) listener(message);
};
const call = (method, params = {}, sessionId) =>
  new Promise((done, fail) => {
    const id = nextId++;
    pending.set(id, { done, fail });
    socket.send(JSON.stringify({ id, method, params, sessionId }));
  });

/** Messages of the browser itself that say nothing about the page: software GL reading pixels back is slow, and says so. */
const NOT_OURS = [/GPU stall due to ReadPixels/, /GL Driver Message/];

async function openPage(width, height) {
  const { targetId } = await call("Target.createTarget", { url: "about:blank" });
  const { sessionId } = await call("Target.attachToTarget", { targetId, flatten: true });
  const send = (method, params) => call(method, params, sessionId);
  const problems = [];
  const report = (text) => {
    if (!NOT_OURS.some((pattern) => pattern.test(text))) problems.push(text);
  };
  listeners.add((message) => {
    if (message.sessionId !== sessionId) return;
    if (message.method === "Runtime.exceptionThrown") report(`exception: ${message.params.exceptionDetails.exception?.description ?? message.params.exceptionDetails.text}`);
    if (message.method === "Runtime.consoleAPICalled" && (message.params.type === "error" || message.params.type === "warning")) {
      report(`console.${message.params.type}: ${message.params.args.map((a) => a.value ?? a.description ?? "").join(" ").slice(0, 400)}`);
    }
    // what the browser logs on the page's behalf: a failed request, a WebGL error, a violated policy
    if (message.method === "Log.entryAdded" && (message.params.entry.level === "error" || message.params.entry.level === "warning")) report(`browser ${message.params.entry.level}: ${message.params.entry.text.slice(0, 400)}`);
  });
  await send("Page.enable");
  await send("Runtime.enable");
  await send("Log.enable");
  // Counters for the idle check, installed before any script of the page runs: every animation-frame
  // callback that is executed and every WebGL draw call. A page at rest must add to neither.
  await send("Page.addScriptToEvaluateOnNewDocument", {
    source: `(() => {
      const counts = (window.__idle = { frames: 0, draws: 0 });
      const raf = window.requestAnimationFrame.bind(window);
      window.requestAnimationFrame = (callback) => raf((time) => { counts.frames++; callback(time); });
      for (const Context of [window.WebGL2RenderingContext, window.WebGLRenderingContext]) {
        if (!Context) continue;
        for (const name of ["drawArrays", "drawElements", "drawArraysInstanced", "drawElementsInstanced", "drawRangeElements"]) {
          const original = Context.prototype[name];
          if (typeof original !== "function") continue;
          Context.prototype[name] = function (...args) { counts.draws++; return original.apply(this, args); };
        }
      }
    })();`,
  });
  await call("Browser.setDownloadBehavior", { behavior: "allow", downloadPath: downloads, eventsEnabled: false });
  const resize = (w, h) => send("Emulation.setDeviceMetricsOverride", { width: w, height: h, deviceScaleFactor: 1, mobile: false });
  await resize(width, height);
  const evaluate = async (expression) => {
    const { result, exceptionDetails } = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
    if (exceptionDetails) throw new Error(exceptionDetails.exception?.description ?? exceptionDetails.text);
    return result.value;
  };
  const goto = async (query = "") => {
    const all = [query, "autoplay=0"].filter(Boolean).join("&");
    await send("Page.navigate", { url: `${pathToFileURL(bundle).href}?${all}` });
    for (let i = 0; i < 300; i++) {
      await wait(100);
      try {
        if ((await evaluate("document.readyState === 'complete' && !!document.querySelector('.app')")) === true) break;
      } catch {
        // the document is being replaced
      }
    }
    await evaluate("document.fonts.ready.then(() => true)");
    await wait(250);
  };
  const key = async (name, code, keyCode) => {
    const base = { key: name, code, windowsVirtualKeyCode: keyCode, nativeVirtualKeyCode: keyCode };
    await send("Input.dispatchKeyEvent", { type: name.length === 1 ? "keyDown" : "rawKeyDown", ...base, text: name.length === 1 ? name : undefined });
    await send("Input.dispatchKeyEvent", { type: "keyUp", ...base });
    await wait(140);
  };
  const boxOf = (selector) => evaluate(`(() => { const e = document.querySelector(${JSON.stringify(selector)}); if (!e) return null; e.scrollIntoView({ block: "nearest" }); const r = e.getBoundingClientRect(); return { x: r.left, y: r.top, w: r.width, h: r.height }; })()`);
  const click = async (selector) => {
    const box = await boxOf(selector);
    if (!box) return false;
    const [x, y] = [box.x + box.w / 2, box.y + box.h / 2];
    await send("Input.dispatchMouseEvent", { type: "mousePressed", x, y, button: "left", clickCount: 1 });
    await send("Input.dispatchMouseEvent", { type: "mouseReleased", x, y, button: "left", clickCount: 1 });
    await wait(160);
    return true;
  };
  /** A real drag with the left button: press, move in steps, release. */
  const drag = async (x0, y0, x1, y1, steps = 14) => {
    await send("Input.dispatchMouseEvent", { type: "mouseMoved", x: x0, y: y0 });
    await send("Input.dispatchMouseEvent", { type: "mousePressed", x: x0, y: y0, button: "left", clickCount: 1 });
    for (let i = 1; i <= steps; i++) {
      await send("Input.dispatchMouseEvent", { type: "mouseMoved", x: x0 + ((x1 - x0) * i) / steps, y: y0 + ((y1 - y0) * i) / steps, button: "left", buttons: 1 });
      await wait(18);
    }
    await send("Input.dispatchMouseEvent", { type: "mouseReleased", x: x1, y: y1, button: "left", clickCount: 1 });
    // the pointer leaves the view, so that no hover tooltip or highlight is part of the next picture
    await send("Input.dispatchMouseEvent", { type: "mouseMoved", x: 4, y: 4 });
    await wait(150);
  };
  /** The pixels of a box of the page, as one string that changes when the picture does. */
  const pixels = async (box) => (await send("Page.captureScreenshot", { format: "png", clip: { x: Math.round(box.x), y: Math.round(box.y), width: Math.round(box.w), height: Math.round(box.h), scale: 1 } })).data;
  const shot = async (name) => {
    if (!shots) return;
    mkdirSync(shots, { recursive: true });
    const { data } = await send("Page.captureScreenshot", { format: "png" });
    writeFileSync(join(shots, `${name.replace(/[^\w.-]+/g, "_")}.png`), Buffer.from(data, "base64"));
  };
  /** Wait until every 3D view of the page has settled: drawn, or failed with its panel. */
  const settle = async (afterMs = 0) => {
    let phases = ["timeout"];
    for (let i = 0; i < 400; i++) {
      phases = await evaluate(`[...document.querySelectorAll("[data-mol-phase]")].map((e) => e.getAttribute("data-mol-phase"))`);
      if (phases.every((phase) => phase === "ready" || phase === "failed")) break;
      phases = ["timeout"];
      await wait(150);
    }
    if (afterMs) await wait(afterMs);
    return phases;
  };
  /** A turn of the wheel over a point of the page. */
  const wheel = async (x, y, deltaY) => {
    await send("Input.dispatchMouseEvent", { type: "mouseWheel", x, y, deltaX: 0, deltaY });
    await wait(120);
  };
  /** Press and release the left button at a point, with nothing moving in between. */
  const press = async (x, y) => {
    await send("Input.dispatchMouseEvent", { type: "mouseMoved", x, y });
    await send("Input.dispatchMouseEvent", { type: "mousePressed", x, y, button: "left", clickCount: 1 });
    await send("Input.dispatchMouseEvent", { type: "mouseReleased", x, y, button: "left", clickCount: 1 });
    await send("Input.dispatchMouseEvent", { type: "mouseMoved", x: 4, y: 4 });
    await wait(160);
  };
  /** What the page did while nothing was asked of it for `ms`: animation frames run and WebGL draw calls made. */
  const idle = async (ms) => {
    await evaluate(`(() => { window.__idle.frames = 0; window.__idle.draws = 0; })()`);
    await wait(ms);
    return evaluate(`({ frames: window.__idle.frames, draws: window.__idle.draws })`);
  };
  const media = (name) => send("Emulation.setEmulatedMedia", { media: name });
  return { evaluate, goto, resize, key, click, boxOf, drag, pixels, shot, settle, wheel, press, idle, media, problems };
}

// ---- what runs inside the page --------------------------------------------------------------------

/** Text that must never be on the page, and parts that could not be drawn. */
const BAD_TEXT = `((root) => ({ bad: ((root?.innerText ?? "").match(/\\b(NaN|undefined|\\[object Object\\])\\b/g) || []).slice(0, 3), notDrawn: [...document.querySelectorAll("[data-not-drawn]")].map((e) => e.getAttribute("data-not-drawn")) }))`;

/** What the stage and the page look like right now: overflow, sizes, text that must never appear. */
const LAYOUT = `(() => {
  const centre = document.querySelector(".wb-centre");
  const view = document.querySelector(".wb-view");
  const last = centre && [...centre.querySelectorAll(".wb-charts, .wb-transport, .wb-ratebar")].pop();
  const sentence = document.querySelector("[data-sentence]");
  return {
    ...${BAD_TEXT}(document.body),
    pageScroll: Math.max(document.documentElement.scrollHeight - window.innerHeight, document.documentElement.scrollWidth - window.innerWidth),
    stageOverflow: centre && last ? Math.round(last.getBoundingClientRect().bottom - centre.getBoundingClientRect().bottom) : 0,
    viewHeight: view ? Math.round(view.getBoundingClientRect().height) : 0,
    sentence: sentence ? sentence.textContent.trim().length : 0,
    failed: [...document.querySelectorAll('[data-mol-phase="failed"]')].map((e) => e.textContent.trim().length),
  };
})()`;

/**
 * Text of the page that is still English although the page is in Chinese: every visible text node
 * with three or more Latin words. Not counted: code, commands and keys (code, pre, kbd), strings
 * quoted word for word from a result file ([data-verbatim]), the prose of the method section that
 * the page declares as staying English ([data-english-prose]), anything written as an identifier
 * (file names, paths, keys, units with a slash, tokens with a digit), and the names and
 * abbreviations a Chinese text keeps (ON, OFF, GPU, the systems, the software).
 */
const ENGLISH_LEFT = `((root) => {
  const KEEP = /^(on|off|gpu|cpu|md|fep|npt|nvt|nve|pme|mbar|rmsd|rmsf|rmse|jacs|wsl|openmm|cupotential|nvidia|rtx|ada|laptop|generation|context|contexts|prolate|mol|ns|ps|fs|day|kcal|kj|mhz|mib|gb|amu|nm|bar|min|max|se|tip|amber|openff|sage|openfe|rdkit|pymbar|numpy|linux|windows|intel|core|gen|th|demo|jit|sha|pdb|png|csv|json|lj|ch|cl|id|vs|pass|flag|fail|note|workbench|early|access|mcl|thrombin|tyk|ptp|jnk|bace|cdk|dhfr|ejm|val|leu|ile|ala|gly|ser|thr|cys|met|pro|phe|tyr|trp|his|lys|arg|asp|glu|asn|gln|home|end|esc|ctrl|shift|en|exp|fwd|rev|ewald|hamiltonian|langevin|monte|carlo|barostat|copy|command|print|story|report|table|chart|cuda|python|bash|chrome|star|angle|direct|laptop|ms|step|per|hz|compact|cufft|utc)$/i;
  const SKIP = "code, pre, kbd, script, style, [data-verbatim], [data-english-prose], [lang='en'], .sr-only, select";
  const out = [];
  const walker = document.createTreeWalker(root ?? document.body, NodeFilter.SHOW_TEXT);
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    const parent = node.parentElement;
    if (!parent || parent.closest(SKIP)) continue;
    const text = node.nodeValue.replace(/\\s+/g, " ").trim();
    if (text.length < 8) continue;
    const box = parent.getBoundingClientRect();
    if (box.width < 1 || box.height < 1 || getComputedStyle(parent).visibility === "hidden") continue;
    // identifiers are not prose: anything with an underscore, a dot, a slash or a digit inside it
    const plain = text.replace(/[\\w./:=+-]*[_./=:][\\w./:=+-]*/g, " ").replace(/\\b\\w*\\d\\w*\\b/g, " ");
    const words = (plain.match(/[A-Za-z]{2,}/g) || []).filter((word) => !KEEP.test(word));
    if (words.length >= 3) out.push(text.slice(0, 90));
  }
  return [...new Set(out)];
})`;

/** A printed wall time in seconds with half its printed step: "5.00 s", "40.0 min", "2.0 h". */
const SECONDS = `((text) => { const m = (text || "").replace(/\\u2212/g, "-").replace(/,/g, "").match(/(-?\\d+(?:\\.\\d+)?)\\s*(s|min|h)\\b/); if (!m) return null; const unit = m[2] === "h" ? 3600 : m[2] === "min" ? 60 : 1; return { value: Number(m[1]) * unit, half: (10 ** -((m[1].split(".")[1] || "").length) / 2) * unit }; })`;

/** The number in a printed value: "1,234", "567.8", "2.50×". */
const NUMBER = `((text) => { const m = (text || "").replace(/\\u2212/g, "-").replace(/,/g, "").match(/-?\\d+(?:\\.\\d+)?/); return m ? { value: Number(m[0]), step: 10 ** -((m[0].split(".")[1] || "").length) } : null; })`;

/** The system card: the two rates and the ratio, as printed. */
const CARD = `(() => {
  const number = ${NUMBER};
  const card = document.querySelector(".wb-rail-right .card");
  if (!card) return null;
  const row = [...card.querySelectorAll(".arm-table tbody tr")].find((tr) => tr.querySelector("th")?.textContent.trim() === "ns/day");
  const cells = row ? [...row.querySelectorAll("td")].map((td) => td.textContent.trim()) : [];
  const hero = card.querySelector(".card-hero-number")?.textContent.trim() ?? null;
  return { off: cells[0] ?? null, on: cells[1] ?? null, hero, parsed: [number(cells[0]), number(cells[1]), number(hero)] };
})()`;

const VALIDATION = `[...document.querySelectorAll(".val-row")].map((row) => ({ check: row.getAttribute("data-check"), verdict: row.getAttribute("data-verdict"), value: row.querySelector(".val-value")?.textContent.trim() ?? "", badge: row.querySelector(".verdict")?.textContent.trim() ?? "" }))`;

/** Every player of the page to the middle, paused: a picture then shows something in flight. */
const MID_FLIGHT = `(() => { for (const p of Object.values(window.__cupo ?? {})) { try { p.pause(); p.seek(p.duration * 0.5); } catch {} } })()`;

/** Every player of the page to its end, paused: the charts that follow a playhead are then drawn in full. */
const AT_END = `(() => { for (const p of Object.values(window.__cupo ?? {})) { try { p.pause(); p.seek(p.duration); } catch {} } })()`;

// ---- the checks -----------------------------------------------------------------------------------
const failures = [];
const fail = (what) => {
  failures.push(what);
  console.log(`FAIL  ${what}`);
};
const pass = (what) => console.log(`ok    ${what}`);
const note = (what) => console.log(`note  ${what}`);
const webgl = glMode !== "none";

try {
  const page = await openPage(1440, 900);

  // 1: the shell
  await page.goto("theme=dark&lang=en");
  await page.settle();
  if (!(await page.evaluate(`!!document.querySelector(".app")`))) {
    console.error("check_page: the page did not start (no application in the document). Is it a built page?");
    throw new Error("the page did not start");
  }
  const shell = await page.evaluate(`(() => {
    const bar = document.querySelector(".top-bar");
    return {
      bar: bar ? getComputedStyle(bar).backgroundColor : null,
      brand: document.querySelector(".brand")?.textContent.trim() ?? "",
      maturity: !!document.querySelector(".maturity"),
      modes: [...document.querySelectorAll(".mode-tab")].map((b) => ({ text: b.textContent.trim(), disabled: b.disabled, current: b.getAttribute("aria-current") === "page" })),
      footer: document.querySelector(".app-status")?.textContent ?? "",
      provenance: document.querySelector("[data-provenance]")?.textContent ?? "",
      banner: !!document.querySelector(".app-banner"),
      panes: document.querySelectorAll(".wb > *").length,
      webgl: (() => { try { const c = document.createElement("canvas"); const g = c.getContext("webgl2") || c.getContext("webgl"); if (!g) return null; const e = g.getExtension("WEBGL_debug_renderer_info"); const name = e ? g.getParameter(e.UNMASKED_RENDERER_WEBGL) : "WebGL"; g.getExtension("WEBGL_lose_context")?.loseContext(); return name; } catch { return null; } })(),
    };
  })()`);
  note(`browser: ${version.Browser}; WebGL: ${shell.webgl ?? "none"}`);
  if (webgl !== Boolean(shell.webgl)) note(`--gl ${glMode} was asked for, but the browser ${shell.webgl ? "still offers" : "offers no"} WebGL: the view checks follow what the browser does`);
  const alpha = shell.bar?.match(/rgba?\(([^)]+)\)/)?.[1].split(/[,/ ]+/).filter(Boolean)[3];
  if (shell.bar && !/^rgba\(0, 0, 0, 0\)$/.test(shell.bar) && (alpha === undefined || Number(alpha) >= 0.99)) pass(`the top bar is opaque (${shell.bar})`);
  else fail(`the top bar has no opaque background (${shell.bar})`);
  if (/cuPotential\s*Workbench/i.test(shell.brand) && shell.maturity) pass("the bar carries the name and the maturity badge");
  else fail(`the bar lacks the name or the maturity badge ("${shell.brand}", badge: ${shell.maturity})`);
  if (shell.modes.length === 3 && shell.modes[0].current && shell.modes.every((mode) => !mode.disabled)) pass(`three modes, the workbench first (${shell.modes.map((m) => m.text).join(", ")})`);
  else fail(`the mode tabs are not as expected: ${JSON.stringify(shell.modes)}`);
  if (shell.panes === 3) pass("the workbench has its three panes");
  else fail(`the workbench has ${shell.panes} panes, expected 3`);
  // the licence note draws the boundary where the licence draws it: third parties and NVIDIA's prior written permission, never a line around NVIDIA
  const boundary = /2\.12/.test(shell.footer) && /to third parties without NVIDIA's prior written permission/.test(shell.footer) && /performance, benchmark, accuracy or functionality data/.test(shell.footer);
  if (boundary && /3D: \S+/.test(shell.provenance) && /data: /.test(shell.provenance)) pass(`one footer with the licence note (section 2.12: performance, benchmark, accuracy or functionality data, no distribution or disclosure to third parties without NVIDIA's prior written permission) and the provenance ("${shell.provenance.trim()}")`);
  else fail(`the footer lacks the licence note in the expected wording or the provenance ("${shell.footer}")`);
  // the file holds every string of the page, in both languages and in every title: none of them may draw that boundary anywhere else
  const elsewhere = readFileSync(bundle, "utf8").match(/outside (of )?NVIDIA|leave NVIDIA|NVIDIA\s*(之外|以外)|带出\s*NVIDIA|对外披露/g) ?? [];
  if (elsewhere.length) fail(`the page words the licence boundary as "${[...new Set(elsewhere)].join('", "')}" (${elsewhere.length} places in the file); the licence says: to third parties without NVIDIA's prior written permission`);
  else pass("no string of the page draws the licence boundary around NVIDIA instead, in either language");
  const sample = /synthetic sample/.test(shell.footer);
  if (sample === shell.banner) pass(sample ? "sample data: the banner is on screen" : "measured data: no sample banner");
  else fail(`the footer says "${sample ? "sample" : "measured"}" but the sample banner is ${shell.banner ? "shown" : "missing"}`);

  // one language switch and one theme switch, in every mode
  for (const mode of ["workbench", "story", "report"]) {
    await page.goto(`theme=dark&lang=en&mode=${mode}`);
    await page.settle();
    const switches = await page.evaluate(`({ lang: [...document.querySelectorAll("button")].filter((b) => /^(中文|EN)$/.test(b.textContent.trim())).length, theme: [...document.querySelectorAll("button")].filter((b) => /theme|主题/i.test(b.getAttribute("aria-label") ?? "")).length, footers: document.querySelectorAll("footer.app-status").length, bars: document.querySelectorAll(".top-bar").length })`);
    if (switches.lang === 2 && switches.theme === 1 && switches.footers === 1 && switches.bars === 1) pass(`${mode}: one top bar, one language switch, one theme switch, one footer`);
    else fail(`${mode}: expected one bar, one language switch (two buttons), one theme switch and one footer, found ${JSON.stringify(switches)}`);
  }
  await page.goto("theme=dark&lang=en");
  await page.settle();
  await page.click('.seg-item[lang="zh-CN"]');
  const zh = await page.evaluate(`({ lang: document.documentElement.lang, rail: document.querySelector(".wb-rail-left .wb-rail-title")?.textContent ?? "" })`);
  if (zh.lang.startsWith("zh") && /项目/.test(zh.rail)) pass("the language switch turns the page to Chinese");
  else fail(`the language switch did not turn the page to Chinese (lang ${zh.lang}, rail "${zh.rail}")`);
  await page.click('.seg-item[lang="en"]');
  await page.click(".app-bar > .btn-icon");
  const light = await page.evaluate(`document.documentElement.classList.contains("dark")`);
  if (light === false) pass("the theme switch turns the page light");
  else fail("the theme switch did not change the theme");
  await page.click(".app-bar > .btn-icon");

  // 2 to 5: every selection of the workbench
  const rows = await page.evaluate(`[...document.querySelectorAll(".pl-row")].map((row) => ({ key: row.getAttribute("data-key"), group: row.closest("[data-group]")?.getAttribute("data-group") ?? "" }))`);
  const keys = rows.map((row) => row.key);
  if (!keys.length) note("the project list is empty (no result in the data): the selection checks are skipped");
  let ready = 0;
  let failedViews = 0;
  let cards = 0;
  let passRows = 0;
  let withStructure = null;
  // the first selection that shows one 3D view of its own (a protein; in a run without one, a leg of the edge)
  let withView = null;
  const look = async (label, which) => {
    let bad = 0;
    for (const key of which) {
      await page.click(`.pl-row[data-key="${key}"]`);
      const phases = await page.settle();
      await page.evaluate(MID_FLIGHT);
      await wait(webgl ? 700 : 150);
      const layout = await page.evaluate(LAYOUT);
      await page.shot(`${label}_wb_${key}`);
      ready += phases.filter((phase) => phase === "ready").length;
      failedViews += phases.filter((phase) => phase === "failed").length;
      if (phases.includes("ready") && withStructure === null && !key.startsWith("edge") && key !== "trajectory") withStructure = key;
      if (phases.includes("ready") && withView === null && key !== "trajectory") withView = key;
      const problems = [];
      if (phases.includes("timeout")) problems.push("a 3D view neither drew nor failed");
      if (layout.pageScroll > 0) problems.push(`the page scrolls by ${layout.pageScroll}px`);
      if (layout.stageOverflow > 1) problems.push(`the stage overflows its pane by ${layout.stageOverflow}px`);
      if (layout.viewHeight < 140) problems.push(`the view is only ${layout.viewHeight}px high`);
      if (layout.bad.length) problems.push(`the text "${layout.bad.join(", ")}" is on the page`);
      if (layout.notDrawn.length) problems.push(`not drawn: ${layout.notDrawn.join(", ")}`);
      if (layout.sentence < 20) problems.push("the stage states no sentence");
      if (layout.failed.some((length) => length < 40)) problems.push("a failed 3D view does not say why");
      if (problems.length) {
        bad++;
        fail(`${label}, "${key}": ${problems.join("; ")}`);
      }
      // the numbers of a system card agree with each other
      const card = await page.evaluate(CARD);
      const [off, on, hero] = card?.parsed ?? [];
      if (off && on && hero && card.hero.includes("×")) {
        cards++;
        const quotient = on.value / off.value;
        const tolerance = quotient * (off.step / 2 / off.value + on.step / 2 / on.value) + hero.step / 2 + 1e-9;
        if (Math.abs(quotient - hero.value) > tolerance) fail(`${label}, "${key}": the card prints ${card.on} ÷ ${card.off} = ${quotient.toFixed(4)} but ${card.hero}`);
      }
      // PASS only with a measured value
      for (const row of await page.evaluate(VALIDATION)) {
        if (row.verdict !== "pass") continue;
        passRows++;
        if (!row.value || /not in the data|数据里没有|n\/a/.test(row.value)) fail(`${label}, "${key}": validation row "${row.check}" says PASS without a measured value ("${row.value}")`);
        if (!/PASS/.test(row.badge)) fail(`${label}, "${key}": validation row "${row.check}" is a pass but its badge reads "${row.badge}"`);
      }
    }
    if (bad === 0 && which.length) pass(`${label}: ${which.length} selections fit without page scroll, each with its sentence`);
  };

  /** The scenes of the story: a sentence each, and the workbench's 3D views in the two scenes that have a slot. */
  const lookStory = async (label, query) => {
    let bad = 0;
    let slots = 0;
    for (let scene = 1; scene <= 7; scene++) {
      await page.goto(`${query}&mode=story&scene=${scene}`);
      const phases = await page.settle(webgl ? 500 : 100);
      await page.evaluate(MID_FLIGHT);
      await wait(webgl ? 700 : 150);
      const state = await page.evaluate(`(() => {
        const story = document.querySelector(".rp-story");
        const layer = document.querySelector("[data-story-slot-layer]");
        return {
          ...${BAD_TEXT}(document.body),
          mode: document.querySelector(".app")?.getAttribute("data-mode"),
          sentence: story?.querySelector(".finding")?.textContent.trim().length ?? 0,
          title: story?.querySelector("h2")?.textContent.trim() ?? "",
          slot: layer ? { name: layer.getAttribute("data-story-slot-layer"), views: layer.querySelectorAll("[data-mol-phase]").length, worded: [...layer.querySelectorAll(".wb-view-empty")].filter((e) => e.textContent.trim().length > 40).length, w: Math.round(layer.getBoundingClientRect().width), h: Math.round(layer.getBoundingClientRect().height) } : null,
          pageScroll: Math.max(document.documentElement.scrollHeight - window.innerHeight, document.documentElement.scrollWidth - window.innerWidth),
          // a scene is a fixed canvas: a panel that hides what does not fit cuts a row or a caption (a text that ends in an ellipsis on purpose apart)
          cut: [...(story?.querySelectorAll("*") ?? [])].flatMap((e) => {
            if (e.closest("svg") || e.closest(".wb-view") || e.clientHeight < 20) return [];
            const style = getComputedStyle(e);
            if (style.textOverflow === "ellipsis" || style.webkitLineClamp !== "none") return [];
            const what = String(e.className?.baseVal ?? e.className).split(" ").slice(0, 3).join(".");
            if ((style.overflowY === "hidden" || style.overflowY === "clip") && e.scrollHeight > e.clientHeight + 2) return [what + " by " + (e.scrollHeight - e.clientHeight) + "px in height"];
            if ((style.overflowX === "hidden" || style.overflowX === "clip") && e.scrollWidth > e.clientWidth + 2) return [what + " by " + (e.scrollWidth - e.clientWidth) + "px in width"];
            return [];
          }),
        };
      })()`);
      await page.shot(`${label}_story_${scene}`);
      ready += phases.filter((phase) => phase === "ready").length;
      failedViews += phases.filter((phase) => phase === "failed").length;
      const problems = [];
      if (state.mode !== "story") problems.push(`the page is in mode "${state.mode}"`);
      if (phases.includes("timeout")) problems.push("a 3D view neither drew nor failed");
      if (state.sentence < 20) problems.push("the scene states no sentence");
      if (!state.title) problems.push("the scene has no title");
      if (state.bad.length) problems.push(`the text "${state.bad.join(", ")}" is on the page`);
      if (state.notDrawn.length) problems.push(`not drawn: ${state.notDrawn.join(", ")}`);
      if (state.pageScroll > 0) problems.push(`the page scrolls by ${state.pageScroll}px`);
      if (state.cut.length) problems.push(`a panel cuts its content (${state.cut.slice(0, 3).join("; ")})`);
      // the race needs the trajectory, the binding site an FEP edge: with them in the project, the slot must hold the workbench's view
      const wanted = scene === 1 ? keys.includes("trajectory") : scene === 5 ? keys.some((key) => key.startsWith("edge")) : false;
      if (state.slot) {
        slots++;
        // a stage without frames or without a structure says so in words instead of drawing a view
        if (state.slot.views + state.slot.worded < 1) problems.push(`the 3D slot "${state.slot.name}" holds neither a view nor a reason`);
        if (state.slot.w < 300 || state.slot.h < 200) problems.push(`the 3D slot is only ${state.slot.w}x${state.slot.h}px`);
      } else if (wanted && withStructure !== null) problems.push("the scene has no 3D view of the workbench in its slot");
      if (problems.length) {
        bad++;
        fail(`${label}, story scene ${scene}: ${problems.join("; ")}`);
      }
    }
    if (bad === 0) pass(`${label}: the seven scenes of the story each state a sentence${slots ? `; ${slots} of them hold a 3D view of the workbench` : ""}`);
  };

  /** The sections of the report: all there, all drawn, the report scrolling inside its own area. */
  const lookReport = async (label, query) => {
    await page.goto(`${query}&mode=report`);
    await wait(900);
    const report = await page.evaluate(`(() => {
      const area = document.querySelector(".app-report");
      return {
        ...${BAD_TEXT}(area),
        mode: document.querySelector(".app")?.getAttribute("data-mode"),
        inner: area ? area.scrollHeight - area.clientHeight : -1,
        page: document.documentElement.scrollHeight - window.innerHeight,
        sections: [...document.querySelectorAll("[data-report-section]")].map((s) => ({ id: s.id, text: s.innerText.length, height: Math.round(s.getBoundingClientRect().height) })),
        nav: document.querySelectorAll('.app-report nav a[href^="#"]').length,
      };
    })()`);
    const problems = [];
    if (report.mode !== "report") problems.push(`the page is in mode "${report.mode}"`);
    if (report.page > 0) problems.push(`the page itself scrolls by ${report.page}px`);
    if (report.sections.length !== 9) problems.push(`${report.sections.length} sections, expected 9 (${report.sections.map((s) => s.id).join(", ")})`);
    for (const section of report.sections) if (section.text < 80 || section.height < 80) problems.push(`section "${section.id}" is empty`);
    if (report.bad.length) problems.push(`the text "${report.bad.join(", ")}" is in the report`);
    if (report.notDrawn.length) problems.push(`not drawn: ${report.notDrawn.join(", ")}`);
    for (const [index, section] of report.sections.entries()) {
      await page.evaluate(`(() => { const area = document.querySelector(".app-report"); const s = document.getElementById(${JSON.stringify(section.id)}); area.scrollTo({ top: s.offsetTop - 52, behavior: "instant" }); })()`);
      await wait(shots ? 350 : 60);
      // a picture shows the section as a reader has it after a moment: the entrance strokes of a chart (the connectors) have finished
      for (let tries = 0; shots && tries < 20; tries++) {
        if (!(await page.evaluate(`document.getAnimations().some((a) => a.playState === "running" && Number.isFinite(a.effect?.getComputedTiming?.().endTime))`))) break;
        await wait(150);
      }
      await page.shot(`${label}_report_${String(index + 1).padStart(2, "0")}_${section.id}`);
    }
    if (problems.length) fail(`${label}, report: ${problems.join("; ")}`);
    else pass(`${label}: the report has its nine sections and scrolls inside its own area (${report.inner}px), not the page`);
  };

  // one of every kind of selection: a protein, a reference system, the trajectory, each leg of the edge
  const kinds = [keys.find((key) => rows.find((row) => row.key === key)?.group === "proteins") ?? keys.find((key) => !key.startsWith("edge") && key !== "trajectory"), keys.find((key) => rows.find((row) => row.key === key)?.group === "references"), keys.find((key) => key === "trajectory"), ...keys.filter((key) => key.startsWith("edge"))].filter((key, index, all) => key && all.indexOf(key) === index);
  const combos = quick ? [] : [["dark", "zh"], ["light", "en"], ["light", "zh"]];
  const sizes = quick ? [[1440, 900]] : [[1440, 900], [1920, 1080]];
  for (const [w, h] of sizes) {
    await page.resize(w, h);
    await page.goto("theme=dark&lang=en");
    await page.settle();
    // every row once, in the first size; one of each kind everywhere else
    await look(`${w}x${h}_dark_en`, w === 1440 ? keys : kinds);
    await lookStory(`${w}x${h}_dark_en`, "theme=dark&lang=en");
    await lookReport(`${w}x${h}_dark_en`, "theme=dark&lang=en");
    for (const [theme, lang] of combos) {
      await page.goto(`theme=${theme}&lang=${lang}`);
      await page.settle();
      await look(`${w}x${h}_${theme}_${lang}`, kinds);
      await lookStory(`${w}x${h}_${theme}_${lang}`, `theme=${theme}&lang=${lang}`);
      await lookReport(`${w}x${h}_${theme}_${lang}`, `theme=${theme}&lang=${lang}`);
    }
  }
  await page.resize(1440, 900);
  if (keys.length) {
    // The verdict follows what the browser offers and how many views failed, never the number that
    // drew alone: a browser that offers WebGL and a page on which every view fails to start is a
    // failure, not "no view to draw".
    const expectedViews = ready + failedViews;
    if (expectedViews === 0) note("the data holds no structure and no frames: there was no 3D view to draw");
    else if (failedViews === 0) pass(`every 3D view drew (${ready} views, ${glMode === "gpu" ? "hardware WebGL" : "software GL"})`);
    else if (!shell.webgl && ready === 0) pass(`without WebGL every 3D view says in words why it is not drawn (${failedViews} views), and the rest of the page works`);
    else fail(`${failedViews} of ${expectedViews} 3D views could not start although the browser ${shell.webgl ? "offers" : "offers no"} WebGL (${ready} drew)`);
    if (cards) pass(`${cards} system cards reproduce ON ÷ OFF from their own two rates`);
    else note("no system card with both arms: the ratio check had nothing to divide");
    pass(`${passRows} PASS rows of the validation panel all carry a measured value`);
  }

  // 6: real input
  await page.goto("theme=dark&lang=en");
  await page.settle();
  const edgeKey = keys.find((key) => key.startsWith("edge"));
  const position = () => page.evaluate(`document.querySelector(".wb-transport-position")?.textContent.trim() ?? null`);
  /** What the play button of the transport bar offers right now: "Play" while paused, "Pause" while playing. */
  const transportLabel = () => page.evaluate(`document.querySelector(".wb-transport .btn-primary")?.getAttribute("aria-label") ?? null`);
  /** Drag across the middle of a box; returns whether the pictures of `watch` changed. */
  const dragChanges = async (selector, watch) => {
    const boxes = [];
    for (const item of watch) boxes.push(await page.boxOf(item));
    const target = await page.boxOf(selector);
    if (!target || boxes.some((box) => !box)) return null;
    await wait(900);
    const before = [];
    for (const box of boxes) before.push(await page.pixels(box));
    await page.drag(target.x + target.w * 0.45, target.y + target.h * 0.5, target.x + target.w * 0.45 + 110, target.y + target.h * 0.5 + 34);
    await wait(900);
    const after = [];
    for (const box of boxes) after.push(await page.pixels(box));
    return after.map((picture, index) => picture !== before[index]);
  };
  // A view to turn and to spin: a benchmark protein where the data holds one. A run without a
  // protein (a --quick run measures two reference systems, which have no structure to draw) still
  // has the view of the edge, and the same two things are asked of that one.
  const single = withStructure ?? withView;
  if (webgl && single) {
    await page.click(`.pl-row[data-key="${single}"]`);
    await page.settle(300);
    const turned = await dragChanges(".wb-view [data-mol-phase]", [".wb-view [data-mol-phase]"]);
    if (turned?.[0]) pass(`a drag turns the 3D view of "${single}"`);
    else fail(`a drag did not change the 3D view of "${single}"`);
  } else if (webgl && keys.length && failedViews > 0) fail(`no 3D view drew that a drag could turn or that could spin: ${failedViews} views failed to start`);
  else if (webgl && keys.length) note("no selection of this data set shows a single 3D view: turning a view with a drag and the spin are not checked");
  if (edgeKey) {
    await page.click(`.pl-row[data-key="${edgeKey}"]`);
    await page.settle();
    await page.evaluate(`document.activeElement && document.activeElement.blur()`);
    await page.key("End", "End", 35);
    const end = await position();
    await page.key("ArrowLeft", "ArrowLeft", 37);
    const stepped = await position();
    await page.key("Home", "Home", 36);
    const home = await position();
    if (/1\.00/.test(end) && /0\.00/.test(home) && stepped !== end && !/1\.00/.test(stepped)) pass(`the lambda control: End -> "${end}", left arrow -> "${stepped}", Home -> "${home}"`);
    else fail(`the keys of the lambda control: End -> "${end}", left arrow -> "${stepped}", Home -> "${home}"`);
    // the slider itself, with the pointer: from where it stands to about three quarters of the track
    const track = await page.boxOf(".wb-scrub input[type=range]");
    if (track) {
      await page.drag(track.x + 4, track.y + track.h / 2, track.x + track.w * 0.75, track.y + track.h / 2);
      const dragged = await position();
      const value = Number((dragged ?? "").replace(/[^\d.]/g, ""));
      if (value > 0.6 && value < 0.9) pass(`dragging the lambda slider to three quarters of its track gives "${dragged}"`);
      else fail(`dragging the lambda slider to three quarters of its track gave "${dragged}"`);
    }
    const before = await transportLabel();
    await page.key(" ", "Space", 32);
    const during = await transportLabel();
    await page.key(" ", "Space", 32);
    const after = await transportLabel();
    if (before && during && before !== during && after === before) pass(`the space bar plays and pauses the lambda sweep ("${before}" -> "${during}" -> "${after}")`);
    else fail(`the space bar did not toggle the lambda sweep ("${before}" -> "${during}" -> "${after}")`);
    // a click on a control must not swallow the keys
    await page.click(".wb-transport .seg-item:last-child");
    await page.evaluate(`document.activeElement && document.activeElement.blur()`);
    await page.key("End", "End", 35);
    if (/1\.00/.test(await position())) pass("after a click on a speed button the End key still works");
    else fail("after a click on a speed button the End key no longer works");
    // the other leg, through the arrow of the thermodynamic cycle that is not pressed
    const legs = keys.filter((key) => key.startsWith("edge"));
    if (legs.length > 1) {
      const from = await page.evaluate(`document.querySelector('.pl-row[aria-selected="true"]')?.getAttribute("data-key")`);
      await page.click('.cycle-leg[aria-pressed="false"]');
      await page.settle(200);
      const to = await page.evaluate(`document.querySelector('.pl-row[aria-selected="true"]')?.getAttribute("data-key")`);
      if (to && to !== from && to.startsWith("edge")) pass(`an arrow of the thermodynamic cycle switches the leg ("${from}" -> "${to}")`);
      else fail(`the arrow of the thermodynamic cycle did not switch the leg (still "${to}")`);
    }
  } else note("no FEP edge in the data: the lambda control is not checked");
  if (keys.includes("trajectory")) {
    await page.click('.pl-row[data-key="trajectory"]');
    await page.settle();
    await page.evaluate(`document.activeElement && document.activeElement.blur()`);
    // the marks fade in and out, and under software rendering a frame of two 3D views can take a while: wait for the end state, up to ten seconds
    const marks = async (done) => {
      let opacities = [];
      for (let i = 0; i < 50; i++) {
        await wait(200);
        opacities = await page.evaluate(`[...document.querySelectorAll(".wb-view .hud-br")].map((e) => getComputedStyle(e).opacity)`);
        if (opacities.length && opacities.every((opacity) => (done ? Number(opacity) > 0.9 : Number(opacity) < 0.1))) break;
      }
      return opacities;
    };
    await page.key("End", "End", 35);
    const finished = await marks(true);
    if (finished.length && finished.every((opacity) => Number(opacity) > 0.9)) pass(`the race: End shows every arm as finished (${finished.length} views)`);
    else fail(`the race: after End the "finished" marks are not all shown (${JSON.stringify(finished)})`);
    await page.key("Home", "Home", 36);
    const reset = await marks(false);
    if (reset.every((opacity) => Number(opacity) < 0.1)) pass("the race: Home takes it back to the start");
    else fail(`the race: after Home a "finished" mark is still shown (${JSON.stringify(reset)})`);
    // the scrubber, with the pointer
    const track = await page.boxOf(".wb-scrub input[type=range]");
    if (track) {
      const from = await position();
      await page.drag(track.x + 4, track.y + track.h / 2, track.x + track.w * 0.5, track.y + track.h / 2);
      const to = await position();
      if (to && to !== from) pass(`dragging the scrubber of the race moves it ("${from}" -> "${to}")`);
      else fail(`dragging the scrubber of the race did not move it (still "${to}")`);
    }
    // one camera for both arms: a drag in either view turns the other as well
    const cells = await page.evaluate(`[...document.querySelectorAll(".wb-view-cell [data-mol-phase='ready']")].length`);
    if (webgl && cells === 2) {
      for (const arm of ["off", "on"]) {
        const turned = await dragChanges(`.wb-view-cell[data-arm="${arm}"] [data-mol-phase]`, ['.wb-view-cell[data-arm="off"] [data-mol-phase]', '.wb-view-cell[data-arm="on"] [data-mol-phase]']);
        if (turned?.[0] && turned?.[1]) pass(`the race: a drag in the ${arm.toUpperCase()} view turns both views`);
        else fail(`the race: a drag in the ${arm.toUpperCase()} view changed ${JSON.stringify(turned)} (OFF, ON)`);
      }
    } else if (webgl && (await page.evaluate(`document.querySelectorAll(".wb-view-cell [data-mol-phase='failed']").length`)) > 0) fail(`the race: ${cells} of its two views drew, so the shared camera could not be checked`);
  } else note("no trajectory in the data: the race is not checked");
  if (keys.length > 1) {
    await page.evaluate(`document.querySelector('.pl-row[aria-selected="true"]')?.focus()`);
    const from = await page.evaluate(`document.querySelector('.pl-row[aria-selected="true"]')?.getAttribute("data-key")`);
    const direction = keys.indexOf(from) === keys.length - 1 ? ["ArrowUp", 38] : ["ArrowDown", 40];
    await page.key(direction[0], direction[0], direction[1]);
    const to = await page.evaluate(`document.querySelector('.pl-row[aria-selected="true"]')?.getAttribute("data-key")`);
    if (to && to !== from) pass(`the project list: ${direction[0]} moves the selection ("${from}" -> "${to}")`);
    else fail(`the project list: ${direction[0]} did not move the selection (still "${from}")`);
  }

  // 7: the downloads
  if (keys.length) {
    const target = edgeKey ?? keys[0];
    await page.click(`.pl-row[data-key="${target}"]`);
    const phases = await page.settle(400);
    for (const kind of ["pdb", "csv", "json", "png"]) await page.click(`[data-download="${kind}"]`);
    let files = [];
    for (let i = 0; i < 60; i++) {
      await wait(250);
      files = readdirSync(downloads).filter((name) => !name.endsWith(".crdownload"));
      if (["pdb", "csv", "json", "png"].every((ext) => files.some((name) => name.endsWith(`.${ext}`)))) break;
    }
    const read = (ext) => {
      const name = files.find((file) => file.endsWith(`.${ext}`));
      return name ? readFileSync(join(downloads, name)) : null;
    };
    const [pdb, csv, json, png] = [read("pdb"), read("csv"), read("json"), read("png")];
    const good = [];
    const missing = [];
    (pdb && /^(TITLE|ATOM|HETATM)/m.test(pdb.toString("utf8")) && /\nEND\s*$/.test(pdb.toString("utf8")) ? good : missing).push("PDB");
    (csv && csv.toString("utf8").split("\n").length > 2 && csv.toString("utf8").split("\n")[0].includes(",") ? good : missing).push("CSV");
    let parsed = false;
    try {
      parsed = json !== null && typeof JSON.parse(json.toString("utf8")) === "object";
    } catch {
      parsed = false;
    }
    (parsed ? good : missing).push("JSON");
    // a PNG can be legitimately absent when no 3D view is on screen
    if (png && png.subarray(1, 4).toString("latin1") === "PNG" && png.length > 2000) good.push("PNG");
    else if (webgl && phases.includes("failed")) missing.push("PNG (the 3D view of this selection failed to start)");
    else if (!phases.includes("ready")) note("no PNG: no 3D view is drawn for this selection in this browser");
    else missing.push("PNG");
    if (missing.length === 0) pass(`downloads of "${target}": ${good.join(", ")} arrived and look right (${files.join(", ")})`);
    else fail(`downloads of "${target}": ${missing.join(", ")} missing or malformed (got: ${files.join(", ") || "nothing"})`);
    // A file that leaves the page takes its data-quality marks along: the CSV of a benchmark system
    // carries, on every row, the flags of the row's arm, the flags and notes of the run and the
    // verdict, as the card of that system shows them. Looked at for one flagged and one clean run.
    const listed = await page.evaluate(`[...document.querySelectorAll('[data-group="proteins"] .pl-row, [data-group="references"] .pl-row')].map((row) => ({ key: row.getAttribute("data-key"), flagged: !!row.querySelector('svg[aria-label*="data-quality flag"]'), clean: !!row.querySelector('svg[aria-label*="marked clean"]') }))`);
    const wanted = [listed.find((row) => row.flagged), listed.find((row) => row.clean)].filter(Boolean);
    if (!wanted.length) note("no benchmark system with a verdict in the data: the marks of the CSV are not checked");
    for (const row of wanted) {
      await page.click(`.pl-row[data-key="${row.key}"]`);
      await page.settle(200);
      const card = await page.evaluate(`[...document.querySelectorAll(".wb-rail-right .marks li")].map((li) => ({ code: li.dataset.markCode, scope: li.dataset.markScope, flag: li.classList.contains("mark-flag") }))`);
      const before = new Set(readdirSync(downloads));
      await page.click('[data-download="csv"]');
      let name = null;
      for (let i = 0; i < 40 && !name; i++) {
        await wait(150);
        name = readdirSync(downloads).find((file) => file.endsWith(".csv") && !before.has(file)) ?? null;
      }
      const lines = name ? readFileSync(join(downloads, name), "utf8").trim().split("\n") : [];
      const head = (lines[0] ?? "").split(",");
      const column = (title) => head.indexOf(title);
      const problems = [];
      for (const title of ["arm_flags", "run_flags", "run_notes", "run_clean"]) if (column(title) < 0) problems.push(`no column "${title}"`);
      if (!problems.length && lines.length > 1) {
        const cells = lines.slice(1).map((line) => line.split(","));
        const armColumn = column("arm");
        const of = (arm, title) => new Set(cells.filter((cell) => arm === null || cell[armColumn] === arm).flatMap((cell) => (cell[column(title)] ?? "").split(";").filter(Boolean)));
        // the flags of the file, as "arm:code", against those of the card; the notes likewise
        const inFile = new Set([...["off", "on"].flatMap((arm) => [...of(arm, "arm_flags")].map((code) => `${arm}:${code}`)), ...[...of(null, "run_flags")].map((code) => `run:${code}`)]);
        const onCard = new Set(card.filter((mark) => mark.flag).map((mark) => `${mark.scope.toLowerCase()}:${mark.code}`));
        const [notesInFile, notesOnCard] = [of(null, "run_notes"), new Set(card.filter((mark) => !mark.flag).map((mark) => mark.code))];
        const differs = (a, b) => a.size !== b.size || [...a].some((entry) => !b.has(entry));
        if (differs(inFile, onCard)) problems.push(`the card shows the flags ${[...onCard].join(", ") || "none"}, the file ${[...inFile].join(", ") || "none"}`);
        if (differs(notesInFile, notesOnCard)) problems.push(`the card shows the notes ${[...notesOnCard].join(", ") || "none"}, the file ${[...notesInFile].join(", ") || "none"}`);
        const verdicts = [...of(null, "run_clean")];
        if (verdicts.length !== 1 || verdicts[0] !== String(row.clean)) problems.push(`run_clean reads "${verdicts.join(", ")}" for a run the list marks as ${row.clean ? "clean" : "flagged"}`);
        if (row.flagged && inFile.size === 0) problems.push("a flagged run, but no flag in the file");
      } else if (!problems.length) problems.push("the file has no rows");
      if (problems.length) fail(`CSV of "${row.key}": ${problems.join("; ")}`);
      else pass(`CSV of the ${row.clean ? "clean" : "flagged"} run "${row.key}": every row carries the marks of its run (${card.length ? card.map((mark) => `${mark.scope} ${mark.code}`).join(", ") : "no flag, no note"}; run_clean ${row.clean})`);
    }
  }

  // 8: the story with the keys a presenter uses
  await page.goto("theme=dark&lang=en&mode=story");
  await page.settle(300);
  const sceneTitle = () => page.evaluate(`document.querySelector(".rp-story h2")?.textContent.trim() ?? ""`);
  const first = await sceneTitle();
  await page.key("ArrowRight", "ArrowRight", 39);
  await wait(500);
  const second = await sceneTitle();
  await page.key("Escape", "Escape", 27);
  await wait(400);
  const back = await page.evaluate(`document.querySelector(".app")?.getAttribute("data-mode")`);
  if (first && second && first !== second && back === "workbench") pass(`the story: the right arrow goes from "${first}" to "${second}", and Escape returns to the workbench`);
  else fail(`the story: scenes "${first}" -> "${second}", after Escape the mode is "${back}"`);

  // 11: a page at rest is at rest. Two and a half seconds after a selection has settled, three seconds
  // must pass without one animation-frame callback and without one WebGL draw call.
  if (keys.length) {
    const resting = [edgeKey, keys.find((key) => key === "trajectory"), withStructure].filter(Boolean);
    let busy = 0;
    for (const key of resting) {
      await page.goto(`theme=dark&lang=en&sel=${key}`);
      await page.settle(2500);
      const seen = await page.idle(3000);
      if (seen.frames > 0 || seen.draws > 0) {
        busy++;
        fail(`idle: "${key}" at rest ran ${seen.frames} animation-frame callbacks and made ${seen.draws} WebGL draw calls in 3 s (both must be 0)`);
      }
    }
    if (!busy && resting.length) pass(`idle: ${resting.length} selections at rest run no animation frame and make no WebGL draw call (0 callbacks and 0 draw calls in 3 s each: ${resting.join(", ")})`);
    // Playback is seen or it does not run: a hidden document pauses a player, and it stays paused
    // when the document is shown again (nothing moves on behind a presenter's back). Asked of the
    // race and of the lambda sweep, each started here and measured playing, hidden and shown again.
    const hide = `(() => { Object.defineProperty(document, "visibilityState", { configurable: true, get: () => "hidden" }); document.dispatchEvent(new Event("visibilitychange")); })()`;
    const show = `(() => { delete document.visibilityState; document.dispatchEvent(new Event("visibilitychange")); })()`;
    for (const [key, player] of [[keys.find((k) => k === "trajectory"), "wb-race"], [edgeKey, "wb-lambda"]]) {
      if (!key) continue;
      await page.goto(`theme=dark&lang=en&sel=${key}`);
      await page.settle(600);
      const started = await page.evaluate(`(() => { const p = window.__cupo?.[${JSON.stringify(player)}]; if (!p) return false; p.seek(0); p.play(); return true; })()`);
      if (!started) {
        fail(`playback: "${key}" has no player "${player}" to start`);
        continue;
      }
      await wait(500);
      const playing = await page.idle(700);
      const position = `window.__cupo[${JSON.stringify(player)}].t()`;
      await page.evaluate(hide);
      await wait(300);
      const hidden = await page.idle(1200);
      const whenHidden = await page.evaluate(position);
      await page.evaluate(show);
      // A view draws once when its document comes back, refines that picture and keeps its loop
      // awake for its own idle time (REST_MS and IDLE_MS in src/mol-molstar/view.ts). How long that
      // takes depends on the renderer and on what else the machine is doing, so no fixed pause can
      // be right: the page is given that moment by counting one-second windows until one of them
      // is at rest (ten at most). What is proved stays the same: after those windows the player
      // has not moved since the document was hidden, its button offers "Play", and the page has
      // come to rest. A player that went on playing never shows a window at rest and has moved.
      await wait(600);
      let shown = await page.idle(1000);
      let windows = 1;
      while ((shown.frames > 0 || shown.draws > 0) && windows < 10) {
        shown = await page.idle(1000);
        windows++;
      }
      const whenShown = await page.evaluate(position);
      const button = await transportLabel();
      const counts = (seen) => `${seen.frames} callbacks, ${seen.draws} draw calls`;
      const stopped = hidden.frames === 0 && hidden.draws === 0;
      const stayed = shown.frames === 0 && shown.draws === 0 && whenShown === whenHidden && /Play/.test(button ?? "");
      if (playing.frames > 0 && whenHidden > 0 && stopped && stayed) pass(`playback of "${key}": playing ${counts(playing)} in 0.7 s; with the document hidden ${counts(hidden)} in 1.2 s; shown again it stays paused where it stopped (${counts(shown)} in one-second window ${windows} after the view had redrawn, the button reads "${button}")`);
      else fail(`playback of "${key}": playing ${JSON.stringify(playing)}, hidden ${JSON.stringify(hidden)} at ${whenHidden} s, shown again ${JSON.stringify(shown)} at ${whenShown} s after ${windows} one-second windows, button "${button}" (a hidden document must pause the player, and it must stay paused)`);
    }
    // a spin is finite: a press in the view ends it, the box unticks, and the page is at rest again; a hidden document stops it at once
    if (webgl && single) {
      await page.goto(`theme=dark&lang=en&sel=${single}`);
      await page.settle(600);
      const spinBox = `(() => [...document.querySelectorAll(".chk")].find((label) => /spin/i.test(label.textContent))?.querySelector("input"))()`;
      await page.evaluate(`${spinBox}?.click()`);
      await wait(900);
      const turning = await page.idle(700);
      await page.evaluate(`(() => { Object.defineProperty(document, "visibilityState", { configurable: true, get: () => "hidden" }); document.dispatchEvent(new Event("visibilitychange")); })()`);
      await wait(300);
      const hidden = await page.idle(1200);
      await page.evaluate(`(() => { delete document.visibilityState; document.dispatchEvent(new Event("visibilitychange")); })()`);
      await wait(500);
      const back = await page.idle(600);
      const view = await page.boxOf(".wb-view [data-mol-phase]");
      await page.press(view.x + view.w * 0.5, view.y + view.h * 0.5);
      await wait(2600);
      const after = await page.idle(2500);
      const ticked = await page.evaluate(`${spinBox}?.checked ?? null`);
      if (turning.draws > 0 && hidden.draws === 0 && hidden.frames === 0 && back.draws > 0 && ticked === false && after.draws === 0 && after.frames === 0) pass(`spin ("${single}"): it turns, stops while the document is hidden, resumes, and a press in the view ends it (the box unticks, the page is at rest)`);
      else fail(`spin ("${single}"): turning ${JSON.stringify(turning)}, hidden ${JSON.stringify(hidden)}, visible again ${JSON.stringify(back)}, after a press ${JSON.stringify(after)}, box ticked: ${ticked}`);
    }
  }

  // 12: the alchemical change is named beside the atoms, never on them; the contacts are listed as they are drawn
  if (webgl && edgeKey && keys.includes("edge:complex")) {
    await page.goto("theme=dark&lang=en&sel=edge:complex");
    await page.settle(900);
    const clear = [];
    const seen = [];
    for (const lambda of [0, 1]) {
      await page.evaluate(`(() => { const p = window.__cupo?.["wb-lambda"]; p.pause(); p.seek(p.duration * ${lambda}); })()`);
      await wait(700);
      seen.push(await page.evaluate(`document.querySelector('.wb-view [data-leader="true"]')?.dataset.anchorFree ?? null`));
      clear.push(
        await page.evaluate(`(() => {
          const label = document.querySelector('.wb-view [data-leader="true"]');
          if (!label || label.style.display === "none") return null;
          const layer = label.parentElement.getBoundingClientRect();
          const box = label.getBoundingClientRect();
          const [ax, ay] = [layer.left + Number(label.dataset.anchorX), layer.top + Number(label.dataset.anchorY)];
          return Math.round(Math.hypot(Math.max(box.left - ax, 0, ax - box.right), Math.max(box.top - ay, 0, ay - box.bottom)));
        })()`),
      );
    }
    // without the binding summary the site shows ligand A as the dataset has it: no atoms come or go, so there is no change to label
    const alchemical = await page.evaluate(`document.querySelectorAll('.wb-view [data-group="appears"], .wb-view [data-group="vanishes"]').length`);
    if (!alchemical) note("the binding site of this data set holds no alchemical groups (no binding summary): no change label to check");
    else if (clear.every((distance) => distance !== null && distance >= 12)) pass(`the label of the alchemical change stands clear of the atoms it names (${clear.join(" and ")} px at λ 0 and 1)`);
    else fail(`the label of the alchemical change is ${JSON.stringify(clear)} px from its anchor at λ 0 and 1 (at least 12 px each)`);
    // In the pocket the camera is placed for the contacts, not for the change: whether the atoms of
    // the change can be seen from there is reported, not required (the ligand alone is checked below).
    if (alchemical && seen.some((distance) => distance === "none" || distance === null || Number(distance) > 14)) {
      note(`binding site: from the side the contacts are shown from, the leader of the change label ends ${JSON.stringify(seen)} px from the nearest uncovered atom of its group at λ 0 and 1 ("none": the core covers every atom of the group); the solvent leg shows the change unobstructed`);
    }
    const contacts = await page.evaluate(`({ legend: [...document.querySelectorAll(".wb-view [data-contact-kind]")].reduce((sum, e) => sum + Number(e.dataset.count), 0), kinds: document.querySelectorAll(".wb-view [data-contact-kind]").length, rows: document.querySelectorAll(".wb-rail-right [data-contact-row]").length, swatches: document.querySelectorAll(".wb-view .hud-swatch").length })`);
    if (contacts.legend === contacts.rows) pass(`the contact legend of the binding site counts ${contacts.legend} contacts in ${contacts.kinds} kinds, and the inspector lists ${contacts.rows}`);
    else fail(`the contact legend counts ${contacts.legend} contacts but the inspector lists ${contacts.rows}`);
    // the leg switch keeps lambda and does not start the sweep again
    const legs = keys.filter((key) => key.startsWith("edge"));
    if (legs.length > 1) {
      await page.evaluate(`(() => { const p = window.__cupo?.["wb-lambda"]; p.pause(); p.seek(p.duration * 0.4); })()`);
      await wait(200);
      await page.click('.cycle-leg[aria-pressed="false"]');
      await page.settle(1500);
      const kept = await page.evaluate(`({ position: document.querySelector(".wb-transport-position")?.textContent.trim(), playing: document.querySelector(".wb-transport .btn-primary")?.getAttribute("aria-label"), address: location.search })`);
      if (/0\.40/.test(kept.position ?? "") && /Play/.test(kept.playing ?? "") && /sel=edge/.test(kept.address)) pass(`a leg switch keeps lambda and stays paused ("${kept.position}"), and the address follows the selection (${kept.address})`);
      else fail(`after a leg switch: position "${kept.position}", button "${kept.playing}", address "${kept.address}" (expected λ 0.40, paused, sel=edge:...)`);
    }
  }

  // 12b: the ligand on its own
  // The ligand alone (the solvent leg) has no pocket that fixes the side it is looked at from:
  // the view must show the atoms that come and go, and the leader of the change label must end
  // on one of them that is on show and that no other atom covers, at both end states.
  if (webgl && keys.includes("edge:solvent")) {
    await page.goto("theme=dark&lang=en&sel=edge:solvent");
    await page.settle(900);
    const free = [];
    for (const lambda of [0, 1]) {
      await page.evaluate(`(() => { const p = window.__cupo?.["wb-lambda"]; p.pause(); p.seek(p.duration * ${lambda}); })()`);
      await wait(700);
      free.push(await page.evaluate(`(() => { const label = document.querySelector('.wb-view [data-leader="true"]'); return !label || label.style.display === "none" ? null : (label.dataset.anchorFree ?? null); })()`));
      await page.shot(`1440x900_dark_en_wb_edge_solvent_lambda_${lambda}`);
    }
    const groups = await page.evaluate(`document.querySelectorAll('.wb-view [data-group="appears"], .wb-view [data-group="vanishes"]').length`);
    if (!groups) note("the ligand of the solvent leg holds no alchemical groups in this data set: no change label to check");
    else if (free.every((distance) => distance !== null && distance !== "none" && Number(distance) <= 14)) pass(`solvent leg: the leader of the change label ends on an atom that is on show and uncovered (${free.join(" and ")} px from it at λ 0 and 1)`);
    else fail(`solvent leg: the leader of the change label ends ${JSON.stringify(free)} px from the nearest uncovered atom of its group at λ 0 and 1 (at most 14 px each; "none": every atom of the group is covered)`);
  }

  // 13: numbers that must agree with each other across the page
  {
    // the trajectory's three differences in sigma: the validation rows of the workbench against the table of report section 05
    if (keys.includes("trajectory")) {
      await page.goto("theme=dark&lang=en&sel=trajectory");
      await page.settle(300);
      const bench = await page.evaluate(`Object.fromEntries([...document.querySelectorAll(".val-row")].filter((row) => ["temperature", "density", "potential"].includes(row.dataset.check)).map((row) => [row.dataset.check, (row.querySelector(".val-value")?.textContent.match(/= ([\\d.]+) σ/) || [])[1] ?? null]))`);
      await page.goto("theme=dark&lang=en&mode=report");
      await wait(900);
      const report = await page.evaluate(`(() => {
        const table = [...document.querySelectorAll("#physics table")].find((t) => /second half of the run/.test(t.querySelector("th")?.textContent ?? ""));
        const out = {};
        for (const tr of table?.querySelectorAll("tbody tr") ?? []) {
          const cells = [...tr.querySelectorAll("td")].map((td) => td.textContent.trim());
          const name = /^Temperature/.test(cells[0]) ? "temperature" : /^Density/.test(cells[0]) ? "density" : /^Potential/.test(cells[0]) ? "potential" : null;
          if (name) out[name] = cells[cells.length - 1];
        }
        return out;
      })()`);
      const names = ["temperature", "density", "potential"].filter((name) => bench[name] !== undefined && bench[name] !== null);
      const differing = names.filter((name) => report[name] !== bench[name]);
      // without the time series of demo1 (its two CSV files) the report words that state and draws no table: nothing to compare
      if (names.length && !Object.keys(report).length) note("report section 05 holds no table of the second-half means (this data set has no time series of demo1): the σ values of the workbench stand alone");
      else if (names.length && !differing.length) pass(`the trajectory's differences in σ agree between the workbench and report section 05 (${names.map((name) => `${name} ${bench[name]}`).join(", ")})`);
      else if (names.length) fail(`σ of the trajectory: workbench ${JSON.stringify(bench)}, report section 05 ${JSON.stringify(report)}`);
    } else {
      await page.goto("theme=dark&lang=en&mode=report");
      await wait(900);
    }
    // every wall time printed beside its ratio: the ratio is the quotient of the two, to the printed precision
    const ratios = await page.evaluate(`(() => {
      const seconds = ${SECONDS};
      const number = ${NUMBER};
      const bad = [];
      let n = 0;
      for (const row of document.querySelectorAll("[data-ratio-row]")) {
        const [off, on, value] = ["off", "on", "value"].map((name) => row.querySelector('[data-ratio="' + name + '"]')?.textContent ?? "");
        const [a, b, r] = [seconds(off), seconds(on), number(value)];
        if (!a || !b || !r || !(b.value > 0)) continue;
        n++;
        const q = a.value / b.value;
        const tolerance = q * (a.half / a.value + b.half / b.value) + r.step / 2 + 1e-9;
        if (Math.abs(q - r.value) > tolerance) bad.push(row.getAttribute("data-ratio-row") + ": " + off.trim() + " / " + on.trim() + " = " + q.toFixed(3) + " but printed " + value.trim());
      }
      return { n, bad };
    })()`);
    if (ratios.bad.length) fail(`ratio beside two wall times is not their quotient: ${ratios.bad.slice(0, 4).join(" | ")}`);
    else if (ratios.n) pass(`${ratios.n} rows of the report print a ratio that is the quotient of the two wall times beside it`);
    // The chips of the headline panel against the table of every measured speedup: a chip that
    // prints a range which holds the speedup of a flagged run of its group wears the warning sign,
    // and a group with a flagged run has a chip that wears it.
    const chips = await page.evaluate(`(async () => {
      const section = document.getElementById("verdict");
      const figure = [...(section?.querySelectorAll("figure") ?? [])].find((f) => /Every measured speedup/i.test(f.querySelector("h3")?.textContent ?? ""));
      if (!section || !figure) return null;
      const ensemble = (section.querySelector(".label")?.textContent.match(/\\b(NPT|NVT)\\b/) || [])[1] ?? null;
      [...figure.querySelectorAll("button")].find((b) => /^Table$/i.test(b.textContent.trim()))?.click();
      await new Promise((done) => setTimeout(done, 250));
      const head = [...figure.querySelectorAll("thead th")].map((th) => th.textContent.trim());
      const at = (pattern) => head.findIndex((text) => pattern.test(text));
      const [group, of, speedup, flags] = [at(/^Group/i), at(/^Ensemble/i), at(/^Speedup/i), at(/^Data-quality flags/i)];
      const runs = [...figure.querySelectorAll("tbody tr")]
        .map((tr) => [...tr.querySelectorAll("td")].map((td) => td.textContent.trim()))
        .filter((cells) => ensemble === null || cells[of] === ensemble)
        .map((cells) => ({ group: /benchmark/i.test(cells[group]) ? "benchmark" : /reference/i.test(cells[group]) ? "reference" : "all", speedup: Number(cells[speedup]), flagged: cells[flags] !== "none" }))
        .filter((run) => Number.isFinite(run.speedup));
      [...figure.querySelectorAll("button")].find((b) => /^Chart$/i.test(b.textContent.trim()))?.click();
      const bad = [];
      const seen = [];
      const chipsOf = (name) => [...section.querySelectorAll('[data-chip-group="' + name + '"]')];
      for (const chip of section.querySelectorAll("[data-chip-group]")) {
        const marked = !!chip.querySelector(".flag-tag svg");
        const text = chip.textContent.replace(/\\u2212/g, "-").trim();
        seen.push((marked ? "[warning sign] " : "") + text);
        const own = runs.filter((run) => chip.dataset.chipGroup === "all" || run.group === chip.dataset.chipGroup);
        // every "a–b×" or "a×" the chip prints
        for (const m of text.matchAll(/(\\d+(?:\\.\\d+)?)(?:\\u2013(\\d+(?:\\.\\d+)?))?×/g)) {
          const [lo, hi] = [Number(m[1]), Number(m[2] ?? m[1])];
          const inside = own.filter((run) => run.flagged && run.speedup >= lo - 0.005 && run.speedup <= hi + 0.005);
          if (inside.length && !marked) bad.push('"' + text + '" prints ' + m[0] + ", which holds " + inside.length + " flagged run(s), without the warning sign");
        }
      }
      // Which chips speak for a group of runs: its own, and a chip about every run. A run without one
      // benchmark protein (a --quick run measures reference systems only) has a headline about all
      // systems and therefore no chip of the reference group: the "all" chip is the one that must
      // wear the sign. With benchmark proteins in the data there is no "all" chip, and each group
      // answers for itself, as before.
      for (const name of ["benchmark", "reference", "all"]) {
        const flagged = runs.filter((run) => (name === "all" ? chipsOf("all").length > 0 : run.group === name) && run.flagged).length;
        const speakers = name === "all" ? chipsOf("all") : [...chipsOf(name), ...chipsOf("all")];
        if (flagged && !speakers.some((chip) => chip.querySelector(".flag-tag svg"))) bad.push(flagged + " of the " + name + " runs carry a flag, but no chip of the headline panel wears the warning sign for them");
      }
      return { bad, seen, runs: runs.length, flagged: runs.filter((run) => run.flagged).length };
    })()`);
    if (chips?.bad.length) fail(`headline panel of report 01: ${chips.bad.join(" | ")}`);
    else if (chips?.seen.length) pass(`headline panel of report 01: no chip prints a range that holds a flagged run without the warning sign (${chips.flagged} of ${chips.runs} runs flagged; chips: ${chips.seen.join(" | ")})`);
    else if (chips) note("headline panel of report 01: no chip names a group of runs in this data set");
    // the thermostat's set point of the trajectory: stated with its source in the workbench and in report 05, or listed as not checked
    if (keys.includes("trajectory")) {
      const inReport = await page.evaluate(`document.querySelector("#physics [data-set-point]")?.getAttribute("data-set-point") ?? null`);
      await page.goto("theme=dark&lang=en&sel=trajectory");
      await page.settle(300);
      const bench = await page.evaluate(`({ card: document.querySelector(".wb-rail-right .card [data-set-point]")?.getAttribute("data-set-point") ?? null, words: document.querySelector(".wb-rail-right .card [data-set-point]")?.textContent ?? "", row: document.querySelector('[data-not-checked="set-point"]')?.textContent ?? "", readout: [...document.querySelectorAll(".mini-readout")].map((e) => e.textContent).join(" | ") })`);
      const named = bench.card === null || (bench.card === "demo2" ? /demo2 records it/.test(bench.words) : /demo1 records it/.test(bench.words));
      if (bench.card !== inReport) fail(`set point of the trajectory: the workbench says "${bench.card}", report 05 "${inReport}"`);
      else if (bench.card && named && /set point \d/.test(bench.readout) && bench.row) pass(`the trajectory states the thermostat's set point with its source (${bench.card === "demo2" ? "demo2's record, the same cupo_common.py" : "demo1's own record"}) in the inspector, in the temperature chart and in report 05, and lists the offset from it as not examined`);
      else if (!bench.card && /no set point/.test(bench.row) && !/set point \d/.test(bench.readout)) pass("the trajectory has no set point to state: the absolute temperature is listed as not checked, and no chart draws one");
      else fail(`set point of the trajectory: card "${bench.card}" ("${bench.words.slice(0, 80)}"), not-checked row "${bench.row.slice(0, 80)}", read-outs "${bench.readout.slice(0, 120)}"`);
      await page.goto("theme=dark&lang=en&mode=report");
      await wait(900);
    }
    // the explorer table of section 08: the part rows of a group add up to the group's sum row
    const sums = await page.evaluate(`(() => {
      const seconds = ${SECONDS};
      const bad = [];
      let groups = 0;
      for (const table of document.querySelectorAll("#time table")) {
        for (const group of ["oneoff", "overhead"]) {
          const rows = [...table.querySelectorAll('tr[data-time-group="' + group + '"]')];
          const parts = rows.filter((tr) => tr.dataset.timeKind === "part");
          const sum = rows.find((tr) => tr.dataset.timeKind === "sum");
          if (!parts.length || !sum) continue;
          groups++;
          for (const arm of ["off", "on"]) {
            const read = (tr) => seconds(tr.querySelector('[data-ratio="' + arm + '"]')?.textContent ?? "");
            const total = read(sum);
            const each = parts.map(read);
            if (!total || each.some((part) => !part)) continue;
            const added = each.reduce((all, part) => all + part.value, 0);
            const slack = total.half + each.reduce((all, part) => all + part.half, 0) + 1e-9;
            if (Math.abs(added - total.value) > slack) bad.push(group + " " + arm.toUpperCase() + ": parts add up to " + added.toFixed(2) + " s, the sum row prints " + total.value.toFixed(2) + " s");
          }
        }
      }
      return { groups, bad };
    })()`);
    if (sums.bad.length) fail(`time explorer of section 08: ${sums.bad.join(" | ")}`);
    else if (sums.groups) pass(`time explorer of section 08: the part rows of ${sums.groups} groups add up to their sum rows`);
    // the clock figure of section 03: the ratio printed beside two clocks is their quotient
    const clocks = await page.evaluate(`(async () => {
      const figure = [...document.querySelectorAll("#scaling figure")].find((f) => /core clock/i.test(f.querySelector("h3")?.textContent ?? ""));
      if (!figure) return null;
      [...figure.querySelectorAll("button")].find((b) => /^Table$/i.test(b.textContent.trim()))?.click();
      await new Promise((done) => setTimeout(done, 250));
      const head = [...figure.querySelectorAll("thead th")].map((th) => th.textContent.trim());
      const at = (pattern) => head.findIndex((text) => pattern.test(text));
      const [off, on, ratio] = [at(/Clock OFF/i), at(/Clock ON, MHz/i), at(/ON ÷ OFF/i)];
      const bad = [];
      let n = 0;
      for (const tr of figure.querySelectorAll("tbody tr")) {
        const cells = [...tr.querySelectorAll("td")].map((td) => Number(td.textContent.replace(/,/g, "")));
        if (![cells[off], cells[on], cells[ratio]].every(Number.isFinite)) continue;
        n++;
        const q = cells[on] / cells[off];
        if (Math.abs(q - cells[ratio]) > q * (0.5 / cells[off] + 0.5 / cells[on]) + 0.0005 + 1e-9) bad.push(tr.querySelector("td")?.textContent + ": " + cells[on] + " / " + cells[off] + " = " + q.toFixed(4) + " but printed " + cells[ratio]);
      }
      [...figure.querySelectorAll("button")].find((b) => /^Chart$/i.test(b.textContent.trim()))?.click();
      return { n, bad };
    })()`);
    if (clocks?.bad.length) fail(`clock figure of section 03: ${clocks.bad.slice(0, 4).join(" | ")}`);
    else if (clocks?.n) pass(`clock figure of section 03: ON ÷ OFF is the quotient of the two clocks printed beside it in all ${clocks.n} rows`);
    // the section links: the clicked one is the current one
    const links = await page.evaluate(`[...document.querySelectorAll('.app-report nav a[href^="#"]')].filter((a) => a.closest("ol")).map((a) => a.getAttribute("href"))`);
    const wrong = [];
    for (const href of links) {
      await page.click(`.app-report nav ol a[href="${href}"]`);
      // The report scrolls to the section, and the link is marked when the scroll has arrived. How
      // long that takes depends on what else the machine is doing, so the mark is read every
      // 200 ms (for 6 s at most) instead of once after a fixed pause; when it is the clicked one
      // it must still be the clicked one 600 ms later, so a mark that only passes by does not count.
      const marked = `document.querySelector('.app-report nav ol a[aria-current="true"]')?.getAttribute("href") ?? null`;
      let current = null;
      for (let tries = 0; tries < 30 && current !== href; tries++) {
        await wait(200);
        current = await page.evaluate(marked);
      }
      await wait(600);
      current = await page.evaluate(marked);
      if (current !== href) wrong.push(`${href} -> ${current}`);
    }
    if (links.length && !wrong.length) pass(`report: after a click on each of the ${links.length} section links the clicked one is marked current`);
    else if (links.length) fail(`report: the section link clicked is not the one marked current (${wrong.join(", ")})`);
    // names, not identifiers: no lower-case id of a result file in what the story and the report print
    const ids = keys.filter((key) => !key.startsWith("edge") && key !== "trajectory" && /[a-z]/.test(key) && key !== key.toUpperCase());
    const idsIn = `((root) => { const clone = root.cloneNode(true); clone.querySelectorAll("code, pre, kbd, [data-verbatim], select").forEach((e) => e.remove()); const text = clone.textContent; return ${JSON.stringify(ids)}.filter((id) => id !== "p38").flatMap((id) => { const m = new RegExp("(^|[^\\\\w.-])" + id.replace(/[.]/g, "\\\\.") + "($|[^\\\\w.-])").exec(text); return m ? [id + " in \\"" + text.slice(Math.max(0, m.index - 40), m.index + id.length + 30).replace(/\\s+/g, " ").trim() + "\\""] : []; }); })`;
    const raw = { report: await page.evaluate(`${idsIn}(document.querySelector(".app-report"))`), story: [] };
    for (const scene of [3, 4, 7]) {
      await page.goto(`theme=dark&lang=en&mode=story&scene=${scene}`);
      await page.settle(300);
      raw.story.push(...(await page.evaluate(`${idsIn}(document.querySelector(".rp-story"))`)));
    }
    if (!raw.report.length && !raw.story.length) pass("story and report name the systems as proteins are named, not by the ids of the result file");
    else fail(`raw ids of the result file in the visible text: report ${JSON.stringify(raw.report)}, story ${JSON.stringify([...new Set(raw.story)])}`);
  }

  // 14: the story as a presenter uses it: back from the evidence at the same scene; the arrow keys still change scene after a click in a 3D view
  {
    await page.goto("theme=dark&lang=en&mode=story&scene=4");
    await page.settle(300);
    const evidence = await page.evaluate(`(() => { const b = [...document.querySelectorAll(".rp-story footer button")].find((e) => /evidence/.test(e.textContent)); b?.click(); return !!b; })()`);
    await wait(700);
    const inReport = await page.evaluate(`document.querySelector(".app")?.getAttribute("data-mode")`);
    await page.click(".mode-tab:nth-child(2)");
    await page.settle(400);
    const returned = await sceneTitle();
    await page.goto("theme=dark&lang=en&mode=story&scene=4");
    await page.settle(300);
    const fourth = await sceneTitle();
    if (evidence && inReport === "report" && returned === fourth) pass(`the story comes back from the evidence in the report at the scene it left ("${returned}")`);
    else fail(`the story: evidence button ${evidence}, mode after it "${inReport}", scene on return "${returned}" (expected "${fourth}")`);
    if (webgl && keys.includes("trajectory")) {
      await page.goto("theme=dark&lang=en&mode=story&scene=1");
      await page.settle(500);
      const from = await sceneTitle();
      const view = await page.boxOf(".rp-slot-layer [data-mol-phase]");
      if (view) {
        await page.press(view.x + view.w * 0.5, view.y + view.h * 0.4);
        await page.key("ArrowRight", "ArrowRight", 39);
        await wait(500);
        const to = await sceneTitle();
        if (to && to !== from) pass(`the story: after a click in the 3D view the right arrow still changes the scene ("${from}" -> "${to}")`);
        else fail(`the story: after a click in the 3D view the right arrow no longer changes the scene (still "${to}")`);
      }
    }
  }

  // 15: windows smaller than the two the page was drawn for
  {
    const chrome = `(() => {
      const bar = document.querySelector(".top-bar");
      const view = document.querySelector(".wb-view");
      const sentence = document.querySelector("[data-sentence]");
      return {
        outside: [...(bar?.children ?? [])].filter((e) => { const r = e.getBoundingClientRect(); return r.width > 0 && (r.right > window.innerWidth + 0.5 || r.left < -0.5); }).map((e) => e.className || e.tagName),
        // the top of the bar, counted from under the banner a sample or a simulated run carries above it
        barTop: bar ? Math.round(bar.getBoundingClientRect().top - (document.querySelector(".app-banner")?.getBoundingClientRect().height ?? 0)) : null,
        scrollTop: document.documentElement.scrollTop + document.body.scrollTop,
        view: view ? Math.round(view.getBoundingClientRect().height) : 0,
        sentence: sentence ? Math.round(sentence.getBoundingClientRect().width) : 0,
        clipped: [...document.querySelectorAll(".mini-title, .mini-readout")].filter((e) => e.getBoundingClientRect().width > 0 && (e.scrollWidth > e.clientWidth + 1 || (e.classList.contains("mini-readout") && e.scrollHeight > e.clientHeight + 2))).map((e) => e.textContent.trim().slice(0, 50)),
        // a heading of the project list that is cut where the list is on screen
        heads: [...document.querySelectorAll(".pl-head > span")].filter((e) => e.getBoundingClientRect().width > 0 && e.getBoundingClientRect().right > 0 && e.scrollWidth > e.clientWidth + 1).map((e) => e.textContent.trim()),
        // a tick label of a small chart that does not print its tick (a tick at 0.25 printed as "0.3")
        ticks: [...document.querySelectorAll(".mini [data-tick]")].filter((e) => { const printed = Number(e.textContent.replace(/\\u2212/g, "-").replace(/,/g, "")); const tick = Number(e.getAttribute("data-tick")); return !(Math.abs(printed - tick) <= 1e-9 * Math.max(1, Math.abs(tick))); }).map((e) => e.getAttribute("data-tick") + ' printed as "' + e.textContent + '"'),
        // a text of a small chart that leaves its drawing is cut there: "−450,000" printed as "0,000", "1.00" as "1.0("
        charts: document.querySelectorAll(".mini svg").length,
        outsideText: [...document.querySelectorAll(".mini svg")].flatMap((svg) => {
          const box = svg.getBoundingClientRect();
          if (box.width < 1 || box.height < 1) return [];
          return [...svg.querySelectorAll("text")].flatMap((text) => {
            if (!text.textContent.trim()) return [];
            const r = text.getBoundingClientRect();
            const by = Math.max(box.left - r.left, r.right - box.right, box.top - r.top, r.bottom - box.bottom);
            return by > 1 ? ['"' + text.textContent.trim() + '" by ' + by.toFixed(1) + "px"] : [];
          });
        }),
        // two texts of the same chart that run into each other: the title of the x axis and a tick label on its line ("samples" over "0.0")
        colliding: [...document.querySelectorAll(".mini svg")].flatMap((svg) => {
          const title = svg.querySelector("[data-x-title]");
          if (!title || !title.textContent.trim()) return [];
          const t = title.getBoundingClientRect();
          return [...svg.querySelectorAll("text")].flatMap((text) => {
            if (text === title || !text.textContent.trim()) return [];
            const r = text.getBoundingClientRect();
            // on the line of the title only: the lowest label of the y axis stands above it, a line higher
            const overlap = Math.min(t.right, r.right) - Math.max(t.left, r.left);
            return overlap > 0.5 && Math.abs(r.top - t.top) < 3 ? ['"' + title.textContent.trim() + '" and "' + text.textContent.trim() + '" by ' + overlap.toFixed(1) + "px"] : [];
          });
        }),
        // a 3D view is on show, but the controls that need nothing but a view (reset view, save PNG, spin) are greyed out
        dead: document.querySelector('.wb-view [data-mol-phase="ready"]') ? [...document.querySelectorAll(".wb-rail-left .wb-panel .btn")].filter((e) => e.disabled).map((e) => e.textContent.trim()) : [],
      };
    })()`;
    for (const [w, h] of [[1280, 720], [1024, 700], [800, 700]]) {
      await page.resize(w, h);
      const problems = [];
      for (const key of kinds) {
        await page.goto(`theme=light&lang=en&sel=${key}`);
        await page.settle(webgl ? 500 : 100);
        await page.evaluate(MID_FLIGHT);
        await wait(250);
        const state = await page.evaluate(chrome);
        await page.shot(`${w}x${h}_light_en_wb_${key}`);
        if (state.outside.length) problems.push(`"${key}": parts of the top bar are outside the window (${state.outside.join(", ")})`);
        if (state.view < 200) problems.push(`"${key}": the view is only ${state.view}px high`);
        if (state.sentence < 240) problems.push(`"${key}": the sentence of the stage is only ${state.sentence}px wide`);
        if (state.scrollTop !== 0 || state.barTop !== 0) problems.push(`"${key}": the document is scrolled (scrollTop ${state.scrollTop}, top bar at ${state.barTop})`);
        if (w >= 1280 && state.clipped.length) problems.push(`"${key}": a chart heading is cut (${state.clipped.join(" | ")})`);
        if (state.heads.length) problems.push(`"${key}": a heading of the project list is cut (${state.heads.join(" | ")})`);
        if (state.ticks.length) problems.push(`"${key}": a tick label does not print its tick (${state.ticks.slice(0, 3).join(" | ")})`);
        if (state.outsideText.length) problems.push(`"${key}": a text of a small chart is outside its drawing (${state.outsideText.slice(0, 3).join(" | ")})`);
        if (state.colliding.length) problems.push(`"${key}": two texts of a small chart overlap (${state.colliding.slice(0, 3).join(" | ")})`);
        if (webgl && state.dead.length) problems.push(`"${key}": a view is on show but "${state.dead.join('", "')}" is greyed out`);
      }
      if (problems.length) fail(`${w}x${h}: ${problems.slice(0, 5).join("; ")}`);
      else if (kinds.length) pass(`${w}x${h}: the top bar is inside the window, every view is at least 200 px high and every stage sentence at least 240 px wide (${kinds.length} selections)`);
    }
    // no control can scroll the document out from under the shell: the rail wheeled down, every checkbox clicked, forty Tabs
    await page.resize(1280, 720);
    await page.goto(`theme=dark&lang=en${edgeKey ? `&sel=${edgeKey}` : ""}`);
    await page.settle(300);
    const rail = await page.boxOf(".wb-rail-left .wb-rail-scroll");
    if (rail) {
      await page.wheel(rail.x + rail.w / 2, rail.y + rail.h / 2, 600);
      const boxes = await page.evaluate(`[...document.querySelectorAll(".wb-rail-left .chk")].map((label) => { label.scrollIntoView({ block: "nearest" }); const r = label.getBoundingClientRect(); return { x: r.left + 8, y: r.top + r.height / 2, disabled: label.classList.contains("chk-disabled") }; })`);
      for (const box of boxes) if (!box.disabled) await page.press(box.x, box.y);
      for (const box of boxes) if (!box.disabled) await page.press(box.x, box.y);
      for (let i = 0; i < 40; i++) await page.key("Tab", "Tab", 9);
      const held = await page.evaluate(`({ scrollTop: document.documentElement.scrollTop + document.body.scrollTop, barTop: Math.round(document.querySelector(".top-bar").getBoundingClientRect().top - (document.querySelector(".app-banner")?.getBoundingClientRect().height ?? 0)), scrollable: document.documentElement.scrollHeight - window.innerHeight })`);
      if (held.scrollTop === 0 && held.barTop === 0) pass(`1280x720: after wheeling the rail, clicking its ${boxes.length} checkboxes and 40 Tabs the document has not scrolled`);
      else fail(`1280x720: the document scrolled under the shell (scrollTop ${held.scrollTop}, top bar at ${held.barTop})`);
    }
    // The same charts at the two sizes the page was drawn for, in both languages, and with every
    // choice of the switch above them on show in turn: T, ρ and U of the race, throughput and
    // convergence of a leg. A label of six digits or a title in another language must fit as well.
    for (const [w, h] of [[1440, 900], [1920, 1080]]) {
      await page.resize(w, h);
      const cut = [];
      let charts = 0;
      let looks = 0;
      for (const lang of quick ? ["en"] : ["en", "zh"]) {
        for (const key of kinds) {
          await page.goto(`theme=dark&lang=${lang}&sel=${key}`);
          await page.settle(200);
          await page.evaluate(AT_END);
          const tabs = await page.evaluate(`[...document.querySelectorAll(".wb-legend .seg-item")].map((b) => b.getAttribute("data-value"))`);
          for (const tab of tabs.length ? tabs : [null]) {
            if (tab !== null) {
              await page.click(`.wb-legend .seg-item[data-value="${tab}"]`);
              await wait(150);
              // a chart that was just switched in is drawn up to the playhead again
              await page.evaluate(AT_END);
              await wait(shots ? 250 : 60);
            }
            const state = await page.evaluate(chrome);
            const where = `${key}${tab ? ` [${tab}]` : ""}${lang === "zh" ? " (中文)" : ""}`;
            charts += state.charts;
            looks++;
            cut.push(
              ...state.clipped.map((text) => `${where}: ${text}`),
              ...state.heads.map((text) => `${where}: list heading "${text}"`),
              ...state.ticks.map((text) => `${where}: tick ${text}`),
              ...state.outsideText.map((text) => `${where}: outside its chart ${text}`),
              ...state.colliding.map((text) => `${where}: overlapping ${text}`),
              ...(webgl ? state.dead.map((text) => `${where}: "${text}" greyed out beside a view`) : []),
            );
            if (shots && tab !== null && lang === "en") await page.shot(`${w}x${h}_dark_en_wb_${key}_charts_${tab}`);
          }
        }
      }
      if (cut.length) fail(`${w}x${h}: a chart heading or read-out is cut, a tick label is not its tick, a text of a small chart leaves its drawing or runs into another, or a control is dead (${cut.slice(0, 6).join(" | ")})`);
      else if (kinds.length) pass(`${w}x${h}: no title, read-out or list heading is cut, every tick label of a small chart prints its tick, every text of ${charts} small charts lies inside its drawing and clear of the axis title (${looks} looks: every choice of the chart switch, ${quick ? "English" : "both languages"}), and a view on show can be reset and saved`);
    }
    await page.resize(1440, 900);
  }

  // 16: the page in Chinese is in Chinese
  {
    const left = [];
    for (const key of kinds) {
      await page.goto(`theme=dark&lang=zh&sel=${key}`);
      await page.settle(300);
      for (const text of await page.evaluate(`${ENGLISH_LEFT}(document.querySelector(".wb"))`)) left.push(`workbench ${key}: ${text}`);
    }
    for (let scene = 1; scene <= 7; scene++) {
      await page.goto(`theme=dark&lang=zh&mode=story&scene=${scene}`);
      await page.settle(300);
      for (const text of await page.evaluate(`${ENGLISH_LEFT}(document.querySelector(".rp-story"))`)) left.push(`story ${scene}: ${text}`);
    }
    await page.goto("theme=dark&lang=zh&mode=report");
    await wait(900);
    for (const entry of await page.evaluate(`[...document.querySelectorAll("[data-report-section]")].flatMap((section) => ${ENGLISH_LEFT}(section).map((text) => section.id + ": " + text))`)) left.push(`report ${entry}`);
    if (left.length) fail(`${left.length} texts are English although the page is in Chinese: ${left.slice(0, 12).join(" | ")}`);
    else pass("in Chinese, no visible text of the workbench, the story or the report is an English phrase (identifiers, quoted file strings and the declared method prose apart)");
    if (left.length && shots) writeFileSync(join(shots, "english_left.txt"), left.join("\n"));
  }

  // 17: the report on paper: laid out for the sheet, nothing is clipped and nothing leaves it
  {
    await page.goto("theme=dark&lang=en&mode=report");
    await wait(900);
    await page.evaluate(`(() => { document.documentElement.classList.add("printing"); window.dispatchEvent(new Event("resize")); window.dispatchEvent(new Event("beforeprint")); })()`);
    await page.media("print");
    await wait(900);
    const paper = await page.evaluate(`(() => {
      const root = document.querySelector(".app-report > .rp");
      if (!root) return null;
      const sheet = root.getBoundingClientRect();
      const bad = [];
      for (const e of root.querySelectorAll("*")) {
        const r = e.getBoundingClientRect();
        if (r.width < 1 || r.height < 1) continue;
        const style = getComputedStyle(e);
        if (style.display === "none" || style.visibility === "hidden") continue;
        const what = (e.tagName.toLowerCase() + "." + String(e.className?.baseVal ?? e.className).split(" ").slice(0, 2).join(".")).slice(0, 60);
        if (style.overflowX !== "visible" && e.scrollWidth > e.clientWidth + 1 && !e.closest("svg")) bad.push("clipped: " + what);
        else if (style.overflowY !== "visible" && e.scrollHeight > e.clientHeight + 1 && !e.closest("svg") && e.clientHeight > 0) bad.push("clipped in height: " + what);
        else if (r.right > sheet.right + 1.5 && !e.closest("svg")) bad.push("beyond the sheet by " + Math.round(r.right - sheet.right) + "px: " + what);
        else {
          // nothing leaves its own panel either: a line fitted to the screen's width must be fitted to the sheet's as well
          const panel = e.parentElement?.closest(".panel");
          const edge = panel ? panel.getBoundingClientRect().right : null;
          if (edge !== null && r.right > edge + 1.5 && !e.closest("svg") && style.position !== "absolute" && style.position !== "fixed") bad.push("beyond its panel by " + Math.round(r.right - edge) + "px: " + what);
        }
      }
      const footer = document.querySelector(".app-status");
      return { bad: [...new Set(bad)], width: Math.round(sheet.width), footerBelow: footer ? footer.getBoundingClientRect().top >= sheet.bottom - 2 : null, bar: getComputedStyle(document.querySelector(".top-bar")).display };
    })()`);
    await page.shot("print_report_top");
    await page.media("");
    await page.evaluate(`(() => { document.documentElement.classList.remove("printing"); window.dispatchEvent(new Event("resize")); })()`);
    if (paper && !paper.bad.length && paper.footerBelow !== false && paper.bar === "none") pass(`print: the report is laid out ${paper.width}px wide for the sheet; nothing is clipped, nothing leaves the sheet, and the footer follows the content`);
    else fail(`print: ${paper ? `${paper.bad.length} elements are clipped or leave the sheet (${paper.bad.slice(0, 6).join(" | ")}); footer after the content: ${paper.footerBelow}; top bar: ${paper.bar}` : "no report to lay out"}`);
    // the two modes that are things to use say on paper where the printable form is
    await page.goto("theme=dark&lang=en");
    await page.settle(200);
    await page.media("print");
    await wait(300);
    const note = await page.evaluate(`({ note: getComputedStyle(document.querySelector(".print-note")).display, wb: getComputedStyle(document.querySelector(".wb")).display })`);
    await page.media("");
    if (note.note !== "none" && note.wb === "none") pass("print: the workbench does not print itself; one line names the report as the printable form");
    else fail(`print in the workbench: the note is "${note.note}", the workbench "${note.wb}"`);
  }

  // 10: the console
  if (page.problems.length) fail(`console: ${[...new Set(page.problems)].slice(0, 6).join(" | ")}`);
  else pass("no console error, warning or exception");
} finally {
  // the browser is asked to close and given a moment to do so, so that its helper processes have let go of the profile when it is removed
  const gone = new Promise((done) => child.once("exit", done));
  try {
    await Promise.race([call("Browser.close"), wait(3000)]);
  } catch {
    // already gone
  }
  await Promise.race([gone, wait(5000)]);
  cleanUp();
}
if (shots) console.log(`\npictures: ${shots}`);
console.log(failures.length ? `\ncheck_page: ${failures.length} FAILED` : "\ncheck_page: all checks passed");
process.exit(failures.length ? 1 : 0);
