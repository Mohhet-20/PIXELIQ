// Browser smoke test for a running PIXELIQ stack (backend + Vite or a static build behind a proxy).
//
// Drives headless Chrome or Edge over the DevTools protocol (no extra dependencies; Node >= 22 for WebSocket):
// uploads real images through the UI, then visits history, a saved result, an unknown id and the model page at
// desktop (1366 px), tablet (820 px) and phone (390 px) widths, checks keyboard behaviour (file picker, focus
// ring, result focus, heatmap arrow keys), runs basic accessibility checks and records console errors and
// screenshots.
//
//   node scripts/browser-smoke.mjs --base http://127.0.0.1:5173 --out ./smoke \
//     --valid scene.png --valid blur.png --invalid truncated.png [--chrome "C:/.../chrome.exe"]
//
// Exits non-zero if any check fails. It writes to the database of the running backend: point the backend at a
// throwaway database (PIXELIQ_DATABASE_URL) before running it.

import { spawn } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, join, resolve } from "node:path";

const options = { base: "http://127.0.0.1:5173", out: "smoke-output", chrome: null, valid: [], invalid: [] };
const argv = process.argv.slice(2);
for (let i = 0; i < argv.length; i += 2) {
  const key = argv[i]?.replace(/^--/, "");
  const value = argv[i + 1];
  if (!key || value === undefined || !(key in options))
    throw new Error(`unknown or incomplete option ${argv[i]}`);
  if (Array.isArray(options[key])) options[key].push(resolve(value));
  else options[key] = value;
}
if (options.valid.length === 0) throw new Error("give at least one --valid image");

const CHROME_CANDIDATES = [
  "C:/Program Files/Google/Chrome/Application/chrome.exe",
  "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
  "/usr/bin/google-chrome",
  "/usr/bin/chromium",
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
];
const chromePath = options.chrome ?? CHROME_CANDIDATES.find((path) => existsSync(path));
if (!chromePath) throw new Error("no Chrome or Edge found; pass --chrome");

const outDir = resolve(options.out);
mkdirSync(outDir, { recursive: true });
const checks = [];
const consoleErrors = [];
const networkErrors = [];

function check(name, ok, detail = "") {
  checks.push({ name, ok: Boolean(ok), detail });
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${detail ? `  (${detail})` : ""}`);
}

const sleep = (ms) => new Promise((done) => setTimeout(done, ms));

class Cdp {
  constructor(socket) {
    this.socket = socket;
    this.nextId = 0;
    this.pending = new Map();
    this.listeners = [];
    socket.addEventListener("message", (event) => {
      const message = JSON.parse(event.data);
      const waiter = message.id === undefined ? undefined : this.pending.get(message.id);
      if (waiter) {
        this.pending.delete(message.id);
        if (message.error) waiter.reject(new Error(message.error.message));
        else waiter.resolve(message.result);
      } else {
        for (const listener of this.listeners) listener(message);
      }
    });
  }

  send(method, params = {}) {
    const id = ++this.nextId;
    this.socket.send(JSON.stringify({ id, method, params }));
    return new Promise((resolveCall, rejectCall) =>
      this.pending.set(id, { resolve: resolveCall, reject: rejectCall }),
    );
  }
}

const profile = mkdtempSync(join(tmpdir(), "pixeliq-smoke-"));
const browser = spawn(
  chromePath,
  [
    "--headless=new",
    "--remote-debugging-port=0",
    `--user-data-dir=${profile}`,
    "--no-first-run",
    "--no-default-browser-check",
    "--disable-extensions",
    "about:blank",
  ],
  { stdio: "ignore" },
);

let cdp;
try {
  const portFile = join(profile, "DevToolsActivePort");
  for (let i = 0; i < 100 && !existsSync(portFile); i++) await sleep(100);
  const port = readFileSync(portFile, "utf8").split("\n")[0];
  const targets = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
  const page = targets.find((target) => target.type === "page");
  const socket = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((opened, failed) => {
    socket.addEventListener("open", opened);
    socket.addEventListener("error", failed);
  });
  cdp = new Cdp(socket);
  cdp.listeners.push((message) => {
    if (message.method === "Runtime.exceptionThrown") {
      consoleErrors.push(message.params.exceptionDetails.exception?.description ?? "exception");
    } else if (message.method === "Runtime.consoleAPICalled" && message.params.type === "error") {
      consoleErrors.push(message.params.args.map((arg) => arg.value ?? arg.description).join(" "));
    } else if (message.method === "Log.entryAdded" && message.params.entry.level === "error") {
      const entry = message.params.entry;
      (entry.source === "network" ? networkErrors : consoleErrors).push(
        `${entry.text} ${entry.url ?? ""}`.trim(),
      );
    }
  });
  await Promise.all([
    cdp.send("Page.enable"),
    cdp.send("Runtime.enable"),
    cdp.send("Log.enable"),
    cdp.send("DOM.enable"),
  ]);
  await run();
} catch (error) {
  check("smoke run completed", false, String(error?.stack ?? error));
} finally {
  browser.kill();
  await sleep(300);
  try {
    rmSync(profile, { recursive: true, force: true, maxRetries: 10, retryDelay: 300 });
  } catch (error) {
    // Windows can keep the closed browser's profile locked for a moment; a leftover temp folder is harmless.
    console.warn(`could not remove the temporary browser profile ${profile}: ${String(error)}`);
  }
}

check("no JavaScript errors in the console", consoleErrors.length === 0, consoleErrors.join(" | "));
writeFileSync(
  join(outDir, "summary.json"),
  JSON.stringify({ chrome: chromePath, checks, consoleErrors, networkErrors }, null, 2),
);
const failed = checks.filter((entry) => !entry.ok);
console.log(
  `\n${checks.length - failed.length}/${checks.length} checks passed; screenshots and summary.json in ${outDir}`,
);
process.exit(failed.length === 0 ? 0 : 1);

async function evaluate(expression) {
  const result = await cdp.send("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true });
  if (result.exceptionDetails) throw new Error(`page script failed: ${result.exceptionDetails.text}`);
  return result.result.value;
}

async function waitFor(expression, what, timeoutMs = 30000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    // Elements cannot be returned by value: report them as true.
    const value = await evaluate(
      `(() => { const v = (${expression}); return v instanceof Node ? true : v; })()`,
    );
    if (value) return value;
    await sleep(100);
  }
  throw new Error(`timed out waiting for ${what}`);
}

async function open(path) {
  await cdp.send("Page.navigate", { url: new URL(path, options.base).href });
  await waitFor("document.readyState === 'complete' && !!document.querySelector('main')", `page ${path}`);
}

async function viewport(width, height, mobile) {
  await cdp.send("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile });
}

async function screenshot(name) {
  await sleep(300); // let 150 ms colour transitions and entrance animations finish
  const { cssContentSize } = await cdp.send("Page.getLayoutMetrics");
  const { data } = await cdp.send("Page.captureScreenshot", {
    format: "png",
    captureBeyondViewport: true,
    clip: { x: 0, y: 0, width: cssContentSize.width, height: cssContentSize.height, scale: 1 },
  });
  writeFileSync(join(outDir, `${name}.png`), Buffer.from(data, "base64"));
}

function auditScript() {
  return `(() => {
  const issues = [];
  const name = (el) => (el.getAttribute("aria-label") || el.textContent || el.getAttribute("title") || "").trim();
  document.querySelectorAll("img").forEach((img) => { if (!img.hasAttribute("alt")) issues.push("img without alt"); });
  document.querySelectorAll("button, a[href]").forEach((el) => { if (!name(el)) issues.push(el.tagName + " without a name"); });
  document.querySelectorAll("input:not([type=hidden]), select, textarea").forEach((el) => {
    if (!(el.labels && el.labels.length) && !el.getAttribute("aria-label") && !el.getAttribute("aria-labelledby"))
      issues.push(el.tagName + " without a label");
  });
  const h1 = document.querySelectorAll("h1").length;
  if (h1 !== 1) issues.push(h1 + " h1 elements");
  let previous = 0;
  document.querySelectorAll("h1, h2, h3, h4, h5, h6").forEach((h) => {
    const level = Number(h.tagName[1]);
    if (previous && level > previous + 1) issues.push("heading skips h" + previous + " -> h" + level + ": " + h.textContent.trim().slice(0, 40));
    previous = level;
  });
  if (!document.documentElement.lang) issues.push("no lang attribute");
  if (!document.querySelector("main")) issues.push("no main landmark");
  const ids = [...document.querySelectorAll("[id]")].map((el) => el.id);
  if (new Set(ids).size !== ids.length) issues.push("duplicate ids");
  const overflow = document.documentElement.scrollWidth - document.documentElement.clientWidth;
  if (overflow > 1) issues.push("page scrolls horizontally by " + overflow + "px");
  return issues;
})()`;
}

async function audit(label) {
  const issues = await evaluate(auditScript());
  check(`accessibility basics: ${label}`, issues.length === 0, issues.join("; "));
}

async function press(key, keyCode) {
  for (const type of ["keyDown", "keyUp"])
    await cdp.send("Input.dispatchKeyEvent", { type, key, code: key, windowsVirtualKeyCode: keyCode });
}

async function upload(file) {
  await open("/");
  const { root } = await cdp.send("DOM.getDocument");
  const { nodeId } = await cdp.send("DOM.querySelector", {
    nodeId: root.nodeId,
    selector: "input[type=file]",
  });
  await cdp.send("DOM.setFileInputFiles", { nodeId, files: [file] });
  await waitFor(
    `[...document.querySelectorAll("button")].some((b) => b.textContent.trim() === "Analyse image")`,
    "preview",
  );
  await evaluate(
    `[...document.querySelectorAll("button")].find((b) => b.textContent.trim() === "Analyse image").click()`,
  );
  return waitFor(
    `document.querySelector("[data-testid=analysis-view]") ? "result" : document.querySelector("[role=alert]") ? "error" : ""`,
    `analysis of ${basename(file)}`,
  );
}

async function run() {
  await viewport(1366, 900, false);
  await open("/");
  check(
    "analyse page renders",
    (await evaluate("document.querySelector('h1')?.textContent")) === "Analyse an image",
  );
  await audit("analyse page (desktop)");

  // Keyboard: the file picker must be reachable with Tab.
  let reached = false;
  for (let i = 0; i < 12 && !reached; i++) {
    await cdp.send("Input.dispatchKeyEvent", {
      type: "keyDown",
      key: "Tab",
      code: "Tab",
      windowsVirtualKeyCode: 9,
    });
    await cdp.send("Input.dispatchKeyEvent", {
      type: "keyUp",
      key: "Tab",
      code: "Tab",
      windowsVirtualKeyCode: 9,
    });
    reached = await evaluate("document.activeElement?.type === 'file'");
  }
  check("file input reachable by keyboard", reached);
  // The input is visually hidden, so the focus ring must be drawn on the drop zone around it.
  check(
    "drop zone shows a focus ring for the keyboard-focused file input",
    (await evaluate("getComputedStyle(document.activeElement.closest('label')).outlineStyle")) === "solid",
  );

  const results = [];
  for (const [index, file] of options.valid.entries()) {
    const outcome = await upload(file);
    const facts = await evaluate(`(() => {
      const view = document.querySelector("[data-testid=analysis-view]");
      if (!view) return null;
      const cards = [...view.querySelectorAll("[data-testid^=defect-]")];
      return {
        id: view.querySelector("a[href^='/analyses/']")?.getAttribute("href")?.split("/").pop() ?? null,
        detected: [...view.querySelectorAll("p")].map((p) => p.textContent).find((t) => /presence models/.test(t)) ?? null,
        disagreementNote: view.querySelector("[aria-label='Model disagreement']")?.textContent ?? null,
        cards: cards.length,
        cardsMarkedDisagree: cards.filter((card) => card.textContent.includes("Models disagree")).map((card) => card.dataset.testid),
        uncalibratedSeverityLabels: cards.filter((card) => card.textContent.includes("uncalibrated scores")).length,
        preview: !!view.querySelector("img[alt^='Analysed image']"),
        regionalTiles: view.querySelectorAll("[data-testid=regional-tile]").length,
      };
    })()`);
    results.push({ file: basename(file), outcome, ...facts });
    check(
      `upload ${basename(file)} shows a result`,
      outcome === "result" && facts?.cards === 6,
      JSON.stringify(facts),
    );
    check(
      `${basename(file)}: severity labelled uncalibrated on all 6 cards`,
      facts?.uncalibratedSeverityLabels === 6,
    );
    check(`${basename(file)}: regional measurement map drawn (16 tiles)`, facts?.regionalTiles === 16);
    if (index === 0) {
      // A new result takes the keyboard focus (and is announced), and the same file is not resubmitted silently.
      const focused = await waitFor(
        "document.activeElement?.hasAttribute('data-result-heading')",
        "focus on the result heading",
        5000,
      ).catch(() => false);
      check("focus moves to the new result's heading", focused === true);
      check(
        "analysed file offers 'Analyse again', not a second plain submit",
        await evaluate(
          `[...document.querySelectorAll("button")].some((b) => b.textContent.trim() === "Analyse again")`,
        ),
      );
      // Heatmap: one tab stop; arrow keys move between tiles and the readout follows.
      await evaluate(`document.querySelector("[data-testid=regional-tile][tabindex='0']").focus()`);
      await press("ArrowRight", 39);
      await press("ArrowDown", 40);
      const readout = await evaluate(
        `document.querySelector("[data-testid=tile-readout]")?.textContent ?? ""`,
      );
      check(
        "heatmap tiles: arrow keys move focus and the readout follows",
        readout.startsWith("Row 2, column 2:"),
        readout,
      );
      await screenshot("desktop-result");
    }
  }
  writeFileSync(join(outDir, "uploads.json"), JSON.stringify(results, null, 2));

  for (const file of options.invalid) {
    const outcome = await upload(file);
    const text = await evaluate("document.querySelector('[role=alert]')?.textContent ?? ''");
    check(
      `invalid ${basename(file)} shows the server's error`,
      outcome === "error" && /Code\s*[A-Z_]+/.test(text),
      text,
    );
    await screenshot("desktop-upload-error");
  }

  // Batch page: every valid and invalid file in one request, one row each.
  await open("/batch");
  {
    const { root } = await cdp.send("DOM.getDocument");
    const { nodeId } = await cdp.send("DOM.querySelector", {
      nodeId: root.nodeId,
      selector: "input[type=file]",
    });
    const batchFiles = [...options.valid, ...options.invalid];
    await cdp.send("DOM.setFileInputFiles", { nodeId, files: batchFiles });
    await evaluate(
      `[...document.querySelectorAll("button")].find((b) => b.textContent.trim().startsWith("Analyse "))?.click()`,
    );
    await waitFor(`document.querySelector("[aria-label='Batch results']")`, "batch results");
    const rows = await evaluate(
      `[...document.querySelectorAll("[data-testid=batch-row]")].map((r) => r.textContent)`,
    );
    const failedRows = rows.filter((text) => text.includes("Failed")).length;
    check(
      "batch page: one row per file, invalid files reported as failed",
      rows.length === batchFiles.length && failedRows === options.invalid.length,
      `${rows.length} rows, ${failedRows} failed`,
    );
    check(
      "batch summary counts shown",
      await evaluate(`!!document.querySelector("[aria-label='Batch summary']")`),
    );
    await audit("batch (desktop)");
    await screenshot("desktop-batch");
  }

  await open("/history");
  await waitFor("document.querySelector('table') || document.querySelector('[role=alert]')", "history table");
  const rows = await evaluate("document.querySelectorAll('tbody tr').length");
  check("history lists stored analyses", rows >= options.valid.length, `${rows} rows`);
  // Each page names the browser tab (WCAG 2.4.2), also after client-side navigation.
  check("page title names the page", (await evaluate("document.title")) === "History · PIXELIQ");
  await audit("history (desktop)");
  await screenshot("desktop-history");
  // Order and filters come from the URL, so a reload or shared link keeps the view.
  await open("/history?sort=created_at");
  await waitFor("document.querySelector('table')", "history table, oldest first");
  check(
    "history order is read from the URL",
    (await evaluate(`[...document.querySelectorAll("select")].at(-1)?.value`)) === "created_at",
  );

  const savedId = results.find((entry) => entry.id)?.id;
  await open(`/analyses/${savedId}`);
  await waitFor("document.querySelector('[data-testid=analysis-view]')", "saved analysis");
  const notStored = await evaluate("document.body.textContent.includes('The image itself is not stored')");
  check("saved result loads and says the image is not stored", notStored);
  await audit("saved result (desktop)");
  await screenshot("desktop-saved-result");

  await open("/analyses/00000000-0000-4000-8000-000000000000");
  await waitFor(
    "document.body.textContent.includes('This analysis does not exist')",
    "not-found state",
    10000,
  );
  check("unknown analysis id shows a not-found state", true);

  await open("/model");
  await waitFor("document.body.textContent.includes('Decision thresholds')", "model page");
  check("model page renders the release", await evaluate("document.body.textContent.includes('pixeliq-')"));
  await audit("model page (desktop)");
  await screenshot("desktop-model");

  for (const [width, height, device] of [
    [820, 1180, "tablet"],
    [390, 844, "phone"],
  ]) {
    await viewport(width, height, true);
    for (const [path, label] of [
      ["/", "analyse"],
      ["/batch", "batch"],
      ["/history", "history"],
      [`/analyses/${savedId}`, "saved-result"],
      ["/model", "model"],
    ]) {
      await open(path);
      await sleep(500);
      await audit(`${label} (${String(width)} px ${device} width)`);
      await screenshot(`${device}-${label}`);
    }
  }
}
