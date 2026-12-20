// Drives both pages in headless Chrome on a bucket new from build_fixture.py and prints one JSON line per check.
// Usage: node examples/plain/check.mjs <speakers-url> <clips-url> [shots-dir]
import { launch } from "./browser.mjs";

const [speakersUrl, clipsUrl, shots] = process.argv.slice(2);
let failed = 0;
const check = (name, ok, detail) => { if (!ok) failed++; console.log(JSON.stringify({ check: name, pass: Boolean(ok), detail })); };
const browser = await launch({ args: ["--autoplay-policy=no-user-gesture-required"] });

async function open(url, name) {
  const page = await (await browser.newContext({ viewport: { width: 1400, height: 1000 } })).newPage();
  const errors = [];
  page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
  page.on("pageerror", (e) => errors.push(String(e)));
  const ready = async () => {
    await page.goto(url);
    await page.waitForFunction(() => document.body.hasAttribute("data-ready") && document.getElementById("list").rows.length,
      null, { timeout: 10000 });
  };
  await ready();
  check(`${name}: loads with no console errors`, errors.length === 0, errors);
  return { page, errors, reload: ready };
}

async function plays(page, name) {
  await page.evaluate(() => document.getElementById("player").play());
  const ok = await page.waitForFunction(() => document.getElementById("player").time > 0.5, null, { timeout: 5000 }).then(() => true, () => false);
  await page.evaluate(() => document.getElementById("player").pause());
  check(`${name}: plays`, ok, await page.evaluate(() => document.getElementById("player").time));
}

// ---- speakers: name the voice of the first section, reload, the name is still there ----
{
  const { page, errors, reload } = await open(speakersUrl, "speakers");
  await plays(page, "speakers");
  await page.evaluate(() => document.getElementById("player").seek(0.5, "click"));
  const voice = await page.evaluate(() => document.body.dataset.target && document.getElementById("player").rows.find((r) => r.id === document.body.dataset.target).voice);
  await page.locator("#name .te-input").click();
  await page.keyboard.type("Check Person");
  await page.keyboard.press("Enter");
  const named = () => page.waitForFunction((v) => document.getElementById("player").rows.some((r) => r.voice === v && r.name === "Check Person"),
    voice, { timeout: 5000 }).then(() => true, () => false);
  check("speakers: names a voice", await named(), voice);
  await reload();
  check("speakers: name kept after reload", await named(), voice);
  if (shots) await page.screenshot({ path: `${shots}/plain_speakers.png` });
  check("speakers: no console errors", errors.length === 0, errors);
}

// ---- clips: tag a passage, add a note, reload, both are still there ----
{
  const { page, errors, reload } = await open(clipsUrl, "clips");
  await plays(page, "clips");
  const id = await page.evaluate(() => document.getElementById("list").rows[1].clip_id);
  await page.locator(`#list .tt-row[data-key="${id}"] .text`).click();
  await page.keyboard.press("Alt+T");
  await page.keyboard.type("budget, quote");
  await page.keyboard.press("Enter");
  const tagged = () => page.waitForFunction((id) => document.getElementById("list").rows.find((r) => r.clip_id === id)?.tags.includes("budget, quote"),
    id, { timeout: 5000 }).then(() => true, () => false);
  check("clips: tags a passage", await tagged(), id);
  await page.keyboard.press("Alt+N");
  await page.keyboard.type("Check note");
  await page.keyboard.press("Enter");
  const noted = () => page.waitForFunction(() => document.getElementById("notes").rows.some((n) => n.text === "Check note"),
    null, { timeout: 5000 }).then(() => true, () => false);
  check("clips: adds a note", await noted());
  await reload();
  check("clips: tag kept after reload", await tagged(), id);
  check("clips: note kept after reload", await noted());
  const csv = await (await fetch(new URL("clips.csv", clipsUrl))).text();
  check("clips: CSV has the tag and the note", csv.includes('"budget, quote"') && csv.includes("Check note"), csv.split("\n").length);
  if (shots) await page.screenshot({ path: `${shots}/plain_clips.png` });
  check("clips: no console errors", errors.length === 0, errors);
}

await browser.close();
console.log(JSON.stringify({ failed }));
process.exit(failed ? 1 : 0);
