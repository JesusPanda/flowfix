// Renders static/icons/icon.svg to the PNG sizes the manifest needs. Run after changing the SVG.
import { readFile } from "node:fs/promises";
import { existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
import puppeteer from "puppeteer-core";

const dir = fileURLToPath(new URL("../static/icons/", import.meta.url));
const svg = await readFile(`${dir}icon.svg`, "utf8");
const executablePath = [process.env.CHROME_PATH, "C:/Program Files/Google/Chrome/Application/chrome.exe"].find((p) => p && existsSync(p));
const browser = await puppeteer.launch({ executablePath });
const page = await browser.newPage();
for (const size of [16, 32, 48, 128]) {
  await page.setViewport({ width: size, height: size });
  await page.setContent(`<style>*{margin:0}svg{display:block;width:${size}px;height:${size}px}</style>${svg}`);
  await page.screenshot({ path: `${dir}icon-${size}.png`, omitBackground: true });
}
await browser.close();
