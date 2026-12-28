import { cp, rm } from "node:fs/promises";
import esbuild from "esbuild";

const watch = process.argv.includes("--watch");

await rm("dist", { recursive: true, force: true });
await cp("static", "dist", { recursive: true });

const context = await esbuild.context({
  entryPoints: ["src/background.ts", "src/content.ts", "src/popup.ts"],
  bundle: true,
  format: "iife",
  target: "chrome120",
  outdir: "dist",
  minify: !watch,
  sourcemap: watch ? "inline" : false,
  // Non-ASCII in a content script is misread on pages that are not UTF-8.
  charset: "ascii",
  logLevel: "info",
});

if (watch) await context.watch();
else {
  await context.rebuild();
  await context.dispose();
}
