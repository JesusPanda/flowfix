// @vitest-environment jsdom
import { EditorState } from "@codemirror/state";
import { EditorView } from "@codemirror/view";
import { expect, it, vi } from "vitest";
import FlowFixPlugin from "../src/main";
import * as stub from "./obsidian-stub";

const app = {
  vault: { getName: () => "V", getMarkdownFiles: () => [{ basename: "Kaelen Vance" }], on: () => ({}) },
  metadataCache: { getFileCache: () => ({ frontmatter: { aliases: ["KV"] }, tags: [{ tag: "#x" }], headings: [{ heading: "Intro" }] }), on: () => ({}) },
  workspace: { onLayoutReady: (fn: () => void) => fn() },
};

it("loads, reports offline, connects, syncs, fixes and saves a rejection", async () => {
  const plugin = new (FlowFixPlugin as any)(app) as FlowFixPlugin & stub.Plugin;
  await plugin.onload();
  await vi.waitFor(() => expect(plugin.status.ariaLabel).toContain("offline"));
  expect(plugin.status.textContent).toBe("FlowFix");
  expect(plugin.status.querySelector(".flowfix-dot")!.classList.contains("is-off")).toBe(true);

  stub.setResponder((url) => ({
    status: 200,
    json: url.endsWith("/health")
      ? { status: "ok", model: "tiny", device: "cuda:0", vram_mb: 10, ready: true, version: "1" }
      : url.endsWith("/correct")
        ? { doc_version: JSON.parse(stub.requests.at(-1)!.body!).doc_version, action: "replace", replacement: "the", confidence: 0.99, reason: "non_word:x", latency_ms: 1 }
        : { ok: true, results: [] },
  }));
  await plugin.client.reconnect();
  await vi.waitFor(() => {
    const vocab = stub.requests.find((r) => r.url.endsWith("/vault-vocab"));
    expect(JSON.parse(vocab!.body!)).toEqual({ vault: "V", titles: ["Kaelen Vance"], aliases: ["KV"], headings: ["Intro"], tags: [], custom: [] });
  });

  const view = new EditorView({ state: EditorState.create({ extensions: plugin.extensions as any }), parent: document.body });
  for (const ch of "teh ") {
    const { head } = view.state.selection.main;
    view.dispatch({ changes: { from: head, insert: ch }, selection: { anchor: head + 1 }, userEvent: "input.type" });
  }
  await vi.waitFor(() => expect(view.state.doc.toString()).toBe("the "));
  expect(plugin.status.textContent).toBe("FlowFix");
  expect(plugin.status.querySelector(".flowfix-dot")!.classList.contains("is-on")).toBe(true);
  expect(plugin.status.ariaLabel).toMatch(/^FlowFix \(tiny · \d+ ms · 1 fix\)/);

  const command = plugin.commands["undo-last-fix"];
  expect(command.editorCheckCallback(true, { cm: view })).toBe(true);
  command.editorCheckCallback(false, { cm: view });
  expect(view.state.doc.toString()).toBe("teh ");
  await vi.waitFor(() => expect((plugin.stored as any).rejectedWords).toEqual(["teh"]));
  expect(plugin.status.ariaLabel).toContain("0 fixes");

  plugin.commands["toggle"].callback();
  await vi.waitFor(() => expect(plugin.status.ariaLabel).toContain("FlowFix: off"));
  expect(plugin.status.querySelector(".flowfix-dot")!.classList.contains("is-off")).toBe(true);

  const names = JSON.stringify(plugin.tabs[0].getSettingDefinitions());
  for (const key of ["enabled", "daemonUrl", "fixNonWords", "fixRealWords", "nonWordThreshold", "realWordThreshold", "delayedWords", "protectProperNames", "ignoreList"]) {
    expect(names).toContain(`"key":"${key}"`);
  }
  await plugin.tabs[0].setControlValue("daemonUrl", "http://10.0.0.5:1");
  expect(plugin.settings.daemonUrl).toBe("http://127.0.0.1:8765");
  plugin.onunload();
  view.destroy();
});
