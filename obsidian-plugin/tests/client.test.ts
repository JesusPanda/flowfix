import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { DaemonClient, type Transport } from "../src/client";
import type { CorrectRequest } from "../src/protocol";

/** Real sockets, so refusal, slowness and restarts behave as they do in use. */
const transport: Transport = async (method, url, body) => {
  const r = await fetch(url, { method, body, headers: { "content-type": "application/json" } });
  return { status: r.status, json: await r.json().catch(() => null) };
};
const request: CorrectRequest = {
  doc_version: 7, text_before: "I saw ", target_word: "teh", text_after: " ", cursor_offset: 10, mode: "space",
};

let server: Server | null = null;
let client: DaemonClient;
let port = 1;
let ready = 0;
let seen: { path: string; body: any }[] = [];
let instance = "a";
let modelReady = true;
let delay = 0;

async function listen(onPort = 0): Promise<void> {
  server = createServer((req, res) => {
    let raw = "";
    req.on("data", (c) => (raw += c));
    req.on("end", () => {
      const path = req.url!;
      seen.push({ path, body: raw ? JSON.parse(raw) : null });
      const reply = (status: number, json: unknown) =>
        setTimeout(() => res.writeHead(status, { "content-type": "application/json" }).end(JSON.stringify(json)), path === "/health" ? 0 : delay);
      if (path === "/health") {
        reply(200, { status: "ok", model: "m", device: "cuda:0", vram_mb: 1, ready: modelReady, version: "1", instance_id: instance });
      } else if (path === "/correct") {
        reply(200, { doc_version: 7, action: "replace", replacement: "the", confidence: 0.99, reason: "non_word:x", latency_ms: 1 });
      } else reply(200, { ok: true });
    });
  });
  await new Promise<void>((r) => server!.listen(onPort, "127.0.0.1", r));
  port = (server!.address() as AddressInfo).port;
}
const close = async (): Promise<void> => {
  server?.closeAllConnections();
  await new Promise<void>((r) => (server ? server.close(() => r()) : r()));
  server = null;
};
const count = (path: string) => seen.filter((s) => s.path === path).length;

beforeEach(async () => {
  [ready, seen, instance, modelReady, delay] = [0, [], "a", true, 0];
  await listen();
  client = new DaemonClient(transport, () => `http://127.0.0.1:${port}`, () => {}, () => void ready++);
});
afterEach(async () => {
  client.stop();
  await close();
});

it("connects, corrects and measures latency", async () => {
  client.start();
  await vi.waitFor(() => expect(client.state).toBe("online"));
  expect(ready).toBe(1);
  expect(await client.correct(request)).toMatchObject({ replacement: "the", doc_version: 7 });
  expect(seen.at(-1)!.body).toEqual(request);
  expect(client.latencyMs).toBeGreaterThan(0);
});

it("goes quietly offline, sends nothing meanwhile, and delivers queued feedback on return", async () => {
  await client.reconnect();
  await close();
  expect(await client.correct(request)).toBeNull();
  expect(client.state).toBe("offline");
  expect(await client.correct(request)).toBeNull();
  client.feedback({ typed: "teh", suggested: "the", accepted: false });
  expect(await client.syncVocab({ vault: "v", titles: [], aliases: [], headings: [], tags: [], custom: [] })).toBe(false);
  const corrections = count("/correct");
  await listen(port);
  await client.reconnect();
  await vi.waitFor(() => expect(count("/feedback")).toBe(1));
  expect(count("/correct")).toBe(corrections);
  expect(ready).toBe(2);
});

it("waits while the model loads", async () => {
  modelReady = false;
  await client.reconnect();
  expect(client.state).toBe("loading");
  expect(await client.correct(request)).toBeNull();
  expect(count("/correct")).toBe(0);
  modelReady = true;
  await client.reconnect();
  expect(client.state).toBe("online");
});

it("notices a restart between polls through instance_id", async () => {
  client.start();
  await vi.waitFor(() => expect(ready).toBe(1));
  instance = "b";
  client.start();
  await vi.waitFor(() => expect(ready).toBe(2));
});

it("limits requests in flight and gives up on slow ones without going offline", async () => {
  await client.reconnect();
  delay = 1800;
  const replies = await Promise.all([1, 2, 3, 4, 5].map(() => client.correct(request)));
  expect(replies).toEqual([null, null, null, null, null]);
  expect(count("/correct")).toBe(3);
  expect(client.state).toBe("online");
});
