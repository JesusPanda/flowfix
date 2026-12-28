import { DaemonClient, type SessionStore } from "./client";
import { normalizeSettings, type Settings } from "./config";
import type { PageMessage, PopupMessage, Status } from "./messages";
import { parseWordList } from "./shared";

const VOCAB_DEBOUNCE_MS = 2000;

/** Wires the service worker: the only part of the extension that contacts the daemon or writes settings. */
export function startBackground(api: typeof chrome, fetcher: typeof fetch): DaemonClient {
  const store: SessionStore = {
    get: async (key, fallback) => ((await api.storage.session.get(key))[key] as typeof fallback | undefined) ?? fallback,
    set: (key, value) => api.storage.session.set({ [key]: value }),
  };
  const readSettings = async (): Promise<Settings> =>
    normalizeSettings((await api.storage.local.get("settings")).settings);

  // Several tabs can report at once, and each change is a read followed by a write.
  let lock: Promise<unknown> = Promise.resolve();
  const oneAtATime = <T>(work: () => Promise<T>): Promise<T> => {
    const run = lock.then(work);
    lock = run.catch(() => {});
    return run;
  };
  const changeSettings = (change: (s: Settings) => Partial<Settings>): Promise<Settings> =>
    oneAtATime(async () => {
      const current = await readSettings();
      const next = normalizeSettings({ ...current, ...change(current) });
      await api.storage.local.set({ settings: next });
      return next;
    });
  const addToCount = (delta: number): Promise<void> =>
    oneAtATime(async () => store.set("fixCount", Math.max(0, (await store.get("fixCount", 0)) + delta)));

  const client = new DaemonClient(fetcher, store, async () => ({
    vault: "Browser",
    titles: [],
    aliases: [],
    headings: [],
    tags: [],
    custom: parseWordList((await readSettings()).ignoreList).filter((w) => w.length >= 2 && w.length <= 80),
  }));

  let vocabTimer: ReturnType<typeof setTimeout> | undefined;

  async function fromPage(message: PageMessage): Promise<unknown> {
    switch (message.type) {
      case "correct":
        return client.correction("/correct", message.request);
      case "correct-batch":
        return client.correction("/correct-batch", message.request);
      case "feedback":
        return client.feedback(message.item);
      case "fixed":
        return addToCount(message.count);
      case "rejected": {
        await addToCount(-1);
        const { word } = message;
        if (word) await changeSettings((s) => ({ rejectedWords: [...s.rejectedWords, word] }));
      }
    }
  }

  async function fromPopup(message: PopupMessage): Promise<unknown> {
    if (message.type === "update-settings") {
      const settings = await changeSettings(() => message.patch);
      if ("ignoreList" in message.patch) {
        clearTimeout(vocabTimer);
        vocabTimer = setTimeout(() => void client.check(), VOCAB_DEBOUNCE_MS);
      }
      return settings;
    }
    if (message.type === "models") return client.getModels();
    if (message.type === "select-model") return client.selectModel(message.tier, message.deleteOthers);
    if (message.type === "status") {
      if (message.recheck || client.state === "connecting") await client.check();
      const status: Status = {
        state: client.state,
        health: client.health,
        latencyMs: client.latencyMs,
        fixCount: await store.get("fixCount", 0),
      };
      return status;
    }
  }

  api.runtime.onMessage.addListener((message, sender, respond) => {
    if (sender.id !== api.runtime.id) return false;
    // A page's content script shares a process with the page, so it does not get to change settings.
    const isPopup = sender.url?.startsWith(api.runtime.getURL("")) ?? false;
    const work = isPopup ? fromPopup(message as PopupMessage) : fromPage(message as PageMessage);
    work.then(
      (result) => respond(result ?? null),
      () => respond(null),
    );
    return true;
  });
  return client;
}
