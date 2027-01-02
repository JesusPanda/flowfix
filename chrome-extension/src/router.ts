import { DaemonClient, type SessionStore } from "./client";
import { normalizeSettings, type Settings } from "./config";
import type { Forgotten, PageMessage, PopupMessage, Status } from "./messages";
import { CHECK_INTERVAL_MS, parseWordList, readAttempts, UpdateController } from "./shared";

const VOCAB_DEBOUNCE_MS = 2000;
const UPDATE_ALARM = "check-updates";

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

  const client = new DaemonClient(
    fetcher,
    store,
    async () => ({
      vault: "Browser",
      titles: [],
      aliases: [],
      headings: [],
      tags: [],
      custom: parseWordList((await readSettings()).ignoreList).filter((w) => w.length >= 2 && w.length <= 80),
    }),
    () => void checkUpdates(false),
  );

  const { version } = api.runtime.getManifest();
  const updates = new UpdateController(
    {
      version,
      auto: async () => {
        const { autoUpdateUI, autoUpdateModel } = await readSettings();
        return { ui: autoUpdateUI, models: autoUpdateModel };
      },
      loadAttempts: async () => readAttempts((await api.storage.local.get("updateAttempts")).updateAttempts),
      saveAttempts: (updateAttempts) => api.storage.local.set({ updateAttempts }),
      getUpdates: (force) => client.getUpdates(version, force),
      install: async (channel) => {
        if (channel === "models") return client.installUpdate("model");
        const outcome = await client.installUpdate("ui_chrome");
        // The daemon has replaced the files on disk. In turn, so that no settings change is cut off.
        if (outcome.kind === "done") await oneAtATime(async () => api.runtime.reload());
        return outcome;
      },
    },
    () => {},
  );

  /** The worker starts many times a day, so unless it is `due`, only a new daemon or a long pause leads to a check. */
  async function checkUpdates(due: boolean): Promise<void> {
    const instance = client.health?.instance_id ?? null;
    const last = await store.get<{ at: number; instance: string | null }>("updatesChecked", { at: 0, instance: null });
    if (!due && last.instance === instance && Date.now() - last.at < CHECK_INTERVAL_MS) return;
    await updates.check();
    if (updates.updates) await store.set("updatesChecked", { at: Date.now(), instance });
  }

  // Creating the alarm again would restart its period, and it would never go off.
  void api.alarms.get(UPDATE_ALARM).then((alarm) => {
    if (!alarm) void api.alarms.create(UPDATE_ALARM, { periodInMinutes: CHECK_INTERVAL_MS / 60_000 });
  });
  api.alarms.onAlarm.addListener(({ name }) => {
    if (name === UPDATE_ALARM) void checkUpdates(true);
  });
  // Without a listener, Chrome would not start the worker on these events.
  api.runtime.onStartup.addListener(() => void client.check());
  api.runtime.onInstalled.addListener(() => void client.check());

  let vocabTimer: ReturnType<typeof setTimeout> | undefined;

  async function fromPage(message: PageMessage): Promise<unknown> {
    switch (message.type) {
      case "correct":
        return client.correction("/correct", message.request);
      case "correct-batch":
        return client.correction("/correct-batch", message.request);
      case "feedback":
        // A page may add to what was learned, but only the popup may wipe it.
        return "forget" in message.item ? null : client.feedback(message.item);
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
    if (message.type === "forget") {
      const { what } = message;
      const settings = await changeSettings((s) => ({
        rejectedWords: what === "all" ? [] : s.rejectedWords.filter((word) => !what.includes(word)),
      }));
      // Open pages also remember undone fixes that are not on any list. This tells them to forget those.
      if (what === "all") await api.storage.local.set({ forgottenAt: Date.now() });
      const forgotten: Forgotten = { settings, outcome: await client.forget(what) };
      return forgotten;
    }
    if (message.type === "models") return client.getModels();
    if (message.type === "select-model") return client.selectModel(message.tier, message.deleteOthers);
    if (message.type === "get-updates") {
      await updates.check(message.force);
      return updates.updates;
    }
    if (message.type === "install-update") return updates.request(message.channel);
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
