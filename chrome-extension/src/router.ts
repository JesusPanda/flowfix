import { DaemonClient, type SessionStore } from "./client";
import { normalizeSettings, type Settings } from "./config";
import type { Forgotten, PageMessage, PopupMessage, Status } from "./messages";
import { CHECK_INTERVAL_MS, parseWordList, readAttempts, UpdateController, type InstallOutcome, type UpdatesResponse } from "./shared";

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
        return finishInstall(await client.installUpdate("ui_chrome"));
      },
    },
    () => {},
  );

  /** Chrome reads the files of an unpacked extension from disk each time, so this is what a restart would load. */
  async function versionOnDisk(): Promise<string | null> {
    try {
      const response = await fetcher(api.runtime.getURL("manifest.json"), { cache: "no-store" });
      const found = ((await response.json()) as { version?: unknown }).version;
      return typeof found === "string" ? found : null;
    } catch {
      return null;
    }
  }

  /** In turn, so that no settings change is cut off. */
  const restart = (): Promise<void> => oneAtATime(async () => api.runtime.reload());

  /** Believes the files, not the daemon: it may have written to a folder Chrome does not use, or answered too late. */
  async function finishInstall(outcome: InstallOutcome): Promise<InstallOutcome> {
    const found = await versionOnDisk();
    if (found !== null && found !== version) {
      await restart();
      return { kind: "done", reply: { ok: true, target: "ui_chrome", tag: `v${found}`, version: found } };
    }
    if (outcome.kind !== "done") return outcome;
    const folder = outcome.reply.dist_dir;
    return {
      kind: "failed",
      message: `Chrome runs FlowFix from another folder than the one that was updated${folder ? ` (${folder})` : ""}. Update the daemon, or load FlowFix from that folder in chrome://extensions.`,
    };
  }

  /** Somebody else replaced the files: a late download, another browser's update, or the user. */
  async function useNewFiles(): Promise<boolean> {
    if (!(await readSettings()).autoUpdateUI) return false;
    const found = await versionOnDisk();
    if (found === null || found === version) return false;
    // Once per version, or a version Chrome will not load would restart us forever.
    if ((await api.storage.local.get("restartedFor")).restartedFor === found) return false;
    await api.storage.local.set({ restartedFor: found });
    await restart();
    return true;
  }

  /** Chrome adds content scripts only to pages that load from now on. The old ones in open tabs died with the old version. */
  async function reviveTabs(): Promise<void> {
    for (const { id, discarded } of await api.tabs.query({})) {
      if (id === undefined || discarded) continue;
      // Fails on pages that are off limits, such as chrome:// and the Web Store.
      api.scripting.executeScript({ target: { tabId: id, allFrames: true }, files: ["content.js"] }).catch(() => {});
    }
  }

  /** The worker starts many times a day, so unless it is `due`, only a new daemon or a long pause leads to a check. */
  async function checkUpdates(due: boolean): Promise<void> {
    const instance = client.health?.instance_id ?? null;
    const last = await store.get<{ at: number; instance: string | null }>("updatesChecked", { at: 0, instance: null });
    if (!due && last.instance === instance && Date.now() - last.at < CHECK_INTERVAL_MS) return;
    if (await useNewFiles()) return;
    // This is rare enough to always ask for the newest list. The daemon's copy may be hours old.
    await updates.check(true);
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
  api.runtime.onInstalled.addListener(({ reason }) => {
    if (reason === "install" || reason === "update") void reviveTabs();
    void client.check();
  });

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
      if (await useNewFiles()) return null;
      await updates.check(message.force);
      const found = updates.updates;
      const installError = updates.error("ui");
      return found && installError ? ({ ...found, ui: { ...found.ui, install_error: installError } } satisfies UpdatesResponse) : found;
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
