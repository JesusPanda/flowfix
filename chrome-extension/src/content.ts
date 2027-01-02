import { isSiteOn, normalizeSettings, type Settings } from "./config";
import { Controller } from "./controller";
import { FixFeedback } from "./feedback";
import type { CorrectionReply, PageMessage } from "./messages";
import type { Daemon, Host } from "./session";
import { Memory, parseWordList, type BatchResponse, type CorrectResponse } from "./shared";

/** The site in the address bar, also when this frame is embedded in it. */
function siteHost(): string {
  const { ancestorOrigins } = location;
  const top = ancestorOrigins?.[ancestorOrigins.length - 1];
  try {
    return top ? new URL(top).hostname : location.hostname;
  } catch {
    return location.hostname;
  }
}

async function start(): Promise<void> {
  const site = siteHost();
  const memory = new Memory();
  const feedback = new FixFeedback();
  let settings: Settings;
  let retryAt = 0;

  const send = async (message: PageMessage): Promise<unknown> => {
    try {
      return await chrome.runtime.sendMessage(message);
    } catch {
      // The extension was reloaded or updated. This copy of the script can never reach it again.
      if (!chrome.runtime?.id) controller.destroy();
      return null;
    }
  };
  const correction = async (message: PageMessage): Promise<unknown> => {
    const answer = (await send(message)) as CorrectionReply | null;
    retryAt = Date.now() + (answer?.retryInMs ?? 0);
    return answer?.reply ?? null;
  };
  const daemon: Daemon = {
    get available() {
      return Date.now() >= retryAt;
    },
    correct: async (request) => {
      const reply = (await correction({ type: "correct", request })) as CorrectResponse | null;
      return typeof reply?.action === "string" ? reply : null;
    },
    correctBatch: async (request) => {
      const reply = (await correction({ type: "correct-batch", request })) as BatchResponse | null;
      return Array.isArray(reply?.results) ? reply : null;
    },
    feedback: (item) => void send({ type: "feedback", item }),
  };

  const apply = (stored: unknown): void => {
    settings = normalizeSettings(stored);
    memory.setIgnored(parseWordList(settings.ignoreList));
    memory.setRejectedWords(settings.rejectedWords);
  };
  apply((await chrome.storage.local.get("settings")).settings);

  const host: Host = {
    get settings() {
      return settings;
    },
    memory,
    daemon,
    onFixed: (field, fixes) => {
      void send({ type: "fixed", count: fixes.length });
      if (settings.highlightFixes) feedback.show(field, fixes);
    },
    onRejected: (_field, fix, newWord) => {
      feedback.clear();
      void send({ type: "rejected", word: newWord ? fix.original : null });
    },
  };
  const controller = new Controller(host, () => settings.enabled && isSiteOn(settings, site));

  chrome.storage.onChanged.addListener((changes, area) => {
    if (area !== "local") return;
    if (changes.forgottenAt) memory.clear();
    if (!changes.settings) return;
    apply(changes.settings.newValue);
    controller.refresh();
  });
}

// After an update the worker adds this script to open tabs, where Chrome may just have done the same.
const scope = globalThis as { flowfixStarted?: boolean };
if (!scope.flowfixStarted) {
  scope.flowfixStarted = true;
  void start();
}
