import type { CorrectionReply, DaemonState } from "./messages";
import {
  readInstall,
  readModels,
  readSelection,
  readUpdates,
  type Feedback,
  type Forget,
  type ForgetOutcome,
  type HealthResponse,
  type InstallOutcome,
  type InstallTarget,
  type ModelsApi,
  type ModelsResponse,
  type ModelTier,
  type SelectModelRequest,
  type SelectOutcome,
  type UpdatesResponse,
  type VaultVocab,
} from "./shared";

/** The manifest grants access to exactly this address. Everything the user types goes there, so it is fixed. */
export const DAEMON_URL = "http://127.0.0.1:8765";

const CORRECTION_TIMEOUT_MS = 1500;
const SLOW_TIMEOUT_MS = 10_000;
/** The daemon waits for GitHub. Chrome stops a worker whose fetch goes unanswered for 30 s, so give up before that. */
const UPDATE_TIMEOUT_MS = 25_000;
const MAX_IN_FLIGHT = 3;
const HEALTH_INTERVAL_MS = 30_000;
const MIN_BACKOFF_MS = 2_000;
const MAX_BACKOFF_MS = 30_000;
const MAX_QUEUED_FEEDBACK = 100;

type QueueItem = Feedback | Forget;

/** Survives the service worker being stopped, but not the browser being closed. */
export interface SessionStore {
  get<T>(key: string, fallback: T): Promise<T>;
  set(key: string, value: unknown): Promise<void>;
}

/**
 * Talks to the daemon from the service worker. Chrome stops the worker when it is idle, so nothing here relies on
 * a running timer: health is re-checked and retries happen when the next request comes in.
 */
export class DaemonClient implements ModelsApi {
  state: DaemonState = "connecting";
  health: HealthResponse | null = null;
  /** Smoothed round trip of correction requests, in milliseconds. */
  latencyMs: number | null = null;

  private inFlight = 0;
  private backoff = MIN_BACKOFF_MS;
  private retryAt = 0;
  private healthAt = 0;
  private checking: Promise<void> | null = null;
  private syncedVocab = "";
  private queueLock: Promise<void> = Promise.resolve();

  constructor(
    private readonly fetcher: typeof fetch,
    private readonly store: SessionStore,
    private readonly vocab: () => Promise<VaultVocab>,
    /** The daemon was checked and is ready. Runs after every such check, not only the first. */
    private readonly onReady: () => void,
  ) {}

  async correction(path: "/correct" | "/correct-batch", body: unknown): Promise<CorrectionReply> {
    const wait = this.retryAt - Date.now();
    if (wait > 0) return { reply: null, retryInMs: wait };
    // A slow daemon must not build up a backlog of answers nobody can use.
    if (this.inFlight >= MAX_IN_FLIGHT) return { reply: null, retryInMs: 0 };
    this.inFlight++;
    const started = performance.now();
    let reply: unknown = null;
    try {
      const { status, json } = await this.send("POST", path, body, CORRECTION_TIMEOUT_MS);
      if (status === 200) {
        reply = json;
        const elapsed = performance.now() - started;
        this.latencyMs = this.latencyMs === null ? elapsed : this.latencyMs * 0.8 + elapsed * 0.2;
        this.setOnline();
        if (Date.now() - this.healthAt > HEALTH_INTERVAL_MS) void this.check();
      }
    } catch (error) {
      if (!isTimeout(error)) this.pause("offline");
    } finally {
      this.inFlight--;
    }
    return { reply, retryInMs: Math.max(0, this.retryAt - Date.now()) };
  }

  /** Re-reads health and sends the vocabulary if the daemon does not have it yet. */
  check(): Promise<void> {
    this.checking ??= this.runCheck().finally(() => (this.checking = null));
    return this.checking;
  }

  async forget(what: Forget["forget"]): Promise<ForgetOutcome> {
    // Chrome may just have restarted the worker, which then knows nothing about the daemon.
    if (!this.health) await this.check();
    if (this.health && !this.health.can_forget) return "unsupported";
    await this.feedback({ forget: what });
    return this.state === "online" ? "done" : "later";
  }

  async feedback(item: Feedback | Forget): Promise<void> {
    await this.withQueue((queue) => [...queue, item].slice(-MAX_QUEUED_FEEDBACK));
    if (Date.now() >= this.retryAt) await this.flushFeedback();
  }

  async flushFeedback(): Promise<void> {
    await this.withQueue(async (queue) => {
      while (queue.length) {
        try {
          const { status } = await this.send("POST", "/feedback", queue[0], SLOW_TIMEOUT_MS);
          // Keep it for later if the daemon cannot take it now. Drop it if the daemon says it is malformed.
          if (status >= 500 || status === 403) break;
        } catch (error) {
          if (!isTimeout(error)) this.pause("offline");
          break;
        }
        queue = queue.slice(1);
      }
      return queue;
    });
  }

  async getModels(): Promise<ModelsResponse | null> {
    try {
      const { status, json } = await this.send("GET", "/models", undefined, SLOW_TIMEOUT_MS);
      return readModels(status, json);
    } catch {
      return null;
    }
  }

  /** `started` means the switch goes on in the background. Poll `getModels` until it is over. */
  async selectModel(tier: ModelTier, deleteOthers = true): Promise<SelectOutcome> {
    const request: SelectModelRequest = { tier, delete_others: deleteOthers };
    try {
      const { status, json } = await this.send("POST", "/models/select", request, SLOW_TIMEOUT_MS);
      return readSelection(status, json);
    } catch (error) {
      // The daemon keeps working on a slow switch after we stop waiting for its reply.
      if (isTimeout(error)) return { kind: "started", progress: "" };
      return { kind: "failed", message: "The daemon did not answer." };
    }
  }

  /** Null if the daemon is unreachable or too old. */
  async getUpdates(version: string, force = false): Promise<UpdatesResponse | null> {
    try {
      const query = new URLSearchParams({ client_version: version, force: String(force) });
      const { status, json } = await this.send("GET", `/updates?${query}`, undefined, UPDATE_TIMEOUT_MS);
      return readUpdates(status, json);
    } catch {
      return null;
    }
  }

  /** Never changes anything but `target`. */
  async installUpdate(target: InstallTarget): Promise<InstallOutcome> {
    try {
      const { status, json } = await this.send("POST", "/updates/install", { target }, UPDATE_TIMEOUT_MS);
      return readInstall(target, status, json);
    } catch (error) {
      if (!isTimeout(error)) return { kind: "failed", message: "The daemon did not answer." };
      return target === "model" ? { kind: "started", progress: "" } : { kind: "failed", message: "The download took too long." };
    }
  }

  private async runCheck(): Promise<void> {
    this.healthAt = Date.now();
    let health: HealthResponse | null = null;
    try {
      const { status, json } = await this.send("GET", "/health", undefined, SLOW_TIMEOUT_MS);
      if (status === 403) return this.pause("blocked");
      if (status === 200 && typeof (json as HealthResponse | null)?.ready === "boolean") health = json as HealthResponse;
    } catch {
      // Not running. That is a normal state, not an error to report.
    }
    this.health = health;
    if (!health) return this.pause("offline");
    if (!health.ready) return this.pause("loading");

    // Chrome sends no Origin on this GET, so a daemon that refuses the extension still looks healthy here.
    // The vocabulary POST is what proves that corrections will be accepted.
    const vocab = await this.vocab();
    const snapshot = JSON.stringify([health.instance_id, vocab]);
    if (snapshot !== this.syncedVocab || this.state !== "online") {
      try {
        const { status } = await this.send("POST", "/vault-vocab", vocab, SLOW_TIMEOUT_MS);
        if (status === 403 || status === 503) return;
        if (status === 200) this.syncedVocab = snapshot;
      } catch (error) {
        if (!isTimeout(error)) return this.pause("offline");
      }
    }
    this.setOnline();
    this.onReady();
    await this.flushFeedback();
  }

  private setOnline(): void {
    this.state = "online";
    this.backoff = MIN_BACKOFF_MS;
    this.retryAt = 0;
  }

  private pause(state: "offline" | "loading" | "blocked"): void {
    this.state = state;
    this.retryAt = Date.now() + (state === "loading" ? MIN_BACKOFF_MS : state === "blocked" ? MAX_BACKOFF_MS : this.backoff);
    if (state === "offline") this.backoff = Math.min(this.backoff * 2, MAX_BACKOFF_MS);
  }

  /** Runs one queue change at a time, so an item added during a flush is not lost. */
  private withQueue(change: (queue: QueueItem[]) => QueueItem[] | Promise<QueueItem[]>): Promise<void> {
    const run = this.queueLock.then(async () => {
      const before = await this.store.get<QueueItem[]>("feedback", []);
      const after = await change(before);
      if (after !== before) await this.store.set("feedback", after);
    });
    this.queueLock = run.catch(() => {});
    return run;
  }

  private async send(
    method: "GET" | "POST",
    path: string,
    body: unknown,
    timeout: number,
  ): Promise<{ status: number; json: unknown }> {
    const response = await this.fetcher(DAEMON_URL + path, {
      method,
      headers: body === undefined ? undefined : { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
      cache: "no-store",
      credentials: "omit",
      redirect: "error",
      signal: AbortSignal.timeout(timeout),
    });
    if (response.status === 403) this.pause("blocked");
    if (response.status === 503) this.pause("loading");
    let json: unknown = null;
    try {
      json = await response.json();
    } catch (error) {
      if (isTimeout(error)) throw error;
      // Not JSON. The caller treats null as an invalid reply.
    }
    return { status: response.status, json };
  }
}

const isTimeout = (error: unknown): boolean => error instanceof DOMException && error.name === "TimeoutError";
