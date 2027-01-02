import type { Daemon } from "./editor";
import { readModels, readSelection, type ModelsApi, type SelectOutcome } from "./models";
import type {
  BatchRequest,
  BatchResponse,
  CorrectRequest,
  CorrectResponse,
  Feedback,
  Forget,
  ForgetOutcome,
  HealthResponse,
  InstallTarget,
  ModelsResponse,
  ModelTier,
  SelectModelRequest,
  UpdatesResponse,
  VaultVocab,
} from "./protocol";
import { readInstall, readUpdates, type InstallOutcome } from "./updates";

export type DaemonState = "connecting" | "online" | "loading" | "offline";

export interface HttpResult {
  status: number;
  json: unknown;
}

/** Injected so tests can use Node's fetch and the plugin can use Obsidian's `requestUrl`. Rejects if unreachable. */
export type Transport = (method: "GET" | "POST", url: string, body?: string) => Promise<HttpResult>;

const CORRECTION_TIMEOUT_MS = 1500;
const SLOW_TIMEOUT_MS = 10_000;
/** The daemon asks GitHub first, and it tries more than one way to reach it. */
const UPDATE_CHECK_TIMEOUT_MS = 45_000;
/** For the UI, the daemon answers once it has downloaded the files. */
const INSTALL_TIMEOUT_MS = 5 * 60_000;
const MAX_IN_FLIGHT = 3;
const ONLINE_POLL_MS = 30_000;
const MIN_BACKOFF_MS = 2_000;
const MAX_BACKOFF_MS = 30_000;
const MAX_QUEUED_FEEDBACK = 100;

export class DaemonClient implements Daemon, ModelsApi {
  state: DaemonState = "connecting";
  health: HealthResponse | null = null;
  /** Smoothed round trip of correction requests, in milliseconds. */
  latencyMs: number | null = null;

  private inFlight = 0;
  private backoff = MIN_BACKOFF_MS;
  private pollTimer: ReturnType<typeof setTimeout> | undefined;
  private queue: (Feedback | Forget)[] = [];
  private flushing = false;
  private stopped = false;

  constructor(
    private readonly transport: Transport,
    private readonly baseUrl: () => string,
    private readonly onChange: () => void,
    /** The daemon is ready and may have an empty memory: first contact, reconnect or restart. */
    private readonly onReady: () => void,
  ) {}

  get available(): boolean {
    return this.state === "online";
  }

  start(): void {
    this.stopped = false;
    void this.poll();
  }

  stop(): void {
    this.stopped = true;
    clearTimeout(this.pollTimer);
  }

  /** Forget what we know about the daemon, for example after the address changed. */
  async reconnect(): Promise<HealthResponse | null> {
    this.health = null;
    this.latencyMs = null;
    this.backoff = MIN_BACKOFF_MS;
    this.setState("connecting");
    await this.poll();
    return this.health;
  }

  correct(request: CorrectRequest): Promise<CorrectResponse | null> {
    return this.correction<CorrectResponse>("/correct", request, (r) => typeof r.action === "string");
  }

  correctBatch(request: BatchRequest): Promise<BatchResponse | null> {
    return this.correction<BatchResponse>("/correct-batch", request, (r) => Array.isArray(r.results));
  }

  feedback(item: Feedback): void {
    void this.enqueue(item);
  }

  async forget(what: Forget["forget"]): Promise<ForgetOutcome> {
    if (this.health && !this.health.can_forget) return "unsupported";
    const item: Forget = { forget: what };
    await this.enqueue(item);
    return this.queue.includes(item) && !this.available ? "later" : "done";
  }

  private enqueue(item: Feedback | Forget): Promise<void> {
    this.queue.push(item);
    if (this.queue.length > MAX_QUEUED_FEEDBACK) this.queue.shift();
    return this.flushFeedback();
  }

  async syncVocab(vocab: VaultVocab): Promise<boolean> {
    if (!this.available) return false;
    try {
      return (await this.send("POST", "/vault-vocab", vocab, SLOW_TIMEOUT_MS)).status === 200;
    } catch {
      return false;
    }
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
      if (error instanceof TimeoutError) return { kind: "started", progress: "" };
      return { kind: "failed", message: "The daemon did not answer." };
    }
  }

  /** Null if the daemon is unreachable or too old. */
  async getUpdates(version: string, force = false): Promise<UpdatesResponse | null> {
    try {
      const query = new URLSearchParams({ client_version: version, force: String(force) });
      const { status, json } = await this.send("GET", `/updates?${query}`, undefined, UPDATE_CHECK_TIMEOUT_MS);
      return readUpdates(status, json);
    } catch {
      return null;
    }
  }

  /** Never changes anything but `target`. */
  async installUpdate(target: InstallTarget): Promise<InstallOutcome> {
    try {
      const { status, json } = await this.send("POST", "/updates/install", { target }, INSTALL_TIMEOUT_MS);
      return readInstall(target, status, json);
    } catch (error) {
      return { kind: "failed", message: error instanceof TimeoutError ? "The daemon took too long." : "The daemon did not answer." };
    }
  }

  private async correction<T>(path: string, body: unknown, valid: (reply: T) => boolean): Promise<T | null> {
    // A slow daemon must not build up a backlog of answers nobody can use.
    if (!this.available || this.inFlight >= MAX_IN_FLIGHT) return null;
    this.inFlight++;
    const started = performance.now();
    try {
      const { status, json } = await this.send("POST", path, body, CORRECTION_TIMEOUT_MS);
      if (status === 503) this.setState("loading");
      if (status !== 200 || !json || !valid(json as T)) return null;
      const elapsed = performance.now() - started;
      this.latencyMs = this.latencyMs === null ? elapsed : this.latencyMs * 0.8 + elapsed * 0.2;
      this.onChange();
      return json as T;
    } catch (error) {
      if (!(error instanceof TimeoutError)) this.goOffline();
      return null;
    } finally {
      this.inFlight--;
    }
  }

  private async flushFeedback(): Promise<void> {
    if (this.flushing) return;
    this.flushing = true;
    try {
      while (this.available && this.queue.length) {
        const item = this.queue[0]!;
        const { status } = await this.send("POST", "/feedback", item, SLOW_TIMEOUT_MS);
        // Keep it for later on a server fault. Drop it if the daemon says it is malformed.
        if (status >= 500) break;
        if (this.queue[0] === item) this.queue.shift();
      }
    } catch {
      // Still queued. The next successful health check retries.
    } finally {
      this.flushing = false;
    }
  }

  private async poll(): Promise<void> {
    clearTimeout(this.pollTimer);
    const url = this.baseUrl();
    let health: HealthResponse | null = null;
    try {
      const { status, json } = await this.send("GET", "/health", undefined, SLOW_TIMEOUT_MS);
      if (status === 200 && json && typeof (json as HealthResponse).ready === "boolean") health = json as HealthResponse;
    } catch {
      // Not running. That is a normal state, not an error to report.
    }
    // The address changed while we waited, and that change started its own poll.
    if (this.stopped || url !== this.baseUrl()) return;

    if (!health) this.goOffline();
    else {
      const restarted = this.health?.instance_id !== health.instance_id;
      const wasOnline = this.available;
      this.health = health;
      this.backoff = MIN_BACKOFF_MS;
      this.setState(health.ready ? "online" : "loading");
      if (health.ready && (!wasOnline || restarted)) this.onReady();
      if (health.ready) void this.flushFeedback();
      this.schedule(health.ready ? ONLINE_POLL_MS : MIN_BACKOFF_MS);
    }
  }

  private goOffline(): void {
    this.setState("offline");
    this.schedule(this.backoff);
    this.backoff = Math.min(this.backoff * 2, MAX_BACKOFF_MS);
  }

  private schedule(delay: number): void {
    clearTimeout(this.pollTimer);
    if (!this.stopped) this.pollTimer = setTimeout(() => void this.poll(), delay);
  }

  private setState(state: DaemonState): void {
    this.state = state;
    this.onChange();
  }

  private send(method: "GET" | "POST", path: string, body: unknown, timeout: number): Promise<HttpResult> {
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new TimeoutError()), timeout);
      this.transport(method, this.baseUrl() + path, body === undefined ? undefined : JSON.stringify(body))
        .then(resolve, reject)
        .finally(() => clearTimeout(timer));
    });
  }
}

class TimeoutError extends Error {}
