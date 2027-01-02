/**
 * Updates from GitHub, fetched by the daemon. The UI and the models are separate channels: each is checked, installed and
 * reported on its own. Shared by the Obsidian plugin and the Chrome extension, so it knows nothing about either.
 */
import { readSelection, type ModelSwitcher, type SelectOutcome } from "./models";
import type { InstallReply, InstallTarget, UpdateInfo, UpdatesResponse } from "./protocol";

export type Channel = "ui" | "models";
export const CHECK_INTERVAL_MS = 6 * 60 * 60 * 1000;

/** The release each channel last installed. One that changes nothing must not be installed over and over. */
export type Attempts = Partial<Record<Channel, string>>;

export type InstallOutcome =
  | Exclude<SelectOutcome, { kind: "done" }>
  | { kind: "done"; reply: InstallReply };

export interface UpdateResult {
  text: string;
  isError: boolean;
}

export interface UpdateHost {
  /** The version of the UI that is running. */
  readonly version: string;
  /** Which channels may install without being asked. */
  auto(): Record<Channel, boolean> | Promise<Record<Channel, boolean>>;
  loadAttempts(): Attempts | Promise<Attempts>;
  saveAttempts(attempts: Attempts): unknown;
  getUpdates(force: boolean): Promise<UpdatesResponse | null>;
  /** For `ui` this also puts the new files in use. For `models`, `started` means the daemon goes on by itself. */
  install(channel: Channel): Promise<InstallOutcome>;
  /** Something the user should hear about even with the settings closed. */
  notify?(text: string): void;
}

export interface ChannelView {
  status: string;
  isError: boolean;
  available: boolean;
  canInstall: boolean;
  busy: boolean;
}

export function readAttempts(stored: unknown): Attempts {
  const { ui, models } = (stored ?? {}) as Record<string, unknown>;
  return { ...(typeof ui === "string" && { ui }), ...(typeof models === "string" && { models }) };
}

export function readUpdates(status: number, json: unknown): UpdatesResponse | null {
  const reply = json as UpdatesResponse | null;
  const valid = (info: UpdateInfo | undefined): boolean => typeof info?.latest_tag === "string" && typeof info.update_available === "boolean";
  return status === 200 && valid(reply?.ui) && valid(reply?.models) ? reply : null;
}

/** The daemon updates itself, so there is nothing to press. `version` is what its health check reports. */
export function daemonStatus(updates: UpdatesResponse | null, version: string | undefined): string {
  const daemon = updates?.daemon;
  const current = daemon?.current_version ?? version;
  if (!current) return "Not running";
  if (!updates) return `v${current}`;
  if (!daemon) return `v${current} (too old to update itself, replace it once by hand)`;
  if (daemon.note) return `v${current} (${daemon.note})`;
  return `v${current} (${daemon.update_available ? `v${daemon.latest_version} installs by itself soon` : "up to date"})`;
}

export function readInstall(target: InstallTarget, status: number, json: unknown): InstallOutcome {
  if (status === 404) return { kind: "failed", message: "This daemon cannot install updates. Update it first." };
  if (target === "model") return readSelection(status, json) as InstallOutcome;
  const reply = (json ?? {}) as Partial<InstallReply> & { detail?: unknown };
  // The target is checked so that an answer about anything else is never taken for new UI files.
  if (status === 200 && reply.ok && reply.target === target && typeof reply.version === "string") return { kind: "done", reply: reply as InstallReply };
  if (status === 403) return { kind: "failed", message: "The daemon does not accept changes from here." };
  return { kind: "failed", message: typeof reply.detail === "string" ? reply.detail : `The daemon answered with status ${status}.` };
}

export class UpdateController {
  updates: UpdatesResponse | null = null;

  private checking: Promise<void> | null = null;
  private loaded = false;
  private stopped = false;
  private attempts: Attempts | null = null;
  private readonly busy: Record<Channel, boolean> = { ui: false, models: false };
  private readonly errors: Attempts = {};
  private readonly requests: Partial<Record<Channel, Promise<InstallOutcome>>> = {};
  private timer: ReturnType<typeof setInterval> | undefined;

  constructor(
    private readonly host: UpdateHost,
    private readonly onChange: () => void,
    /** Follows model downloads. Without it, the daemon is left to finish them unobserved. */
    private readonly switcher: ModelSwitcher | null = null,
  ) {}

  /** For hosts that stay in memory. A service worker has to use an alarm. */
  start(): void {
    clearInterval(this.timer);
    this.timer = setInterval(() => void this.check(), CHECK_INTERVAL_MS);
  }

  stop(): void {
    this.stopped = true;
    clearInterval(this.timer);
  }

  /** Looks for updates, then installs those the user allowed. `force` skips the daemon's cache. */
  async check(force = false): Promise<void> {
    if (this.stopped) return;
    this.checking ??= this.read(force).finally(() => {
      this.checking = null;
      this.onChange();
    });
    this.onChange();
    await this.checking;
    await this.installAllowed();
  }

  /** Installs one channel now, also if that release was tried before. Null if there was nothing to do. */
  async install(channel: Channel): Promise<UpdateResult | null> {
    const result = await this.run(channel);
    if (result) this.host.notify?.(result.text);
    return result;
  }

  /** Starts an install and reports what the daemon said. Asking again meanwhile joins the first request. */
  request(channel: Channel): Promise<InstallOutcome> {
    return (this.requests[channel] ??= this.send(channel).finally(() => delete this.requests[channel]));
  }

  /** Remembers the attempt first, because the install may end this program. */
  private async send(channel: Channel): Promise<InstallOutcome> {
    const attempts = await this.loadAttempts();
    if (!this.updates) await this.read(false);
    const tag = this.updates?.[channel].latest_tag;
    const before = attempts[channel];
    if (tag) {
      attempts[channel] = tag;
      await this.host.saveAttempts({ ...attempts });
    }
    const outcome = await this.host.install(channel);
    if ((outcome.kind === "busy" || outcome.kind === "failed") && tag) {
      // Nothing was installed. After a failure, try again when this program next starts, not at every check.
      await this.host.saveAttempts({ ...attempts, [channel]: before });
      if (outcome.kind === "busy") attempts[channel] = before;
    }
    return outcome;
  }

  /** `blocked`: the daemon answers reads but refuses this client's changes. */
  view(channel: Channel, blocked = false): ChannelView {
    const info = this.updates?.[channel];
    const model = channel === "models" ? this.switcher?.view() : undefined;
    const busy = this.busy[channel];
    const available = info?.update_available ?? false;
    const current = channel === "ui" ? `v${this.host.version}` : (info?.current_version ?? "");
    const latest = channel === "ui" ? `v${info?.latest_version.replace(/^v/, "")}` : info?.latest_version;
    const error = this.errors[channel] ?? info?.install_error;
    const base = { available, busy, isError: false, canInstall: available && !busy && !model?.busy && !blocked };
    const noted = (note: string): string => (current ? `${current} (${note})` : note[0]!.toUpperCase() + note.slice(1));

    if (busy) return { ...base, status: (model?.busy && model.status) || `Installing ${latest}…` };
    if (!info) return { ...base, status: noted(this.checking || !this.loaded ? "checking…" : "not available, start or update the daemon") };
    if (available) return { ...base, isError: !!error, status: `Update available: ${latest}${error ? `. The last try failed: ${error}` : ""}` };
    if (this.updates?.error) return { ...base, status: noted("could not check for updates") };
    return { ...base, status: noted("up to date") };
  }

  /** Why the last try to install this channel failed. */
  error(channel: Channel): string | undefined {
    return this.errors[channel];
  }

  get isChecking(): boolean {
    return this.checking !== null;
  }

  private async read(force: boolean): Promise<void> {
    await this.loadAttempts();
    const before = this.updates;
    this.updates = await this.host.getUpdates(force).catch(() => null);
    for (const channel of ["ui", "models"] as const) {
      // An error is about one release. It says nothing about the next.
      if (before && this.updates && before[channel].latest_tag !== this.updates[channel].latest_tag) delete this.errors[channel];
    }
    this.loaded = true;
  }

  private async loadAttempts(): Promise<Attempts> {
    // Read once: from then on this object is newer than what is stored.
    const stored = this.attempts ?? (await this.host.loadAttempts());
    return (this.attempts ??= { ...stored });
  }

  private async installAllowed(): Promise<void> {
    const auto = await this.host.auto();
    // A new UI restarts this program, and its first check takes care of the models.
    if (auto.ui && this.isUntried("ui") && (await this.installQuietly("ui"))) return;
    if (auto.models && this.isUntried("models")) await this.installQuietly("models");
  }

  private isUntried(channel: Channel): boolean {
    const info = this.updates?.[channel];
    return !this.stopped && !!info?.update_available && this.attempts?.[channel] !== info.latest_tag && this.view(channel).canInstall;
  }

  /** The settings show a failure. Nobody asked for this install, so nobody is interrupted about it. */
  private async installQuietly(channel: Channel): Promise<boolean> {
    const result = await this.run(channel);
    if (!result || result.isError) return false;
    this.host.notify?.(result.text);
    return true;
  }

  private async run(channel: Channel): Promise<UpdateResult | null> {
    if (!this.view(channel).canInstall) return null;
    this.busy[channel] = true;
    delete this.errors[channel];
    this.onChange();
    let result: UpdateResult | null;
    try {
      const text = channel === "ui" ? await this.installUI() : await this.installModel();
      result = text === null ? null : { text, isError: false };
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      this.errors[channel] = message;
      result = { text: `FlowFix update failed: ${message}`, isError: true };
    }
    this.busy[channel] = false;
    this.onChange();
    return result;
  }

  private async installUI(): Promise<string> {
    const outcome = await this.request("ui");
    if (outcome.kind === "failed") throw new Error(outcome.message);
    if (outcome.kind !== "done") throw new Error("Another update is in progress. Try again.");
    const { version, reload_required } = outcome.reply;
    return `FlowFix software updated to v${version}${reload_required ? ". Restart to finish." : ""}`;
  }

  /** Null if the user has nothing to hear yet, because the daemon goes on by itself. */
  private async installModel(): Promise<string | null> {
    const { current_version: before, latest_version: latest } = this.updates!.models;
    if (!this.switcher) {
      const outcome = await this.request("models");
      if (outcome.kind === "failed") throw new Error(outcome.message);
      return null;
    }
    // The active tier stays the same, so only the version tells whether the daemon really runs the new release.
    const finished = await this.switcher.update(
      () => this.request("models"),
      async () => {
        const updates = await this.host.getUpdates(false);
        if (!updates || updates.models.current_version === before) return false;
        this.updates = updates;
        return true;
      },
    );
    return finished ? `FlowFix model updated to ${this.updates?.models.current_version ?? latest}` : null;
  }
}
