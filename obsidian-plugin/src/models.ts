/** Choosing a model size. Shared by the Obsidian settings and the Chrome popup, so it knows nothing about either. */
import type { ModelsResponse, ModelTier, SelectModelResponse } from "./protocol";
import type { InstallOutcome } from "./updates";

export const DEFAULT_TIER: ModelTier = "medium";
export const TIERS: Record<ModelTier, { name: string; label: string; short: string }> = {
  small: { name: "Small", label: "Small (17M — Low RAM)", short: "Small 17M" },
  medium: { name: "Medium", label: "Medium (32M — Recommended)", short: "Medium 32M" },
  large: { name: "Large", label: "Large (125M — Max Accuracy)", short: "Large 125M" },
};
export const isTier = (value: unknown): value is ModelTier => typeof value === "string" && Object.hasOwn(TIERS, value);

const POLL_MS = 800;
/** About 12 s of silence. Shorter gaps are normal while a model is being loaded. */
const MAX_MISSED_POLLS = 15;
/** The daemon may need a moment before it reports a switch it has accepted. */
const MAX_IDLE_POLLS = 5;

export type SelectOutcome =
  | { kind: "done"; reply: SelectModelResponse }
  | { kind: "started"; progress: string }
  /** Another switch is running, possibly to another tier. */
  | { kind: "busy" }
  | { kind: "failed"; message: string };

export function readModels(status: number, json: unknown): ModelsResponse | null {
  return status === 200 && Array.isArray((json as ModelsResponse | null)?.tiers) ? (json as ModelsResponse) : null;
}

export function readSelection(status: number, json: unknown): SelectOutcome {
  const reply = (json ?? {}) as Partial<SelectModelResponse> & { detail?: unknown };
  if (status === 409) return { kind: "busy" };
  if (status === 202) return { kind: "started", progress: reply.progress ?? "" };
  if (status === 200 && reply.ok && reply.status === "ok") return { kind: "done", reply: reply as SelectModelResponse };
  if (status === 403) return { kind: "failed", message: "The daemon does not accept changes from here." };
  if (typeof reply.detail === "string" && status !== 404) return { kind: "failed", message: reply.detail };
  if (status === 404) return { kind: "failed", message: "This daemon cannot switch models. Update it first." };
  return { kind: "failed", message: reply.progress || `The daemon answered with status ${status}.` };
}

export interface ModelsApi {
  getModels(): Promise<ModelsResponse | null>;
  selectModel(tier: ModelTier, deleteOthers?: boolean): Promise<SelectOutcome>;
}

export interface ModelView {
  tier: ModelTier;
  canPick: boolean;
  canSwitch: boolean;
  busy: boolean;
  /** What the shown tier is good for. Empty until the daemon has answered. */
  description: string;
  status: string;
  isError: boolean;
}

/** Holds what the user picked and follows a switch to its end, including one that was started somewhere else. */
export class ModelSwitcher {
  models: ModelsResponse | null = null;

  private picked: ModelTier | null = null;
  private busy = false;
  private loaded = false;
  private stopped = false;
  private progress = "";
  private result: { text: string; isError: boolean } | null = null;
  private refreshes = 0;

  constructor(
    private readonly api: ModelsApi,
    private readonly onChange: () => void,
    /** A switch ended, well or badly. The daemon may now run another model. */
    private readonly onSettled: () => unknown,
    private readonly pollMs = POLL_MS,
  ) {}

  stop(): void {
    this.stopped = true;
  }

  pick(tier: ModelTier): void {
    this.picked = tier;
    this.result = null;
    this.onChange();
  }

  /** Reads the current state. If the daemon is in the middle of a switch, follows it. */
  async refresh(): Promise<void> {
    if (this.busy) return;
    const turn = ++this.refreshes;
    const models = await this.api.getModels();
    // A switch or a newer refresh began while we waited.
    if (this.busy || this.stopped || turn !== this.refreshes) return;
    // The last result no longer describes what is running.
    if (models?.active_tier !== this.models?.active_tier) this.result = null;
    this.models = models;
    this.loaded = true;
    if (models && isWorking(models)) await this.run(() => this.follow(null));
    else this.onChange();
  }

  /** Switches to the picked tier and deletes the others. Resolves with a sentence for the user, or null if there was nothing to do. */
  async apply(): Promise<string | null> {
    const tier = this.picked;
    if (this.busy || !this.models || !tier || tier === this.models.active_tier) return null;
    await this.run(async () => {
      const outcome = await this.api.selectModel(tier, true);
      if (outcome.kind === "failed") throw new Error(outcome.message);
      if (outcome.kind === "busy") {
        const other = await this.follow(null);
        if (this.stopped || this.models?.active_tier === tier) return other;
        throw new Error("Another model switch was already in progress. Try again.");
      }
      if (outcome.kind === "started") {
        this.progress = outcome.progress;
        this.onChange();
        return this.follow(tier);
      }
      this.models = (await this.api.getModels()) ?? this.models;
      return describeSwitch(outcome.reply.active_tier, outcome.reply.freed_mb);
    });
    return this.stopped ? null : (this.result?.text ?? null);
  }

  /**
   * Follows a new release of the active tier. `request` starts it, and `reached` tells whether the daemon runs it.
   * Resolves with false if this was stopped first, and rejects if the update failed.
   */
  async update(request: () => Promise<InstallOutcome>, reached: () => Promise<boolean>): Promise<boolean> {
    if (this.busy) throw new Error("Another model change is in progress. Try again.");
    this.refreshes++;
    await this.run(async () => {
      const outcome = await request();
      if (outcome.kind === "failed") throw new Error(outcome.message);
      if (outcome.kind === "busy") throw new Error("Another model change is in progress. Try again.");
      if (outcome.kind === "started") this.progress = outcome.progress;
      this.onChange();
      return this.follow(null, reached);
    });
    const { result } = this;
    // Whoever asked for the update reports how it went.
    this.result = null;
    this.onChange();
    if (result?.isError) throw new Error(result.text);
    return !this.stopped;
  }

  /** `blocked`: the daemon answers reads but refuses this client's changes. */
  view(blocked = false): ModelView {
    const { models, busy, result } = this;
    const tier = this.picked ?? (isTier(models?.active_tier) ? models.active_tier : DEFAULT_TIER);
    const info = models?.tiers.find((t) => t.id === tier);
    const usable = models !== null && !busy && !blocked;
    const changed = models !== null && tier !== models.active_tier;

    let status: string;
    let isError = false;
    if (busy) status = this.progress || "Switching…";
    else if (!this.loaded) status = "Checking…";
    else if (!models) status = "Not available. Start or update the FlowFix daemon to change the model.";
    else if (blocked) status = "Not available until the daemon accepts this extension.";
    else if (result) ({ text: status, isError } = result);
    else if (changed) {
      status = `${info?.installed ? "Already on this computer." : info ? `Downloads about ${Math.round(info.disk_mb)} MB.` : ""} Switching deletes unused models automatically.`.trim();
    } else if (models.status === "error") [status, isError] = [models.progress || "The model could not be loaded.", true];
    else status = "Installed & active";

    return { tier, canPick: usable, canSwitch: usable && changed, busy, description: info?.description ?? "", status, isError };
  }

  private async run(work: () => Promise<string>): Promise<void> {
    this.busy = true;
    this.progress = this.models && isWorking(this.models) ? describeProgress(this.models) : "";
    this.result = null;
    this.onChange();
    try {
      this.result = { text: await work(), isError: false };
      this.picked = null;
    } catch (error) {
      this.result = { text: error instanceof Error ? error.message : String(error), isError: true };
    } finally {
      this.busy = false;
    }
    if (this.stopped) return;
    this.onChange();
    this.onSettled();
  }

  /** Polls until the daemon is done. `target` is null when somebody else started the switch, or when only `reached` can tell. */
  private async follow(target: ModelTier | null, reached?: () => Promise<boolean>): Promise<string> {
    let missed = 0;
    let idle = 0;
    while (!this.stopped) {
      await new Promise((resolve) => setTimeout(resolve, this.pollMs));
      const models = await this.api.getModels();
      if (!models) {
        if (++missed >= MAX_MISSED_POLLS) {
          this.models = null;
          throw new Error("The daemon stopped answering during the switch.");
        }
        continue;
      }
      missed = 0;
      this.models = models;
      if (models.status === "error") throw new Error(models.progress || "The switch failed.");
      if (isWorking(models)) {
        idle = 0;
        this.progress = describeProgress(models);
        this.onChange();
      } else if (reached ? await reached() : !target || models.active_tier === target) return describeSwitch(models.active_tier, models.freed_mb);
      else if (++idle >= MAX_IDLE_POLLS) {
        throw new Error(`The daemon is still using ${reached ? "the old version" : nameOf(models.active_tier)}. Try again.`);
      }
    }
    return "";
  }
}

const nameOf = (tier: ModelTier): string => (isTier(tier) ? TIERS[tier].name : "another model");
const isWorking = (models: ModelsResponse): boolean => models.status !== "ok" && models.status !== "error";
const describeProgress = (models: ModelsResponse): string =>
  models.progress || { downloading: "Downloading…", loading: "Switching…", cleaning: "Deleting unused models…", ok: "", error: "" }[models.status] || "Switching…";

function describeSwitch(tier: ModelTier, freedMb = 0): string {
  const freed = Math.round(freedMb);
  return `Now using ${nameOf(tier)}.${freed > 0 ? ` Freed ${freed} MB from removed models.` : ""}`;
}
