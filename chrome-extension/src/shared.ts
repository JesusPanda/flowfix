/**
 * Everything the extension takes from the Obsidian plugin. It is bundled from source rather than copied, so
 * both clients always make the same decisions about guards, windows, learning and the wire format.
 */
export { DEFAULT_SETTINGS as PLUGIN_DEFAULTS, parseWordList } from "../../obsidian-plugin/src/config";
export { inlineProtectedRanges, lineContext, overlaps, type Range } from "../../obsidian-plugin/src/markdown";
export { Memory } from "../../obsidian-plugin/src/memory";
export {
  ModelSwitcher,
  readModels,
  readSelection,
  TIERS,
  type ModelsApi,
  type SelectOutcome,
} from "../../obsidian-plugin/src/models";
export {
  errorTypeOf,
  forgetProblem,
  type BatchRequest,
  type BatchResponse,
  type CorrectRequest,
  type CorrectResponse,
  type Decision,
  type ErrorType,
  type Feedback,
  type Forget,
  type ForgetOutcome,
  type HealthResponse,
  type InstallTarget,
  type ModelsResponse,
  type ModelTier,
  type SelectModelRequest,
  type UpdatesResponse,
  type VaultVocab,
} from "../../obsidian-plugin/src/protocol";
export { BackspaceLearner, isLearnable, TypingRun, type LearnedPair } from "../../obsidian-plugin/src/typing";
export {
  CHECK_INTERVAL_MS,
  daemonStatus,
  readAttempts,
  readInstall,
  readUpdates,
  UpdateController,
  type Channel,
  type InstallOutcome,
} from "../../obsidian-plugin/src/updates";
export { extractSingle, extractTrailing, type GuardOptions, type Target } from "../../obsidian-plugin/src/window";
export { guardWord, hasWord, isWordChar, wordsIn } from "../../obsidian-plugin/src/words";
