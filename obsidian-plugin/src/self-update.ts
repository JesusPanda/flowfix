/** Replacing the plugin's own files. Nothing here can reach a model: it only writes the three files of the plugin. */
import { requireApiVersion, type App, type PluginManifest } from "obsidian";
import { PLUGIN_FILES, type InstallReply } from "./protocol";

/** Obsidian does not document its plugin manager. BRAT and Hot Reload use it the same way. */
interface PluginManager {
  loadManifests?(): Promise<void>;
  disablePlugin(id: string): Promise<unknown>;
  enablePlugin(id: string): Promise<unknown>;
}

/** Writes all files or, if anything goes wrong, leaves the old ones in place. */
export async function writePluginFiles(app: App, manifest: PluginManifest, reply: InstallReply): Promise<void> {
  const files = PLUGIN_FILES.map((name) => ({ name, text: reply.files?.[name] }));
  const missing = files.find(({ text }) => typeof text !== "string" || !text.trim());
  if (missing) throw new Error(`The release has no usable ${missing.name}.`);
  const next = parseManifest(reply.files!["manifest.json"]!);
  if (next?.id !== manifest.id) throw new Error("The release is not for this plugin.");
  if (next.minAppVersion && !requireApiVersion(next.minAppVersion)) throw new Error(`It needs Obsidian ${next.minAppVersion} or later.`);

  const { adapter, configDir } = app.vault;
  const dir = manifest.dir ?? `${configDir}/plugins/${manifest.id}`;
  const written: { path: string; before: string | null }[] = [];
  try {
    for (const { name, text } of files) {
      const path = `${dir}/${name}`;
      written.push({ path, before: await adapter.read(path).catch(() => null) });
      await adapter.write(path, text!);
    }
  } catch (error) {
    for (const { path, before } of written) if (before !== null) await adapter.write(path, before).catch(() => {});
    throw new Error(`The files could not be written: ${error instanceof Error ? error.message : String(error)}`);
  }
}

/** Resolves with false if the user has to restart Obsidian. */
export async function reloadPlugin(app: App, id: string): Promise<boolean> {
  const { plugins } = app as App & { plugins?: PluginManager };
  if (!plugins?.disablePlugin || !plugins.enablePlugin) return false;
  try {
    // Otherwise Obsidian starts the new code with the old manifest, and the old version would be reported.
    await plugins.loadManifests?.();
    await plugins.disablePlugin(id);
    await plugins.enablePlugin(id);
    return true;
  } catch (error) {
    console.error("FlowFix: could not reload after the update", error);
    return false;
  }
}

function parseManifest(text: string): Partial<PluginManifest> | null {
  try {
    return JSON.parse(text) as Partial<PluginManifest>;
  } catch {
    return null;
  }
}
