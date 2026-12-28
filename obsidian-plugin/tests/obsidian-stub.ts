/** Just enough of Obsidian to load the plugin outside the app. */
export const requests: { url: string; method?: string; body?: string }[] = [];
export let respond: (url: string) => { status: number; json: unknown } = () => {
  throw new Error("net::ERR_CONNECTION_REFUSED");
};
export const setResponder = (fn: typeof respond): void => void (respond = fn);

export const requestUrl = async (r: { url: string; method?: string; body?: string }) => {
  requests.push(r);
  return respond(r.url);
};
export const debounce = <A extends unknown[]>(fn: (...a: A) => void, ms: number) => {
  let timer: ReturnType<typeof setTimeout>;
  return (...a: A) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...a), ms);
  };
};
export const getAllTags = (cache: { tags?: { tag: string }[] }) => cache.tags?.map((t) => t.tag) ?? null;
export const parseFrontMatterAliases = (fm: { aliases?: string[] } | null) => fm?.aliases ?? null;
export class Notice {}

export class PluginSettingTab {
  constructor(public app: unknown, public plugin: { settings: object }) {}
  update(): void {}
  refreshDomState(): void {}
}

export class Plugin {
  settings: unknown;
  commands: Record<string, any> = {};
  extensions: unknown[] = [];
  tabs: any[] = [];
  status: any;
  constructor(public app: any, public stored: unknown = null) {}
  loadData = async () => this.stored;
  saveData = async (data: unknown) => void (this.stored = structuredClone(data));
  addCommand = (c: { id: string }) => void (this.commands[c.id] = c);
  registerEditorExtension = (e: unknown) => void this.extensions.push(e);
  registerDomEvent = (el: HTMLElement, type: string, fn: () => void) => el.addEventListener(type, fn);
  registerEvent = () => {};
  addSettingTab = (t: unknown) => void this.tabs.push(t);
  addStatusBarItem = () =>
    (this.status = Object.assign(document.createElement("div"), {
      addClass(this: HTMLElement, ...c: string[]) { this.classList.add(...c); },
      toggleClass(this: HTMLElement, c: string, on: boolean) { this.classList.toggle(c, on); },
      setText(this: HTMLElement, t: string) { this.textContent = t; },
    }));
}
