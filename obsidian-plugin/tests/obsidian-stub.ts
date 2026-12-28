/** Just enough of Obsidian to load the plugin outside the app. */
export const requests: { url: string; method?: string; body?: string }[] = [];
export let respond: (url: string, body?: string) => { status: number; json: unknown } = () => {
  throw new Error("net::ERR_CONNECTION_REFUSED");
};
export const setResponder = (fn: typeof respond): void => void (respond = fn);

export const requestUrl = async (r: { url: string; method?: string; body?: string }) => {
  requests.push(r);
  return respond(r.url, r.body);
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
export const notices: string[] = [];
export class Notice {
  constructor(message: string) {
    notices.push(message);
  }
}

export let apiVersionOk = true;
export const setApiVersionOk = (ok: boolean): void => void (apiVersionOk = ok);
export const requireApiVersion = (): boolean => apiVersionOk;

/** The few helpers Obsidian adds to elements that the settings use. */
const el = <T extends HTMLElement>(node: T): T =>
  Object.assign(node, {
    empty: () => node.replaceChildren(),
    setText: (text: string) => void (node.textContent = text),
    toggleClass: (cls: string, on: boolean) => void node.classList.toggle(cls, on),
    createDiv: (o: { cls?: string } = {}) => {
      const div = el(document.createElement("div"));
      if (o.cls) div.className = o.cls;
      node.append(div);
      return div;
    },
  });

/** A settings row with real form elements. Needs jsdom. */
export class Setting {
  descEl = el(document.createElement("div"));
  selectEl = document.createElement("select");
  buttonEl = document.createElement("button");
  addDropdown(build: (d: any) => void): this {
    const { selectEl } = this;
    const dropdown = {
      addOption: (value: string, label: string) => (selectEl.append(new Option(label, value)), dropdown),
      setValue: (value: string) => ((selectEl.value = value), dropdown),
      setDisabled: (off: boolean) => ((selectEl.disabled = off), dropdown),
      onChange: (fn: (value: string) => void) => (selectEl.addEventListener("change", () => fn(selectEl.value)), dropdown),
    };
    build(dropdown);
    return this;
  }
  addButton(build: (b: any) => void): this {
    const { buttonEl } = this;
    const button = {
      setCta: () => button,
      setButtonText: (text: string) => ((buttonEl.textContent = text), button),
      setDisabled: (off: boolean) => ((buttonEl.disabled = off), button),
      onClick: (fn: () => void) => (buttonEl.addEventListener("click", fn), button),
    };
    build(button);
    return this;
  }
}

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
  manifest = { id: "flowfix", version: "0.1.0", dir: ".obsidian/plugins/flowfix" };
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
