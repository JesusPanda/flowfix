/** Decides which elements FlowFix may read at all. When in doubt it stays out. */

const CODE_WIDGET = ".monaco-editor, .cm-editor, .CodeMirror, .ace_editor, .xterm, [role='code']";
const CODE_TAG = /^(?:CODE|PRE|KBD|SAMP|TT)$/;

/** Fields the browser fills with an identity, an address or a secret. */
const AUTOCOMPLETE =
  /(?:^|\s)(?:cc-|one-time-code|username|(?:current|new)-password|webauthn|email|tel|url|impp|name|honorific|given-name|additional-name|family-name|nickname|organization|street-address|address-|postal-code|country|bday|transaction-)/i;
const STRUCTURED_INPUTMODE = /^(?:none|tel|url|email|numeric|decimal)$/i;

/** Whole words in a field's name, id or label. `camelCase` and `snake_case` are split first. */
const SECRET =
  /\b(?:password|passwd|passcode|passphrase|pwd|pass|otp|2 ?fa|mfa|totp|cvv|cvc|csc|card ?(?:number|no|num)|iban|routing|account ?(?:number|no)|ssn|secret|token|api ?key|pin|recovery|seed)\b/;
const IDENTITY =
  /\b(?:user ?name|user ?id|login|log ?in|e ?mail|phone|mobile|url|website|domain|host ?name|zip|post ?code|postal|name|surname|address|city|street)\b/;

const identifierWords = (value: string): string =>
  value
    .replace(/([\p{Ll}\p{N}])(\p{Lu})/gu, "$1 $2")
    .replace(/[^\p{L}\p{N}]+/gu, " ")
    .toLowerCase();

/** Fields that were ever a password stay off limits, also after "show password" turns them into plain text. */
const wasPassword = new WeakSet<Element>();

function parentOf(element: Element): Element | null {
  if (element.parentElement) return element.parentElement;
  const root = element.getRootNode();
  return root instanceof ShadowRoot ? root.host : null;
}

function* selfAndAncestors(element: Element): Generator<Element> {
  for (let el: Element | null = element; el; el = parentOf(el)) yield el;
}

export const isCodeElement = (element: Element): boolean => CODE_TAG.test(element.tagName);

export const isTextControl = (element: Element): element is HTMLInputElement | HTMLTextAreaElement =>
  element.tagName === "TEXTAREA" || element.tagName === "INPUT";

function editable(element: Element): boolean {
  for (const el of selfAndAncestors(element)) {
    const value = el.getAttribute("contenteditable")?.toLowerCase();
    if (value === "" || value === "true" || value === "plaintext-only") return true;
    if (value === "false") return false;
  }
  return element.ownerDocument.designMode === "on";
}

/** The text field or outermost editable element that an event target belongs to. */
export function findField(target: EventTarget | null | undefined): HTMLElement | null {
  if (!(target instanceof Element)) return null;
  if (isTextControl(target)) {
    if ((target as HTMLInputElement).type === "password") wasPassword.add(target);
    return target;
  }
  if (!editable(target)) return null;
  let host = target;
  while (host.parentElement && editable(host.parentElement)) host = host.parentElement;
  return host as HTMLElement;
}

export function isEligible(field: HTMLElement): boolean {
  // Google Docs draws its own text. What it exposes to the page is a hidden key catcher, not the document.
  if (/(?:^|\.)docs\.google\.com$/.test(field.ownerDocument.location?.hostname ?? "")) return false;
  if (isTextControl(field) && !isEligibleControl(field)) return false;
  let spellcheckKnown = false;
  for (const el of selfAndAncestors(field)) {
    if (isCodeElement(el) || el.matches(CODE_WIDGET)) return false;
    const spellcheck = el.getAttribute("spellcheck")?.toLowerCase();
    if (!spellcheckKnown && spellcheck !== undefined) {
      if (spellcheck === "false") return false;
      spellcheckKnown = true;
    }
  }
  return field.getAttribute("aria-readonly") !== "true";
}

function isEligibleControl(field: HTMLInputElement | HTMLTextAreaElement): boolean {
  if (field.disabled || field.readOnly || wasPassword.has(field)) return false;
  if (AUTOCOMPLETE.test(field.getAttribute("autocomplete") ?? "")) return false;
  if (STRUCTURED_INPUTMODE.test(field.getAttribute("inputmode") ?? "")) return false;
  const names = identifierWords(`${field.name} ${field.id}`);
  const labels = identifierWords(`${field.getAttribute("aria-label") ?? ""} ${field.placeholder}`);
  if (SECRET.test(names) || SECRET.test(labels)) return false;
  if (field.tagName === "TEXTAREA") return true;
  const input = field as HTMLInputElement;
  // A pattern or a fixed list of options means codes rather than prose.
  return /^(?:text|search)$/.test(input.type) && !input.pattern && !input.hasAttribute("list") && !IDENTITY.test(names);
}
