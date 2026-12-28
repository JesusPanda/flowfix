import type { VaultVocab } from "./protocol";

/** The slice of a note's metadata that vocabulary needs. */
export interface NoteTerms {
  title: string;
  aliases: string[];
  tags: string[];
  headings: string[];
}

export const MAX_TERMS = 20_000;
const BATCH = 200;

/** Reads notes in small batches so a large vault never stalls the interface. */
export async function collectVocab(
  vault: string,
  notes: Iterable<NoteTerms>,
  custom: string[],
  pause: () => Promise<void>,
): Promise<VaultVocab> {
  const groups = {
    custom: new Set(custom),
    titles: new Set<string>(),
    aliases: new Set<string>(),
    tags: new Set<string>(),
    headings: new Set<string>(),
  };
  let n = 0;
  for (const note of notes) {
    groups.titles.add(note.title);
    note.aliases.forEach((a) => groups.aliases.add(a));
    note.tags.forEach((t) => groups.tags.add(t.replace(/^#/, "")));
    note.headings.forEach((h) => groups.headings.add(h));
    if (++n % BATCH === 0) await pause();
  }

  let budget = MAX_TERMS;
  const take = (terms: Set<string>): string[] => {
    const kept = [...new Set([...terms].map((t) => t.trim()))]
      // A name without any letters, such as a daily note "2026-12-28", teaches nothing.
      .filter((t) => t.length >= 2 && t.length <= 80 && /\p{L}/u.test(t))
      .sort()
      .slice(0, budget);
    budget -= kept.length;
    return kept;
  };
  // Most trusted first, so headings are what gets cut in a huge vault.
  const [customTerms, titles, aliases, tags, headings] = [
    take(groups.custom),
    take(groups.titles),
    take(groups.aliases),
    take(groups.tags),
    take(groups.headings),
  ];
  return { vault, titles, aliases, headings, tags, custom: customTerms };
}
