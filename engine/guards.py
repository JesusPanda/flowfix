"""Fast deterministic guards to protect names, numbers, code, URLs, slang, and jargon."""

from __future__ import annotations

import re
from typing import Container, Set

# Common casual English, internet slang, contractions, and dev abbreviations that
# language models frequently try to "over-correct" into formal words.
DEFAULT_SLANG_AND_TECH: Set[str] = {
    "lowkey", "highkey", "idk", "tbh", "ngl", "lmao", "lmfao", "lol", "omg",
    "brb", "btw", "imo", "imho", "fyi", "irl", "rn", "af", "smh", "ikr",
    "gonna", "wanna", "gotta", "kinda", "sorta", "dunno", "lemme", "gimme",
    "ain't", "y'all", "yall", "bro", "bruh", "dude", "vibe", "vibes", "vibing",
    "yeah", "yep", "nope", "nah", "yup", "ok", "okay", "k", "pls", "plz",
    "thx", "ty", "np", "gg", "dm", "dms", "pm", "pms", "op", "tl;dr", "tldr",
    "dev", "devs", "repo", "repos", "config", "configs", "plugin", "plugins",
    "app", "apps", "async", "sync", "todo", "todos", "fixme", "hacky", "janky",
    "cli", "gui", "ui", "ux", "api", "apis", "sdk", "ide", "os", "vm", "vms",
    "cpu", "cpus", "gpu", "gpus", "npu", "ram", "vram", "ssd", "hdd",
    "llm", "llms", "slm", "slms", "ml", "ai", "nlp", "rag", "kv", "lora", "qlora",
    "onnx", "cuda", "pytorch", "torch", "numpy", "scipy", "fastapi", "uvicorn",
    "symspell", "modernbert", "deberta", "roberta", "distilbert", "electra",
    "ettin", "byt5", "smollm", "qwen", "gemma", "llama", "ollama", "vllm",
    "obsidian", "markdown", "json", "jsonl", "yaml", "yml", "toml", "html",
    "css", "js", "ts", "tsx", "jsx", "py", "rs", "cpp", "wasm", "webgpu",
    "github", "git", "mac", "macos", "ios", "ipad", "iphone", "linux", "windows",
    "discord", "slack", "notion", "vscode", "neovim", "vim", "emacs", "docker",
    "regex", "regexp", "stdin", "stdout", "stderr", "localhost", "http", "https",
    "url", "urls", "uri", "uuid", "utf", "ascii", "unicode", "token", "tokens",
    "tokenizer", "tokenizers", "logprob", "logprobs", "logit", "logits",
    "embeddings", "embedding", "rerank", "reranker", "backprop", "finetune",
    "fine-tune", "finetuning", "fine-tuning", "pretrain", "pretraining",
    "autocorrect", "autocomplete", "spellcheck", "spellchecker", "keystroke",
    "keystrokes", "qwerty", "dvorak", "colemak", "backspaces", "unigram",
    "bigram", "trigram", "ngram", "ngrams", "n-gram", "n-grams", "metaphone",
    "levenshtein", "damerau", "deltanet", "flashattention", "gguf", "safetensors",
    "bfloat16", "fp16", "fp32", "int8", "int4", "quantized", "quantization",
    "subagent", "subagents", "codebase", "worktree", "daemon", "daemons",
    "dataset", "datasets", "changelog", "changelogs", "reranking", "reranked",
    "interpretability", "polars", "sqlite", "pandas", "duckdb", "postgres",
    "midterm", "midterms", "syllabus", "flashcard", "flashcards", "anki",
    "pdf", "pdfs", "csv", "tsv", "sql", "nosql", "graphql", "rest", "grpc",
    "wifi", "wi-fi", "bluetooth", "usb", "hdmi", "rgb", "fps", "hz", "ghz",
    "mhz", "ms", "kb", "mb", "gb", "tb", "wpm", "mph", "kph", "bpm",
    "etc", "eg", "ie", "vs", "approx", "min", "max", "avg", "std", "info",
    "intro", "outro", "demo", "demos", "proto", "spec", "specs", "docs", "doc",
    "auth", "oauth", "jwt", "ssh", "ssl", "tls", "dns", "vpn", "ip", "ips",
    "ok", "hmm", "uh", "um", "ohh", "ooh", "aha", "woah", "whoa", "yay",
}

# Common titles/honorifics indicating the next capitalized word is a person's name.
NAME_TITLES: Set[str] = {
    "mr", "mr.", "mrs", "mrs.", "ms", "ms.", "miss", "dr", "dr.",
    "prof", "prof.", "professor", "sir", "madam", "lord", "lady",
    "rev", "rev.", "capt", "capt.", "captain", "gen", "gen.", "sen", "sen.",
    "rep", "rep.", "gov", "gov.", "pres", "pres.", "st", "st.", "saint",
}

# Common first names (compact high-coverage set to prevent false corrections of names)
COMMON_FIRST_NAMES: Set[str] = {
    "aaron", "abigail", "adam", "adrian", "aiden", "alex", "alexander", "alexandra",
    "alexis", "alice", "alicia", "allison", "amanda", "amber", "amelia", "amy",
    "andrea", "andrew", "angela", "anna", "anthony", "aria", "ariana", "arthur",
    "ashley", "audrey", "austin", "ava", "avery", "bailey", "barbara", "ben",
    "benjamin", "beth", "blake", "brandon", "brayden", "brenda", "brian", "brianna",
    "brittany", "brooke", "bruce", "bryan", "caleb", "cameron", "camila", "carl",
    "carlos", "carmen", "carol", "caroline", "carter", "casey", "catherine", "charles",
    "charlie", "charlotte", "chase", "chloe", "chloé", "chris", "christian", "christina",
    "christopher", "claire", "clara", "cole", "colin", "connor", "cooper", "courtney",
    "craig", "crystal", "daniel", "danielle", "david", "dean", "deborah", "dennis",
    "derek", "devin", "diana", "diego", "dominic", "donald", "donna", "dorothy",
    "douglas", "dylan", "edward", "elena", "eli", "elias", "elijah", "elizabeth",
    "ella", "ellie", "emily", "emma", "eric", "erica", "erik", "erin", "ethan",
    "eugene", "eva", "evan", "evelyn", "ezra", "faith", "felix", "finn", "francesca",
    "francis", "frank", "fred", "gabriel", "gabriella", "garrett", "gary", "gavin",
    "george", "georgia", "gianna", "grace", "graham", "grant", "greg", "gregory",
    "hailey", "hannah", "harold", "harper", "harry", "hayden", "hazel", "heather",
    "helen", "henry", "holly", "hudson", "hunter", "ian", "ibrahim", "isaac",
    "isabella", "isabelle", "isaiah", "ivan", "ivy", "jack", "jackson", "jacob",
    "jade", "jaden", "jake", "james", "jamie", "jane", "janet", "jared", "jasmine",
    "jason", "jasper", "javier", "jay", "jayden", "jean", "jeff", "jeffrey",
    "jenna", "jennifer", "jeremy", "jerry", "jesse", "jessica", "jesus", "jill",
    "jim", "jimmy", "joan", "jocelyn", "joe", "joel", "john", "johnny", "jon",
    "jonah", "jonathan", "jordan", "jorge", "jose", "joseph", "josh", "joshua",
    "josiah", "joy", "joyce", "juan", "judith", "judy", "julia", "julian", "julie",
    "justin", "kaelen", "kai", "kaitlyn", "karen", "karl", "kate", "katelyn",
    "katherine", "kathleen", "kathryn", "kathy", "katie", "kayla", "kaylee", "keith",
    "kelly", "kelsey", "ken", "kendall", "kennedy", "kenneth", "kevin", "khloe",
    "kim", "kimberly", "kyle", "kylie", "landon", "larry", "laura", "lauren",
    "lawrence", "layla", "leah", "leo", "leon", "leonard", "leonardo", "leslie",
    "levi", "liam", "lillian", "lily", "lincoln", "linda", "lindsay", "lisa",
    "logan", "lorenzo", "louis", "luca", "lucas", "lucy", "luis", "luke", "luna",
    "lydia", "mackenzie", "madeline", "madison", "makayla", "malcolm", "marc",
    "marco", "marcus", "margaret", "maria", "mariah", "marie", "marilyn", "mario",
    "mark", "martha", "martin", "marvin", "mary", "mason", "mateo", "mathew",
    "matteo", "matthew", "maya", "megan", "melanie", "melissa", "mia", "micah",
    "michael", "michelle", "miguel", "mike", "mila", "miles", "miranda", "mitchell",
    "molly", "monica", "morgan", "muhammad", "nadia", "naomi", "natalie", "natasha",
    "nathan", "nathaniel", "neil", "nicholas", "nick", "nicole", "nikolai", "nina",
    "noah", "nolan", "nora", "norman", "oliver", "olivia", "omar", "oscar", "owen",
    "paige", "pamela", "parker", "patricia", "patrick", "paul", "paula", "payton",
    "penelope", "peter", "peyton", "philip", "phillip", "piper", "priya", "quinn",
    "rachel", "rafael", "raj", "ralph", "randy", "raymond", "rebecca", "reed",
    "renee", "reuben", "rhys", "ricardo", "richard", "rick", "riley", "rita",
    "rob", "robert", "roberto", "robin", "roger", "roman", "ron", "ronald", "rosa",
    "rose", "ross", "rowan", "roy", "ruby", "russell", "ruth", "ryan", "sabrina",
    "sadie", "sam", "samantha", "samuel", "sandra", "sara", "sarah", "savannah",
    "scarlett", "scott", "sean", "sebastian", "selena", "serena", "sergio", "seth",
    "shane", "shannon", "sharon", "shaun", "shawn", "sheila", "shelby", "sherry",
    "shirley", "sienna", "sierra", "simon", "skylar", "sofia", "sophia", "sophie",
    "soren", "spencer", "stacy", "stanley", "stella", "stephanie", "stephen",
    "steve", "steven", "stewart", "stuart", "summer", "susan", "suzanne", "sydney",
    "sylvia", "tammy", "tanner", "tara", "tariq", "taylor", "ted", "teresa",
    "terry", "tessa", "theo", "theodore", "theresa", "thomas", "tiffany", "tim",
    "timothy", "tina", "tobias", "todd", "tom", "tommy", "tony", "tracy", "travis",
    "trevor", "trinity", "tristan", "troy", "tyler", "valerie", "vanessa", "veronica",
    "victor", "victoria", "vincent", "violet", "virginia", "vivian", "wade", "walter",
    "wanda", "warren", "wayne", "wendy", "wesley", "weston", "whitney", "william",
    "willow", "wyatt", "xavier", "yasmin", "zach", "zachary", "zack", "zane", "zayd",
    "zoe", "zoey",
}

# Regexes for structured tokens that must NEVER be autocorrected
_RE_HAS_DIGIT = re.compile(r"\d")
_RE_URL = re.compile(r"^(?:https?://|www\.|ftp://|mailto:|file://)", re.IGNORECASE)
_RE_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_RE_FILE_OR_DOT = re.compile(r"^[A-Za-z0-9_-]+\.[A-Za-z0-9]{1,6}$")
_RE_CODE_IDENT = re.compile(r"(?:_|::|->|=>|/|\\)")
_RE_CAMEL_CASE = re.compile(r"^[a-z]+[A-Z][A-Za-z]*$|^[A-Z][a-z]+[A-Z][A-Za-z]*$|^[A-Z]{2,}[a-z][A-Za-z]*$")
_RE_ALL_CAPS = re.compile(r"^[A-Z]{2,}(?:s|'s)?$")
_RE_PURE_PUNCT = re.compile(r"^[^A-Za-z\u00C0-\u024F]+$")
_RE_WIKILINK_OR_TAG = re.compile(r"^(?:\[\[|#|@|\$|`)")
_RE_SENTENCE_END = re.compile(r"[.!?\n]\s*$")
_RE_CAPITALIZED = re.compile(r"^[A-Z\u00C0-\u00DE][a-z\u00DF-\u00FF'\u2019-]+$")
_RE_HYPHEN_PROPER = re.compile(r"^[A-Z][a-z]+-[A-Z][a-z]+$")
_RE_POSSESSIVE_PROPER = re.compile(r"^[A-Z][a-z]+'s$")
_RE_MAC_MC_O_NAME = re.compile(r"^(?:O'|Mc|Mac|Al-|El-|De|Van|Von)[A-Z][a-z]+$")
_RE_ATTACHED_EXT = re.compile(r"^\.(?:py|js|ts|tsx|jsx|rs|go|cpp|c|h|md|txt|json|jsonl|yaml|yml|toml|ini|cfg|csv|tsv|sql|html|css|sh|ps1|bat|exe|dll|so|onnx|pt|pth|bin|gguf|safetensors|pdf|png|jpg|jpeg|svg|zip|tar|gz|com|org|net|io|dev|ai|edu|gov|gg)\b", re.IGNORECASE)


def is_in_protected_markdown_span(text_before: str, text_after: str) -> bool:
    """Detect whether the cursor/target sits inside code, math, wikilinks, URLs, or frontmatter."""
    # YAML frontmatter at top of file
    stripped = text_before.lstrip()
    if stripped.startswith("---\n") or stripped.startswith("---\r\n"):
        # Count '---' lines; if odd, we are still inside frontmatter
        fence_lines = re.findall(r"(?m)^---\s*$", text_before)
        if len(fence_lines) == 1:
            return True

    # Fenced code block (``` or ~~~)
    if text_before.count("```") % 2 == 1:
        return True
    if text_before.count("~~~") % 2 == 1:
        return True

    # Inline code (`...`) on the current line
    last_line_before = text_before.rsplit("\n", 1)[-1]
    if last_line_before.count("`") % 2 == 1:
        return True

    # Display math $$...$$
    if text_before.count("$$") % 2 == 1:
        return True

    # Inline math $...$ on current line (ignoring currency like "$42")
    # Count standalone $ not followed by a digit
    non_currency_dollars = re.findall(r"(?<!\$)\$(?!\d|\$)", last_line_before)
    if len(non_currency_dollars) % 2 == 1:
        return True

    # Unclosed wikilink [[...]]
    last_open_wiki = last_line_before.rfind("[[")
    if last_open_wiki != -1 and "]]" not in last_line_before[last_open_wiki:]:
        return True

    # Inside Markdown link URL ](...)
    last_link_url = last_line_before.rfind("](")
    if last_link_url != -1 and ")" not in last_line_before[last_link_url:]:
        return True

    # Inside HTML tag <...>
    last_lt = last_line_before.rfind("<")
    if last_lt != -1 and ">" not in last_line_before[last_lt:]:
        return True

    return False


def is_sentence_start(text_before: str) -> bool:
    """Return True if text_before ends at start of text, newline, or sentence-ending punctuation."""
    s = text_before.rstrip(" \t\"'([{-*")
    if not s:
        return True
    return bool(_RE_SENTENCE_END.search(s))


def get_prev_word(text_before: str) -> str:
    """Extract the immediately preceding word token from text_before."""
    tokens = re.findall(r"[A-Za-z0-9'.-]+", text_before)
    return tokens[-1] if tokens else ""


def get_next_word(text_after: str) -> str:
    """Extract the immediately following word token from text_after."""
    tokens = re.findall(r"[A-Za-z0-9'.-]+", text_after)
    return tokens[0] if tokens else ""


def should_protect_word(
    word: str,
    text_before: str = "",
    text_after: str = "",
    known_dict: Container[str] | None = None,
    vault_terms: Container[str] | None = None,
    personal_allowlist: Container[str] | None = None,
    protect_proper_names: bool = True,
) -> tuple[bool, str]:
    """Return (is_protected, reason) if a token must NOT be auto-corrected."""
    if not word or len(word) <= 1:
        return True, "single_char"

    if is_in_protected_markdown_span(text_before, text_after):
        return True, "markdown_protected_span"

    # Strip outer quotes/brackets for structural checks
    core = word.strip(".,;:!?\"'()[]{}")
    if not core or _RE_PURE_PUNCT.match(core):
        return True, "punctuation"

    if _RE_WIKILINK_OR_TAG.match(word):
        return True, "markdown_syntax"

    # Immediately preceded by #, @, /, \, ~, or part of a dotted filename/domain/path (e.g. pyproject.toml, llama.cpp)
    if text_before and text_before[-1] in "#@/\\~_.":
        return True, "attached_syntax_or_path"
    if text_after and (_RE_ATTACHED_EXT.match(text_after) or text_after.startswith(("://", "/", "\\", "@", "_")) or (text_after.startswith(".") and len(text_after) > 1 and text_after[1].isalpha())):
        return True, "attached_filename_or_domain"

    if _RE_HAS_DIGIT.search(core):
        return True, "contains_digit"

    if _RE_URL.match(core) or _RE_EMAIL.match(core):
        return True, "url_or_email"

    if _RE_FILE_OR_DOT.match(core):
        return True, "filename_or_domain"

    if _RE_CODE_IDENT.search(core):
        return True, "code_identifier"

    if _RE_CAMEL_CASE.match(core):
        return True, "camel_case"

    if _RE_ALL_CAPS.match(core):
        return True, "acronym_all_caps"

    lower = core.lower()

    if lower in NAME_TITLES:
        return True, "honorific_title"

    if lower in DEFAULT_SLANG_AND_TECH:
        return True, "slang_or_tech"

    if personal_allowlist and (core in personal_allowlist or lower in personal_allowlist):
        return True, "personal_allowlist"

    if vault_terms and (core in vault_terms or lower in vault_terms):
        return True, "vault_term"

    # Proper name / first+last name protection
    if protect_proper_names and core[0].isupper():
        if _RE_MAC_MC_O_NAME.match(core) or _RE_HYPHEN_PROPER.match(core):
            return True, "proper_name_pattern"

        if lower in COMMON_FIRST_NAMES:
            return True, "common_first_name"

        prev_w = get_prev_word(text_before)
        next_w = get_next_word(text_after)

        # Preceded by honorific title: "Dr. Henriksson", "Prof. Vance"
        if prev_w.lower() in NAME_TITLES:
            return True, "titled_proper_name"

        # Part of a multi-word capitalized sequence: "Matteo Rossi", "Kaelen Vance", "Canadian School"
        prev_is_cap = bool(prev_w and prev_w[0].isupper() and prev_w.lower() not in {"i", "a"})
        next_is_cap = bool(next_w and next_w[0].isupper() and next_w.lower() not in {"i"})
        if prev_is_cap and not is_sentence_start(text_before):
            return True, "multiword_proper_name_second"
        if next_is_cap and (not is_sentence_start(text_before) or (known_dict is not None and lower not in known_dict)):
            return True, "multiword_proper_name_first"

        # Mid-sentence capitalized word that isn't a common lowercase typo
        # (e.g., "... talked to Henriksson yesterday" or "... visited Vancouver")
        if not is_sentence_start(text_before):
            if _RE_CAPITALIZED.match(core) or _RE_POSSESSIVE_PROPER.match(core):
                if known_dict is None or lower not in known_dict:
                    return True, "mid_sentence_proper_noun"
        # Any word containing non-ASCII diacritics (Björn, Chloé, Müller, café)
        if any(ord(ch) > 127 for ch in core):
            return True, "unicode_diacritic_word"

    return False, ""


def preserve_casing(original: str, replacement: str) -> str:
    """Match replacement casing to the original typed token."""
    if not original or not replacement:
        return replacement
    if original.isupper() and len(original) > 1:
        return replacement.upper()
    if original[0].isupper() and (len(original) == 1 or original[1:].islower()):
        return replacement[0].upper() + replacement[1:]
    return replacement


def surface_form(original: str, replacement: str) -> str:
    """The text a replacement takes on the page: original's casing, with the pronoun I capitalized."""
    if replacement.lower() in {"i'm", "i've", "i'd", "i'll"}:
        return "I" + replacement[1:]
    return preserve_casing(original, replacement)
