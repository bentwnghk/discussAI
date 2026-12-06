import type {
  ContentLevel,
  DialogueItem,
  Worksheet,
  WorksheetIdea,
  WorksheetMatch,
  WorksheetPrompt,
  WorksheetSentence,
} from "@/types";

/** What the model suggests; `buildWorksheet` checks it against the transcript. */
export interface WorksheetDraft {
  blanks: string[][];
  prompts: {
    prompt: string;
    ideas: {
      sentences: {
        kind: "scramble" | "translate";
        english: string;
        chinese: string;
        blankWords: string[];
      }[];
    }[];
  }[];
  matching: { strategy: string; example: string; speaker: string }[];
}

export interface WordToken {
  word: string;
  start: number;
  end: number;
}

const WORD_RE = /[A-Za-z0-9]+(?:['’][A-Za-z]+)*(?:-[A-Za-z0-9]+)*/g;

/** The words of a text with their positions: one blank is one token. */
export function tokenize(text: string): WordToken[] {
  return [...text.matchAll(WORD_RE)].map((m) => ({
    word: m[0],
    start: m.index ?? 0,
    end: (m.index ?? 0) + m[0].length,
  }));
}

/** Plain text of notes HTML, one line per <br>. */
export function htmlToText(html: string): string {
  return html
    .replace(/<\/(tr|p|div|li)>/gi, "\n")
    .replace(/<\/(td|th)>/gi, " | ")
    .replace(/<br\s*\/?>/gi, "\n")
    .replace(/<[^>]+>/g, "")
    .replace(/&nbsp;/g, " ")
    .replace(/&amp;/g, "&")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"')
    .replace(/&#0?39;/g, "'")
    .replace(/[ \t]+/g, " ")
    .replace(/\n\s*\n+/g, "\n")
    .trim();
}

const STOPWORDS = new Set(
  (
    "a about above after again all also am an and any are as at be because been before being below between both but by can could did do does doing down during each few for from further had has have having he her here hers herself him himself his how i if in into is it its itself just let me more most my myself no nor not now of off on once only or other our ours ourselves out over own same she should so some such than that the their theirs them themselves then there these they this those through to too under until up very was we were what when where which while who whom why will with would you your yours yourself yourselves yeah well like really think say said get got go going one"
  ).split(" ")
);

const MAX_BLANKS_PER_TURN = 3;
const MIN_BLANKS_PER_TURN = 2;

function isContentWord(word: string): boolean {
  const lower = word.toLowerCase();
  return lower.length >= 3 && !STOPWORDS.has(lower) && !/^\d+$/.test(lower);
}

function normalize(word: string): string {
  return word.toLowerCase().replace(/’/g, "'");
}

/**
 * Indexes of the tokens of `text` to blank out: the suggested words that really
 * occur in it (each at most once), topped up with its longest content words
 * until there are `min`, and never more than `max`.
 */
export function pickBlankIndexes(
  text: string,
  suggested: string[],
  { min = MIN_BLANKS_PER_TURN, max = MAX_BLANKS_PER_TURN } = {}
): number[] {
  const tokens = tokenize(text);
  const chosen = new Set<number>();

  const words = suggested
    .flatMap((entry) => entry.split(/\s+/))
    .map((w) => w.replace(/^[^A-Za-z0-9]+|[^A-Za-z0-9]+$/g, ""))
    .filter(Boolean);

  let cursor = 0;
  for (const word of words) {
    if (!isContentWord(word)) continue;
    const target = normalize(word);
    const matches = (i: number) =>
      !chosen.has(i) && normalize(tokens[i].word) === target;
    let found = -1;
    for (let i = cursor; i < tokens.length && found < 0; i++) if (matches(i)) found = i;
    for (let i = 0; i < cursor && found < 0; i++) if (matches(i)) found = i;
    if (found >= 0) {
      chosen.add(found);
      cursor = found + 1;
    }
  }

  const kept = [...chosen].sort((a, b) => a - b).slice(0, max);
  const result = new Set(kept);

  if (result.size < min) {
    const fillers = tokens
      .map((token, index) => ({ token, index }))
      .filter(({ token, index }) => !result.has(index) && isContentWord(token.word))
      .sort((a, b) => b.token.word.length - a.token.word.length || a.index - b.index);
    for (const { index } of fillers) {
      if (result.size >= min) break;
      result.add(index);
    }
  }

  return [...result].sort((a, b) => a - b);
}

function hashString(value: string): number {
  let hash = 2166136261;
  for (let i = 0; i < value.length; i++) {
    hash ^= value.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
}

/** Small seeded generator: the same worksheet always shuffles the same way. */
function seededRandom(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** The items in an order fixed by `seedKey`. */
export function seededShuffle<T>(items: T[], seedKey: string): T[] {
  return shuffled(items, seededRandom(hashString(seedKey)));
}

function shuffled<T>(items: T[], random: () => number): T[] {
  const copy = [...items];
  for (let i = copy.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return copy;
}

/** "The" at the start of a sentence would give the order away; "I" stays. */
function lowerFirstWord(word: string): string {
  if (/^I(?:$|['’]|[^A-Za-z])/.test(word)) return word;
  if (/^[A-Z]{2,}/.test(word)) return word;
  return word.charAt(0).toLowerCase() + word.slice(1);
}

/** The words of a sentence in their correct order, as the scramble shows them. */
export function correctWords(sentence: string): string[] {
  const words = sentence.trim().split(/\s+/).filter(Boolean);
  return words.map((w, i) => (i === 0 ? lowerFirstWord(w) : w));
}

/** The words of a sentence in a different order from the correct one. */
export function scrambleSentence(sentence: string, seedKey: string): string[] {
  const correct = correctWords(sentence);
  if (correct.length < 2) return correct;
  for (let attempt = 0; attempt < 20; attempt++) {
    const order = shuffled(correct, seededRandom(hashString(`${seedKey}:${attempt}`)));
    if (order.some((w, i) => w !== correct[i])) return order;
  }
  return [...correct].reverse();
}

/** A permutation of 0..n-1 that moves every index when it can. */
function shuffledOrder(n: number, seedKey: string): number[] {
  const identity = Array.from({ length: n }, (_, i) => i);
  if (n < 2) return identity;
  for (let attempt = 0; attempt < 50; attempt++) {
    const order = shuffled(identity, seededRandom(hashString(`${seedKey}:${attempt}`)));
    if (order.every((value, i) => value !== i)) return order;
  }
  return [...identity.slice(1), identity[0]];
}

const clean = (value: string) => value.replace(/\s+/g, " ").trim();

function buildSentence(
  draft: WorksheetDraft["prompts"][number]["ideas"][number]["sentences"][number],
  seedKey: string
): WorksheetSentence | null {
  const english = clean(draft.english);
  const chinese = clean(draft.chinese);
  if (!english || tokenize(english).length < 4) return null;

  if (draft.kind === "translate" && chinese) {
    return {
      kind: "translate",
      english,
      chinese,
      blanks: pickBlankIndexes(english, draft.blankWords, { min: 2, max: 4 }),
    };
  }
  return { kind: "scramble", english, chinese, scrambled: scrambleSentence(english, `${seedKey}:${english}`) };
}

/**
 * Turns a model's suggestions into a worksheet: every blank is a real word of
 * the transcript, every scramble differs from its answer, the matching column
 * is shuffled. Throws when too little is usable to make a worksheet.
 */
export function buildWorksheet(
  items: DialogueItem[],
  draft: WorksheetDraft,
  level: ContentLevel
): Worksheet {
  // The shuffles are stored with the worksheet, so a fresh random seed per
  // worksheet is safe; a fixed one would repeat the same answer pattern.
  const seed = crypto.randomUUID();
  const blanks = items.map((item, i) => pickBlankIndexes(item.text, draft.blanks[i] ?? []));

  const prompts: WorksheetPrompt[] = [];
  draft.prompts.forEach((prompt, pi) => {
    const ideas: WorksheetIdea[] = [];
    prompt.ideas.slice(0, 3).forEach((idea, ii) => {
      const sentences = idea.sentences
        .slice(0, 3)
        .map((s, si) => buildSentence(s, `${seed}:${pi}:${ii}:${si}`))
        .filter((s): s is WorksheetSentence => s !== null);
      if (sentences.length > 0) ideas.push({ sentences });
    });
    const text = clean(prompt.prompt);
    if (text && ideas.length > 0) prompts.push({ prompt: text, ideas });
  });

  const seen = new Set<string>();
  const pairs: WorksheetMatch[] = [];
  for (const pair of draft.matching) {
    const strategy = clean(pair.strategy);
    const example = clean(pair.example);
    const key = strategy.toLowerCase();
    if (!strategy || !example || seen.has(key)) continue;
    seen.add(key);
    pairs.push({ strategy, example, speaker: clean(pair.speaker) || null });
    if (pairs.length === 8) break;
  }

  if (prompts.length === 0 || pairs.length < 2) {
    throw new Error("The AI did not return a usable worksheet. Please try again.");
  }

  return {
    level,
    createdAt: new Date().toISOString(),
    blanks,
    prompts,
    matching: { pairs, order: shuffledOrder(pairs.length, `${seed}:matching`) },
  };
}

const CJK_RE = /[\u3400-\u9fff\uf900-\ufaff]/;
const TRAILING_PARENS_RE = /\s*[（(][^()（）]*[)）]\s*$/;

/**
 * Strategies are printed in English only: drop a trailing Chinese name in
 * brackets from worksheets stored before this was the rule. A parenthetical
 * without Chinese (or a strategy with nothing English left) is kept as is.
 */
export function englishStrategy(strategy: string): string {
  const english = strategy.replace(TRAILING_PARENS_RE, "").trim();
  return english && CJK_RE.test(strategy.slice(english.length)) ? english : strategy;
}

/** Splits a text into plain stretches and the blanked-out words, in order. */
export function splitAtBlanks(
  text: string,
  blankIndexes: number[]
): { text: string; blank: boolean }[] {
  const tokens = tokenize(text);
  const wanted = [...new Set(blankIndexes)]
    .filter((i) => Number.isInteger(i) && i >= 0 && i < tokens.length)
    .sort((a, b) => a - b);

  const parts: { text: string; blank: boolean }[] = [];
  let position = 0;
  for (const index of wanted) {
    const token = tokens[index];
    if (token.start > position) parts.push({ text: text.slice(position, token.start), blank: false });
    parts.push({ text: token.word, blank: true });
    position = token.end;
  }
  if (position < text.length) parts.push({ text: text.slice(position), blank: false });
  return parts;
}
