import { correctWords, englishStrategy, seededShuffle, splitAtBlanks } from "@/lib/worksheet/build";
import type { DialogueItem, Worksheet, WorksheetExercise } from "@/types";

/** Points an item is worth when answered right the first time. */
export const POINTS_PER_ITEM = 10;
/** Tries an item gets before its answer is shown. */
export const MAX_ATTEMPTS = 2;
/** Points a hint costs on the item it was used for. */
export const HINT_PENALTY = 2;
export const MAX_HINTS = 3;

export const EXERCISE_LABELS: Record<WorksheetExercise, string> = {
  blanks: "Listen & Fill",
  scramble: "Sentence Builder",
  matching: "Strategy Match",
};

export interface BlankPart {
  text: string;
  blank: boolean;
}

export interface BlankTurn {
  /** Index of the turn in the transcript. */
  turn: number;
  speaker: string;
  parts: BlankPart[];
  /** The blanked-out words, in order. */
  answers: string[];
}

const answersOf = (parts: BlankPart[]) => parts.filter((part) => part.blank).map((part) => part.text);

/** The turns of the transcript that have blanks, ready to play. */
export function buildBlankTurns(items: DialogueItem[], worksheet: Worksheet): BlankTurn[] {
  const turns: BlankTurn[] = [];
  items.forEach((item, turn) => {
    const parts = splitAtBlanks(item.text, worksheet.blanks[turn] ?? []);
    const answers = answersOf(parts);
    if (answers.length > 0) turns.push({ turn, speaker: item.speaker, parts, answers });
  });
  return turns;
}

export interface PracticeSentence {
  prompt: string;
  promptIndex: number;
  ideaIndex: number;
  sentenceIndex: number;
  kind: "scramble" | "translate";
  english: string;
  chinese: string;
  /** Scramble: the words in the order they are handed out. */
  tiles: string[];
  /** Scramble: the words in the right order. */
  words: string[];
  /** Translate: the sentence with its blanks. */
  parts: BlankPart[];
  /** Translate: the blanked-out words, in order. */
  answers: string[];
}

/** Every sentence of the worksheet, in the order of the printed exercise. */
export function buildSentences(worksheet: Worksheet): PracticeSentence[] {
  const sentences: PracticeSentence[] = [];
  worksheet.prompts.forEach((prompt, promptIndex) => {
    prompt.ideas.forEach((idea, ideaIndex) => {
      idea.sentences.forEach((sentence, sentenceIndex) => {
        const base = {
          prompt: prompt.prompt,
          promptIndex,
          ideaIndex,
          sentenceIndex,
          english: sentence.english,
          chinese: sentence.chinese,
        };
        if (sentence.kind === "scramble") {
          sentences.push({
            ...base,
            kind: "scramble",
            tiles: sentence.scrambled,
            words: correctWords(sentence.english),
            parts: [],
            answers: [],
          });
        } else {
          const parts = splitAtBlanks(sentence.english, sentence.blanks);
          sentences.push({ ...base, kind: "translate", tiles: [], words: [], parts, answers: answersOf(parts) });
        }
      });
    });
  });
  return sentences;
}

export interface PracticeMatch {
  /** Index of the pair in the worksheet: a strategy and its example share it. */
  id: number;
  strategy: string;
  example: string;
  speaker: string | null;
}

/** The strategies in their own order and the examples in the shuffled order. */
export function buildMatching(worksheet: Worksheet): {
  strategies: PracticeMatch[];
  examples: PracticeMatch[];
} {
  const { pairs, order } = worksheet.matching;
  const matches = pairs.map((pair, id) => ({
    id,
    strategy: englishStrategy(pair.strategy),
    example: pair.example,
    speaker: pair.speaker,
  }));
  const valid = order.length === matches.length && order.every((index) => matches[index]);
  const examples = valid
    ? order.map((index) => matches[index])
    : seededShuffle(matches, worksheet.createdAt);
  return { strategies: matches, examples };
}

export type BlankVerdict = "correct" | "almost" | "wrong" | "empty";

function normalize(word: string): string {
  return word
    .toLowerCase()
    .replace(/’/g, "'")
    .replace(/^[^a-z0-9]+|[^a-z0-9]+$/g, "");
}

function distance(a: string, b: string): number {
  const row = Array.from({ length: b.length + 1 }, (_, i) => i);
  for (let i = 1; i <= a.length; i++) {
    let diagonal = row[0];
    row[0] = i;
    for (let j = 1; j <= b.length; j++) {
      const above = row[j];
      row[j] = Math.min(row[j] + 1, row[j - 1] + 1, diagonal + (a[i - 1] === b[j - 1] ? 0 : 1));
      diagonal = above;
    }
  }
  return row[b.length];
}

/** One typed word against the word that belongs in the blank; "almost" is a one-letter slip. */
export function gradeBlank(answer: string, correct: string): BlankVerdict {
  const given = normalize(answer);
  const wanted = normalize(correct);
  if (!given) return "empty";
  if (given === wanted) return "correct";
  return wanted.length >= 4 && distance(given, wanted) === 1 ? "almost" : "wrong";
}

export interface OrderGrade {
  correct: boolean;
  /** Per position: whether the word there is the right one. */
  placed: boolean[];
}

/** The words of a sentence as the student ordered them, against the right order. */
export function gradeOrder(answer: string[], words: string[]): OrderGrade {
  const placed = answer.map((word, i) => i < words.length && normalize(word) === normalize(words[i]));
  return { correct: answer.length === words.length && placed.every(Boolean), placed };
}

/** Points for an item solved on `attempt` (1-based): full, then half, then nothing. */
export function attemptPoints(attempt: number): number {
  if (attempt <= 1) return POINTS_PER_ITEM;
  return attempt === 2 ? POINTS_PER_ITEM / 2 : 0;
}

/** Points of an item with several parts (blanks): each part's share, less the hints used. */
export function fillPoints(solvedAt: number[], hints: number): number {
  if (solvedAt.length === 0) return 0;
  const share = solvedAt.reduce((sum, attempt) => sum + attemptPoints(attempt), 0) / solvedAt.length;
  return share === 0 ? 0 : Math.max(1, Math.round(share - hints * HINT_PENALTY));
}

/** Points of a single-answer item (a scramble, a pair). */
export function itemPoints(attempt: number, hints: number): number {
  return fillPoints([attempt], hints);
}

export function starsFor(percent: number): 0 | 1 | 2 | 3 {
  if (percent >= 90) return 3;
  if (percent >= 70) return 2;
  if (percent >= 40) return 1;
  return 0;
}

export function percentOf(points: number, max: number): number {
  return max > 0 ? Math.round((Math.min(points, max) / max) * 100) : 0;
}

/** Bonus XP for a run of answers that were right the first time. */
export function streakBonus(streak: number): number {
  return streak >= 3 ? Math.min(streak - 2, 5) : 0;
}

const RANKS = [
  { xp: 0, title: "Rookie Speaker" },
  { xp: 60, title: "Chatty Challenger" },
  { xp: 150, title: "Discussion Pro" },
  { xp: 280, title: "Oral Exam Hero" },
  { xp: 450, title: "Fluent Strategist" },
  { xp: 650, title: "Silver Debater" },
  { xp: 900, title: "Golden Orator" },
  { xp: 1200, title: "Diamond Dialogue Master" },
];

/** The rank `xp` earns and the XP range it spans (`next` is null at the top). */
export function rankFor(xp: number): { title: string; from: number; next: number | null } {
  let index = 0;
  RANKS.forEach((rank, i) => {
    if (xp >= rank.xp) index = i;
  });
  return { title: RANKS[index].title, from: RANKS[index].xp, next: RANKS[index + 1]?.xp ?? null };
}

/** Free hint for a blank: its first letter and length. */
export function blankHint(answer: string): string {
  const word = answer.trim();
  return `Starts with “${word.charAt(0)}” and has ${word.length} letters.`;
}

/** Free hint for a scramble: the first words of the sentence, a few more each time. */
export function orderHint(words: string[], hintLevel: number): string {
  const count = Math.min(hintLevel, Math.max(words.length - 1, 1));
  return `The sentence starts with “${words.slice(0, count).join(" ")}”.`;
}

/**
 * Where each turn sits in the audio, estimated from the length of its text:
 * the audio is every turn spoken one after the other.
 */
export function estimateSegments(
  items: { text: string }[],
  duration: number
): { start: number; end: number }[] {
  const weights = items.map((item) => Math.max(item.text.length, 1));
  const total = weights.reduce((sum, weight) => sum + weight, 0);
  let elapsed = 0;
  return weights.map((weight) => {
    const start = (elapsed / total) * duration;
    elapsed += weight;
    return { start, end: (elapsed / total) * duration };
  });
}
