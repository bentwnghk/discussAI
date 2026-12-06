import { buildBlankTurns, buildSentences } from "@/lib/worksheet/practice";
import type {
  DialogueItem,
  PracticeItemState,
  PracticeRun,
  PracticeRuns,
  Worksheet,
  WorksheetExercise,
} from "@/types";

/** Bounds for a paused run's contents; a resume state is never large. */
const MAX_VALUES = 60;
const MAX_TEXT = 200;
const MAX_PAIRS = 20;
const MAX_NUMBER = 1_000_000;

const VERDICTS = new Set(["correct", "almost", "wrong", "empty"]);
const PAIR_STATUS = new Set(["open", "right", "revealed"]);

const isInt = (value: unknown, min: number, max: number): value is number =>
  typeof value === "number" && Number.isInteger(value) && value >= min && value <= max;

function stringArray(value: unknown): string[] | undefined {
  return (
    Array.isArray(value) &&
    value.length <= MAX_VALUES &&
    value.every((item) => typeof item === "string" && item.length <= MAX_TEXT)
  ) ? (value as string[]) : undefined;
}

function numberArray(value: unknown, min: number, max: number): number[] | undefined {
  return (
    Array.isArray(value) &&
    value.length <= MAX_VALUES &&
    value.every((item) => isInt(item, min, max))
  ) ? (value as number[]) : undefined;
}

function boolArray(value: unknown): boolean[] | undefined {
  return (
    Array.isArray(value) &&
    value.length <= MAX_VALUES &&
    value.every((item) => typeof item === "boolean")
  ) ? (value as boolean[]) : undefined;
}

function verdictArray(value: unknown): PracticeItemState["verdicts"] {
  return (
    Array.isArray(value) &&
    value.length <= MAX_VALUES &&
    value.every((item) => item === null || (typeof item === "string" && VERDICTS.has(item)))
  ) ? (value as PracticeItemState["verdicts"]) : undefined;
}

interface PairLike {
  attempts: number;
  hints: number;
  status: string;
  points: number;
}

const isPair = (item: unknown): item is PairLike =>
  typeof item === "object" &&
  item !== null &&
  isInt((item as PairLike).attempts, 0, 9) &&
  isInt((item as PairLike).hints, 0, 3) &&
  typeof (item as PairLike).status === "string" &&
  PAIR_STATUS.has((item as PairLike).status) &&
  isInt((item as PairLike).points, 0, MAX_NUMBER);

function pairsArray(value: unknown): PracticeItemState["pairs"] {
  if (!Array.isArray(value) || value.length > MAX_PAIRS) return undefined;
  return value.every(isPair) ? (value as PracticeItemState["pairs"]) : undefined;
}

/** One item's state with anything malformed dropped; null when nothing usable is there. */
export function sanitizeItem(raw: unknown): PracticeItemState | null {
  if (typeof raw !== "object" || raw === null || Array.isArray(raw)) return null;
  const item = raw as Record<string, unknown>;
  const clean: PracticeItemState = {};
  const values = stringArray(item.values);
  if (values) clean.values = values;
  const locked = boolArray(item.locked);
  if (locked) clean.locked = locked;
  const verdicts = verdictArray(item.verdicts);
  if (verdicts) clean.verdicts = verdicts;
  const solvedAt = numberArray(item.solvedAt, 0, 99);
  if (solvedAt) clean.solvedAt = solvedAt;
  if (isInt(item.attempt, 0, 9)) clean.attempt = item.attempt;
  if (isInt(item.hints, 0, 3)) clean.hints = item.hints;
  const order = numberArray(item.order, 0, 999);
  if (order) clean.order = order;
  const placedOk = boolArray(item.placedOk);
  if (placedOk) clean.placedOk = placedOk;
  const pairs = pairsArray(item.pairs);
  if (pairs) clean.pairs = pairs;
  if (isInt(item.picked, 0, MAX_PAIRS)) clean.picked = item.picked;
  if (
    typeof item.outcome === "object" &&
    item.outcome !== null &&
    isInt((item.outcome as Record<string, unknown>).points, 0, MAX_NUMBER) &&
    typeof (item.outcome as Record<string, unknown>).solved === "boolean"
  ) {
    clean.outcome = {
      points: (item.outcome as { points: number }).points,
      solved: (item.outcome as { solved: boolean }).solved,
    };
  }
  return Object.keys(clean).length > 0 ? clean : null;
}

/**
 * A paused run with every field checked and out-of-range positions dropped:
 * null when the snapshot would not resume sensibly (it is then discarded).
 */
export function sanitizeRun(raw: unknown, total: number): PracticeRun | null {
  if (typeof raw !== "object" || raw === null || Array.isArray(raw)) return null;
  const run = raw as Record<string, unknown>;
  if (!isInt(run.index, 0, Math.max(total - 1, 0))) return null;
  const item = run.item === null ? null : sanitizeItem(run.item);
  return {
    index: run.index,
    points: isInt(run.points, 0, MAX_NUMBER) ? run.points : 0,
    bonusXp: isInt(run.bonusXp, 0, MAX_NUMBER) ? run.bonusXp : 0,
    streak: isInt(run.streak, 0, 9999) ? run.streak : 0,
    bestStreak: isInt(run.bestStreak, 0, 9999) ? run.bestStreak : 0,
    item,
    // Stamped by whoever stores it; the client's copy is never trusted.
    savedAt: "",
  };
}

/** Whether an item snapshot holds anything worth resuming (not just a fresh item). */
export function itemHasProgress(item: PracticeItemState | null | undefined): boolean {
  if (!item) return false;
  if ((item.attempt ?? 0) > 0 || (item.hints ?? 0) > 0) return true;
  if (item.locked?.some(Boolean)) return true;
  if (item.values?.some((value) => value.trim() !== "")) return true;
  if ((item.order?.length ?? 0) > 0) return true;
  if (item.outcome) return true;
  if (item.pairs?.some((pair) => pair.status !== "open" || pair.attempts > 0 || pair.hints > 0)) {
    return true;
  }
  return false;
}

/** Whether a run is worth showing as "Resume" (a fresh run has nothing to go back to). */
export function runHasProgress(run: PracticeRun | null | undefined): boolean {
  return (
    !!run &&
    (run.points > 0 || run.bonusXp > 0 || run.index > 0 || itemHasProgress(run.item))
  );
}

/** How many items an exercise's run has, so a snapshot's position can be checked. */
export function runTotal(
  exercise: WorksheetExercise,
  items: DialogueItem[],
  worksheet: Worksheet
): number {
  if (exercise === "blanks") return buildBlankTurns(items, worksheet).length;
  if (exercise === "scramble") return buildSentences(worksheet).length;
  return worksheet.matching.pairs.length;
}

/** XP already banked in paused runs: it seeds the rank bar until the run finishes. */
export function savedRunsXp(runs: PracticeRuns | undefined): number {
  return Object.values(runs ?? {}).reduce((sum, run) => sum + (run ? run.points + run.bonusXp : 0), 0);
}

/** The best streak any paused run was on, so a resumed run continues it. */
export function savedRunsStreak(runs: PracticeRuns | undefined): number {
  return Object.values(runs ?? {}).reduce((best, run) => Math.max(best, run?.streak ?? 0), 0);
}
