"use client";

import { useCallback, useState } from "react";
import { EXERCISE_LABELS } from "@/lib/worksheet/practice";
import { formatCsvDate, type ScoreRow, type StudentStats } from "@/lib/worksheet/report-stats";
import { LEVEL_LABEL } from "@/components/admin/practice-ui";
import type { CsvCell } from "@/components/admin/practice-export";

/** How much room a table row takes. */
export type Density = "comfortable" | "compact";

export type StudentColumn =
  | "rank"
  | "student"
  | "blanks"
  | "scramble"
  | "matching"
  | "average"
  | "scores"
  | "xp"
  | "lastPlayedAt"
  | "inProgress"
  | "credits";

export type ScoreColumn =
  | "student"
  | "title"
  | "level"
  | "exercise"
  | "percent"
  | "points"
  | "playedAt"
  | "xp";

/**
 * How the admin has asked to see the report. Each chart swaps between two
 * views; the tables choose their columns and their density.
 */
export interface PracticeOptions {
  density: Density;
  /** `rings`: one ring per exercise; `bars`: grouped by session version. */
  exerciseChart: "rings" | "bars";
  /** `bars`: one bar per exercise; `donut`: every score at once. */
  bandChart: "bars" | "donut";
  /** `count`: how many scores were recorded; `average`: how good they were. */
  activityChart: "count" | "average";
  /** `bands`: ten-point ranges; `stars`: 0 to 3 stars. */
  distribution: "bands" | "stars";
  studentColumns: StudentColumn[];
  scoreColumns: ScoreColumn[];
}

export const DEFAULT_PRACTICE_OPTIONS: PracticeOptions = {
  density: "comfortable",
  exerciseChart: "rings",
  bandChart: "bars",
  activityChart: "count",
  distribution: "bands",
  studentColumns: [
    "rank",
    "student",
    "blanks",
    "scramble",
    "matching",
    "average",
    "xp",
    "lastPlayedAt",
  ],
  scoreColumns: ["student", "title", "level", "exercise", "percent", "playedAt"],
};

/** A table column: its heading, what CSV writes for it, and whether it can be hidden. */
export interface ColumnDef<T, K extends string> {
  id: K;
  label: string;
  /** Always shown: the table makes no sense without it. */
  required?: boolean;
  /** The CSV headings when the column writes more than one cell. */
  csvLabels?: string[];
  value: (row: T, index: number) => CsvCell | readonly CsvCell[];
}

const name = (who: { userName: string | null; email: string | null }): string =>
  who.userName || who.email || "Unknown";

/** The Students table's columns, in order; `#` is the row's place in the sort. */
export const STUDENT_COLUMNS: readonly ColumnDef<StudentStats, StudentColumn>[] = [
  { id: "rank", label: "#", required: true, value: (_student, index) => index + 1 },
  {
    id: "student",
    label: "Student",
    required: true,
    csvLabels: ["Name", "Email"],
    value: (student) => [name(student), student.email ?? ""],
  },
  { id: "blanks", label: "Listen & Fill", value: (student) => student.byExercise.blanks },
  {
    id: "scramble",
    label: "Sentence Builder",
    value: (student) => student.byExercise.scramble,
  },
  {
    id: "matching",
    label: "Strategy Match",
    value: (student) => student.byExercise.matching,
  },
  { id: "average", label: "Average", value: (student) => student.average },
  { id: "scores", label: "Scores", value: (student) => student.scores },
  { id: "xp", label: "XP", value: (student) => student.xp },
  {
    id: "lastPlayedAt",
    label: "Last practised",
    // A spreadsheet reads this as a date.
    value: (student) => (student.lastPlayedAt ? formatCsvDate(student.lastPlayedAt) : ""),
  },
  { id: "inProgress", label: "In progress", value: (student) => student.inProgress },
  { id: "credits", label: "Tutor credits", value: (student) => student.tutorCredits },
];

/** The Scores table's columns, in order. */
export const SCORE_COLUMNS: readonly ColumnDef<ScoreRow, ScoreColumn>[] = [
  {
    id: "student",
    label: "Student",
    required: true,
    csvLabels: ["Name", "Email"],
    value: (row) => [name(row), row.email ?? ""],
  },
  { id: "title", label: "Session", required: true, value: (row) => row.title },
  { id: "level", label: "Version", value: (row) => LEVEL_LABEL[row.level] },
  { id: "exercise", label: "Exercise", value: (row) => EXERCISE_LABELS[row.exercise] },
  { id: "percent", label: "Score", required: true, value: (row) => row.percent },
  { id: "points", label: "Points", value: (row) => `${row.points} / ${row.max}` },
  { id: "playedAt", label: "Played", value: (row) => formatCsvDate(row.playedAt) },
  { id: "xp", label: "Worksheet XP", value: (row) => row.worksheet.xp },
];

const STORAGE_KEY = "discussai:adminPracticeOptions";

const isOneOf = <T extends string>(value: unknown, allowed: readonly T[]): value is T =>
  typeof value === "string" && allowed.includes(value as T);

/** The chosen columns in the table's order, with any that cannot be hidden back in. */
function readColumns<K extends string>(
  value: unknown,
  columns: readonly { id: K; required?: boolean }[]
): K[] {
  const chosen = new Set<unknown>(Array.isArray(value) ? value : []);
  return columns
    .map((column) => column.id)
    .filter((id) => chosen.has(id) || columns.find((column) => column.id === id)?.required);
}

/** What stored settings still make sense; anything else falls back to its default. */
export function readPracticeOptions(raw: string | null): PracticeOptions {
  const defaults = DEFAULT_PRACTICE_OPTIONS;
  let stored: unknown = null;
  try {
    stored = raw ? JSON.parse(raw) : null;
  } catch {
    // Not JSON: the defaults are used.
  }
  if (typeof stored !== "object" || stored === null) return defaults;
  const saved = stored as Record<string, unknown>;
  return {
    density: isOneOf(saved.density, ["comfortable", "compact"] as const)
      ? saved.density
      : defaults.density,
    exerciseChart: isOneOf(saved.exerciseChart, ["rings", "bars"] as const)
      ? saved.exerciseChart
      : defaults.exerciseChart,
    bandChart: isOneOf(saved.bandChart, ["bars", "donut"] as const)
      ? saved.bandChart
      : defaults.bandChart,
    activityChart: isOneOf(saved.activityChart, ["count", "average"] as const)
      ? saved.activityChart
      : defaults.activityChart,
    distribution: isOneOf(saved.distribution, ["bands", "stars"] as const)
      ? saved.distribution
      : defaults.distribution,
    studentColumns: readColumns(saved.studentColumns, STUDENT_COLUMNS),
    scoreColumns: readColumns(saved.scoreColumns, SCORE_COLUMNS),
  };
}

/**
 * The admin's choices for the report, remembered by the browser between
 * visits. Each change is saved as it is made.
 */
export function usePracticeOptions(): [
  PracticeOptions,
  (patch: Partial<PracticeOptions>) => void,
  () => void,
] {
  const [options, setOptions] = useState<PracticeOptions>(() =>
    typeof window === "undefined"
      ? DEFAULT_PRACTICE_OPTIONS
      : readPracticeOptions(window.localStorage.getItem(STORAGE_KEY))
  );

  const save = useCallback((next: PracticeOptions) => {
    setOptions(next);
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
    } catch {
      // A full or blocked storage only means the choices last this visit.
    }
  }, []);

  const update = useCallback(
    (patch: Partial<PracticeOptions>) => save({ ...options, ...patch }),
    [options, save]
  );
  const reset = useCallback(() => save(DEFAULT_PRACTICE_OPTIONS), [save]);

  return [options, update, reset];
}
