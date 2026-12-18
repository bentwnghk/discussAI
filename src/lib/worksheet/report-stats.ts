import { rankFor, starsFor } from "@/lib/worksheet/practice";
import { REPORT_EXERCISES, REPORT_LEVELS } from "@/lib/worksheet/report";
import type {
  ContentLevel,
  PracticeReportWorksheet,
  WorksheetExercise,
} from "@/types";

/* Time ---------------------------------------------------------------------- */

// Days are counted in Hong Kong time: where the students are, whatever clock
// the server or the admin's browser is on.
const TIME_ZONE = "Asia/Hong_Kong";
const DAY_MS = 24 * 60 * 60 * 1000;

const dayFormatter = new Intl.DateTimeFormat("en-GB", {
  timeZone: TIME_ZONE,
  year: "numeric",
  month: "2-digit",
  day: "2-digit",
});
const dateTimeFormatter = new Intl.DateTimeFormat("en-HK", {
  timeZone: TIME_ZONE,
  year: "numeric",
  month: "short",
  day: "numeric",
  hour: "2-digit",
  minute: "2-digit",
});
const timeFormatter = new Intl.DateTimeFormat("en-HK", {
  timeZone: TIME_ZONE,
  hour: "2-digit",
  minute: "2-digit",
});
// Calendar days stand in as UTC midnights below, so these format in UTC.
const utcDay = new Intl.DateTimeFormat("en-GB", { timeZone: "UTC", day: "numeric", month: "short" });
const utcFullDay = new Intl.DateTimeFormat("en-GB", {
  timeZone: "UTC",
  weekday: "short",
  day: "numeric",
  month: "short",
  year: "numeric",
});
// For the range labels: `6 Dec 2026` without the weekday, asked for directly
// because stripping it off `utcFullDay` relies on the comma Safari leaves out.
const utcDayLabel = new Intl.DateTimeFormat("en-GB", {
  timeZone: "UTC",
  day: "numeric",
  month: "short",
  year: "numeric",
});
const utcMonth = new Intl.DateTimeFormat("en-GB", { timeZone: "UTC", month: "short", year: "numeric" });

/** The Hong Kong calendar day of an instant, as `YYYY-MM-DD`; "" when it is not a date. */
export function hktDay(iso: string): string {
  const time = Date.parse(iso);
  if (Number.isNaN(time)) return "";
  const parts: Record<string, string> = {};
  for (const part of dayFormatter.formatToParts(time)) parts[part.type] = part.value;
  return `${parts.year}-${parts.month}-${parts.day}`;
}

/** `6 Dec 2026, 04:05 pm` in Hong Kong time, as the other admin tabs show dates. */
export function formatHkt(iso: string): string {
  const time = Date.parse(iso);
  return Number.isNaN(time) ? "—" : dateTimeFormatter.format(time);
}

/** `04:05 pm` in Hong Kong time; "" when it is not a date. */
export function formatHktTime(iso: string): string {
  const time = Date.parse(iso);
  return Number.isNaN(time) ? "" : timeFormatter.format(time);
}

const dayLabelFormatter = new Intl.DateTimeFormat("en-GB", {
  timeZone: TIME_ZONE,
  day: "numeric",
  month: "short",
  year: "numeric",
});

/**
 * `6 Dec 2026` in Hong Kong time, without the time of day; "—" when it is not
 * a date. Formatted directly: cutting the time off `formatHkt` relies on the
 * browser gluing date and time with a comma, which Safari does not do.
 */
export function formatHktDay(iso: string): string {
  const time = Date.parse(iso);
  return Number.isNaN(time) ? "—" : dayLabelFormatter.format(time);
}

const csvDateFormatter = new Intl.DateTimeFormat("en-GB", {
  timeZone: TIME_ZONE,
  year: "numeric",
  month: "2-digit",
  day: "2-digit",
  hour: "2-digit",
  minute: "2-digit",
  hourCycle: "h23",
});

/** `2026-12-06 16:05` in Hong Kong time, which a spreadsheet reads as a date; "" when it is not one. */
export function formatCsvDate(iso: string): string {
  const time = Date.parse(iso);
  if (Number.isNaN(time)) return "";
  const parts: Record<string, string> = {};
  for (const part of csvDateFormatter.formatToParts(time)) parts[part.type] = part.value;
  return `${parts.year}-${parts.month}-${parts.day} ${parts.hour}:${parts.minute}`;
}

/** `YYYY-MM-DD` as UTC midnight: a stand-in for the calendar day, for day arithmetic only. */
function dayStartUtc(day: string): number {
  const [year, month, date] = day.split("-").map(Number);
  return Date.UTC(year, month - 1, date);
}

const utcToDay = (time: number): string => new Date(time).toISOString().slice(0, 10);

/** The day `days` after `day`; negative goes back. */
export function shiftDay(day: string, days: number): string {
  return utcToDay(dayStartUtc(day) + days * DAY_MS);
}

/** A `YYYY-MM-DD` day as `6 Dec 2026`; anything else is shown as it is. */
function formatDay(day: string): string {
  const time = Date.parse(`${day}T00:00:00Z`);
  return Number.isNaN(time) ? day : utcDayLabel.format(time);
}

/* Scores -------------------------------------------------------------------- */

/** One recorded best score, with the student and the worksheet it belongs to. */
export interface ScoreRow {
  sessionId: string;
  title: string;
  userId: string;
  userName: string | null;
  email: string | null;
  level: ContentLevel;
  exercise: WorksheetExercise;
  percent: number;
  stars: 0 | 1 | 2 | 3;
  points: number;
  max: number;
  playedAt: string;
  /** The Hong Kong day of `playedAt`. */
  day: string;
  /** The worksheet this is the best score of (its XP, paused runs, and so on). */
  worksheet: PracticeReportWorksheet;
}

/** Every best score of the given worksheets. */
export function scoreRows(worksheets: PracticeReportWorksheet[]): ScoreRow[] {
  const rows: ScoreRow[] = [];
  for (const worksheet of worksheets) {
    for (const exercise of REPORT_EXERCISES) {
      const score = worksheet.scores[exercise];
      if (!score) continue;
      rows.push({
        sessionId: worksheet.sessionId,
        title: worksheet.title,
        userId: worksheet.userId,
        userName: worksheet.userName,
        email: worksheet.email,
        level: worksheet.level,
        exercise,
        percent: score.percent,
        stars: score.stars ?? starsFor(score.percent),
        points: score.points,
        max: score.max,
        playedAt: score.playedAt,
        day: hktDay(score.playedAt),
        worksheet,
      });
    }
  }
  return rows;
}

/**
 * When a worksheet was last touched: a score recorded on it, a run saved, or
 * the day it was made. The latest of those as an ISO date; null without any.
 */
export function lastActivity(worksheet: PracticeReportWorksheet): string | null {
  const times = [
    worksheet.createdAt,
    ...Object.values(worksheet.scores).map((score) => score.playedAt),
    ...worksheet.paused.map((paused) => paused.savedAt ?? ""),
  ].filter((iso) => !Number.isNaN(Date.parse(iso)));
  if (times.length === 0) return null;
  return times.reduce((latest, iso) => (Date.parse(iso) > Date.parse(latest) ? iso : latest));
}

/* Filters ------------------------------------------------------------------- */

export type RangePreset = "all" | "7d" | "30d" | "90d" | "month" | "custom";

/** Which kind of user's worksheets are shown. */
export type ReportAudience = "all" | "students" | "teachers";

export interface PracticeFilters {
  /** Words that the student's name or email, or the session title, have to contain. */
  search: string;
  /** The session versions shown; none means all. */
  levels: ContentLevel[];
  /** The exercises shown; none means all. */
  exercises: WorksheetExercise[];
  range: RangePreset;
  /** The custom period, as `YYYY-MM-DD` days. */
  from: string;
  to: string;
  /** Only this class's members; "" means every class. */
  classId: string;
  /** Whose worksheets: both kinds, or one. */
  audience: ReportAudience;
}

export const DEFAULT_FILTERS: PracticeFilters = {
  search: "",
  levels: [],
  exercises: [],
  range: "all",
  from: "",
  to: "",
  classId: "",
  audience: "all",
};

export const RANGE_OPTIONS: { value: RangePreset; label: string }[] = [
  { value: "all", label: "All time" },
  { value: "7d", label: "Last 7 days" },
  { value: "30d", label: "Last 30 days" },
  { value: "90d", label: "Last 90 days" },
  { value: "month", label: "This month" },
  { value: "custom", label: "Custom…" },
];

const DAY_PATTERN = /^\d{4}-\d{2}-\d{2}$/;

/** The first and last day (inclusive) of the chosen period, or null for all time. */
export function rangeDays(
  filters: PracticeFilters,
  now = Date.now()
): { from: string; to: string } | null {
  const today = hktDay(new Date(now).toISOString());
  switch (filters.range) {
    case "all":
      return null;
    case "7d":
      return { from: shiftDay(today, -6), to: today };
    case "30d":
      return { from: shiftDay(today, -29), to: today };
    case "90d":
      return { from: shiftDay(today, -89), to: today };
    case "month":
      return { from: `${today.slice(0, 7)}-01`, to: today };
    case "custom": {
      const hasFrom = DAY_PATTERN.test(filters.from);
      const hasTo = DAY_PATTERN.test(filters.to);
      if (!hasFrom && !hasTo) return null;
      const from = hasFrom ? filters.from : "0000-01-01";
      const to = hasTo ? filters.to : "9999-12-31";
      return from <= to ? { from, to } : { from: to, to: from };
    }
  }
}

/** The name of the period shown, for captions; null for all time. */
export function rangeLabel(filters: PracticeFilters): string | null {
  if (filters.range !== "custom") {
    return filters.range === "all"
      ? null
      : (RANGE_OPTIONS.find((option) => option.value === filters.range)?.label ?? null);
  }
  if (!filters.from && !filters.to) return null;
  if (!filters.from) return `Until ${formatDay(filters.to)}`;
  if (!filters.to) return `Since ${formatDay(filters.from)}`;
  return `${formatDay(filters.from)} – ${formatDay(filters.to)}`;
}

const inRange = (day: string, range: { from: string; to: string } | null): boolean =>
  range === null || (day !== "" && day >= range.from && day <= range.to);

const terms = (search: string): string[] => search.toLowerCase().split(/\s+/).filter(Boolean);

/**
 * The worksheets whose owner passes the class and audience filters. Run before
 * `filterWorksheets`, which narrows by the worksheet itself: who owns a
 * worksheet is looked up in `users`, so the caller passes the report's users.
 */
export function filterWorksheetsByOwner(
  worksheets: PracticeReportWorksheet[],
  filters: PracticeFilters,
  users: readonly { id: string; role: string; classes: { id: string }[] }[]
): PracticeReportWorksheet[] {
  if (filters.classId === "" && filters.audience === "all") return worksheets;
  const byUser = new Map(users.map((user) => [user.id, user]));
  return worksheets.filter((worksheet) => {
    const user = byUser.get(worksheet.userId);
    if (!user) return false;
    if (filters.audience !== "all" && user.role !== (filters.audience === "students" ? "student" : "teacher")) {
      return false;
    }
    if (filters.classId !== "" && !user.classes.some((c) => c.id === filters.classId)) {
      return false;
    }
    return true;
  });
}

/**
 * The worksheets the filters select. The search and the version filter apply
 * here; of the exercise filter only the paused runs take notice, because XP
 * and tutor credits belong to the whole worksheet, not to one exercise.
 */
export function filterWorksheets(
  worksheets: PracticeReportWorksheet[],
  filters: PracticeFilters
): PracticeReportWorksheet[] {
  const words = terms(filters.search);
  return worksheets.filter(
    (worksheet) =>
      (filters.levels.length === 0 || filters.levels.includes(worksheet.level)) &&
      words.every((word) =>
        `${worksheet.userName ?? ""} ${worksheet.email ?? ""} ${worksheet.title}`
          .toLowerCase()
          .includes(word)
      )
  );
}

/** The best scores the filters select, by the day each was recorded. */
export function scoreRowsIn(
  worksheets: PracticeReportWorksheet[],
  filters: PracticeFilters,
  now = Date.now()
): ScoreRow[] {
  const range = rangeDays(filters, now);
  return scoreRows(filterWorksheets(worksheets, filters)).filter(
    (row) =>
      (filters.exercises.length === 0 || filters.exercises.includes(row.exercise)) &&
      inRange(row.day, range)
  );
}

/** The exercises left part-way on these worksheets, counting only the chosen ones. */
export function inProgressCount(
  worksheets: PracticeReportWorksheet[],
  exercises: readonly WorksheetExercise[]
): number {
  return worksheets.reduce(
    (count, worksheet) =>
      count +
      worksheet.paused.filter(
        (paused) => exercises.length === 0 || exercises.includes(paused.exercise)
      ).length,
    0
  );
}

/** How many filter groups are narrowing the report. */
export function activeFilterCount(filters: PracticeFilters): number {
  return (
    (terms(filters.search).length > 0 ? 1 : 0) +
    (filters.levels.length > 0 ? 1 : 0) +
    (filters.exercises.length > 0 ? 1 : 0) +
    (filters.range !== "all" ? 1 : 0) +
    (filters.classId !== "" ? 1 : 0) +
    (filters.audience !== "all" ? 1 : 0)
  );
}

/**
 * A chip group's next selection: one more value, or one fewer, always in the
 * group's own order. Nothing chosen and everything chosen both mean all of them.
 */
export function toggleSelection<T>(
  selected: readonly T[],
  all: readonly T[],
  item: T
): T[] {
  const keep = selected.includes(item)
    ? (value: T) => selected.includes(value) && value !== item
    : (value: T) => selected.includes(value) || value === item;
  const next = all.filter(keep);
  return next.length === 0 || next.length === all.length ? [] : next;
}

/* Summary ------------------------------------------------------------------- */

export interface PracticeSummary {
  /** Students with at least one best score in view. */
  students: number;
  /** Students with a worksheet in view but no score in view. */
  notStarted: number;
  scores: number;
  /** Worksheets in view, practised or not. */
  worksheets: number;
  /** Mean of the best scores in view, as a whole percentage; null without any. */
  average: number | null;
  /** Scores in view of 90% or more. */
  excellent: number;
  /** `excellent` as a share of the scores in view; null without any. */
  excellentRate: number | null;
  /** XP earned on the worksheets in view. */
  xp: number;
  /** Exercises left part-way on the worksheets in view. */
  inProgress: number;
}

const mean = (values: number[]): number | null =>
  values.length === 0
    ? null
    : Math.round(values.reduce((sum, value) => sum + value, 0) / values.length);

/** The headline numbers of a report, from the worksheets and scores in view. */
export function summarize(
  worksheets: PracticeReportWorksheet[],
  rows: ScoreRow[]
): PracticeSummary {
  const practising = new Set(rows.map((row) => row.userId));
  const withWorksheet = new Set(worksheets.map((worksheet) => worksheet.userId));
  const excellent = rows.filter((row) => row.percent >= 90).length;
  return {
    students: practising.size,
    notStarted: [...withWorksheet].filter((userId) => !practising.has(userId)).length,
    scores: rows.length,
    worksheets: worksheets.length,
    average: mean(rows.map((row) => row.percent)),
    excellent,
    excellentRate: rows.length === 0 ? null : Math.round((excellent / rows.length) * 100),
    xp: worksheets.reduce((sum, worksheet) => sum + worksheet.xp, 0),
    inProgress: inProgressCount(worksheets, []),
  };
}

/* Bands --------------------------------------------------------------------- */

// The four bands are the star ratings of the games (src/lib/worksheet/practice.ts).
export type Band = "needs" | "developing" | "good" | "excellent";

export interface BandDefinition {
  id: Band;
  label: string;
  range: string;
  stars: 0 | 1 | 2 | 3;
}

export const BANDS: BandDefinition[] = [
  { id: "needs", label: "Needs work", range: "below 40%", stars: 0 },
  { id: "developing", label: "Developing", range: "40–69%", stars: 1 },
  { id: "good", label: "Good", range: "70–89%", stars: 2 },
  { id: "excellent", label: "Excellent", range: "90–100%", stars: 3 },
];

/** The band a score falls in. */
export function bandOf(percent: number): Band {
  return BANDS[starsFor(percent)].id;
}

export interface BandShare {
  band: Band;
  count: number;
  /** The band's share of the scores it is counted among, as a whole percentage. */
  percent: number;
}

/** How many scores fall in each band, overall and per exercise. */
export function bandBreakdown(rows: ScoreRow[]): {
  overall: BandShare[];
  byExercise: { exercise: WorksheetExercise; total: number; bands: BandShare[] }[];
} {
  const shares = (group: ScoreRow[]): BandShare[] =>
    BANDS.map((band) => {
      const count = group.filter((row) => bandOf(row.percent) === band.id).length;
      return {
        band: band.id,
        count,
        percent: group.length === 0 ? 0 : Math.round((count / group.length) * 100),
      };
    });
  return {
    overall: shares(rows),
    byExercise: REPORT_EXERCISES.map((exercise) => {
      const group = rows.filter((row) => row.exercise === exercise);
      return { exercise, total: group.length, bands: shares(group) };
    }),
  };
}

export interface DistributionBar {
  key: string;
  label: string;
  band: Band;
  count: number;
}

/** How many scores fall in each ten-point range, or in each star rating. */
export function scoreDistribution(
  rows: ScoreRow[],
  mode: "bands" | "stars"
): DistributionBar[] {
  if (mode === "stars") {
    return BANDS.map((band) => ({
      key: band.id,
      label: `${band.stars} ★`,
      band: band.id,
      count: rows.filter((row) => row.stars === band.stars).length,
    }));
  }
  // Ten ranges of ten points, then the perfect scores on their own.
  return Array.from({ length: 11 }, (_, index) => {
    const from = index * 10;
    return {
      key: String(from),
      label: index === 10 ? "100" : `${from}–${from + 9}`,
      band: bandOf(from),
      count: rows.filter((row) => Math.min(Math.floor(row.percent / 10), 10) === index)
        .length,
    };
  });
}

/* Averages ------------------------------------------------------------------ */

export interface ExerciseAverage {
  exercise: WorksheetExercise;
  /** Mean best score, as a whole percentage; null where it has not been played. */
  average: number | null;
  count: number;
}

/** The mean best score of each exercise. */
export function averageByExercise(rows: ScoreRow[]): ExerciseAverage[] {
  return REPORT_EXERCISES.map((exercise) => {
    const group = rows.filter((row) => row.exercise === exercise);
    return { exercise, average: mean(group.map((row) => row.percent)), count: group.length };
  });
}

export interface ExerciseByLevel {
  exercise: WorksheetExercise;
  simpler: number | null;
  original: number | null;
  advanced: number | null;
}

/** The mean best score of each exercise, per session version. */
export function averageByLevel(rows: ScoreRow[]): ExerciseByLevel[] {
  return REPORT_EXERCISES.map((exercise) => {
    const result: ExerciseByLevel = { exercise, simpler: null, original: null, advanced: null };
    for (const level of REPORT_LEVELS) {
      const group = rows.filter((row) => row.exercise === exercise && row.level === level);
      result[level] = mean(group.map((row) => row.percent));
    }
    return result;
  });
}

/* Activity ------------------------------------------------------------------ */

export type Granularity = "day" | "week" | "month";

export interface ActivityPoint {
  key: string;
  /** Short label for the axis, such as `6 Dec`. */
  label: string;
  /** The whole period, for tooltips. */
  title: string;
  count: number;
  blanks: number;
  scramble: number;
  matching: number;
  /** Mean score of the period; null when none was recorded. */
  average: number | null;
}

/** More points than this would be unreadable, so coarser ones are chosen. */
export const MAX_ACTIVITY_POINTS = 120;

export const GRANULARITIES: { value: Granularity; label: string }[] = [
  { value: "day", label: "Day" },
  { value: "week", label: "Week" },
  { value: "month", label: "Month" },
];

/** The granularities that keep a span of `span` days within `MAX_ACTIVITY_POINTS` points. */
export function granularitiesFor(span: number): Granularity[] {
  const options: Granularity[] = [];
  if (span <= MAX_ACTIVITY_POINTS) options.push("day");
  if (span <= MAX_ACTIVITY_POINTS * 7) options.push("week");
  options.push("month");
  return options;
}

/** The finest granularity that reads well over `span` days. */
export function defaultGranularity(span: number): Granularity {
  return span <= 45 ? "day" : span <= MAX_ACTIVITY_POINTS * 7 ? "week" : "month";
}

/** From the first recorded day to the last, inclusive; 0 without any score. */
export function spanDays(rows: ScoreRow[]): number {
  const days = rows.map((row) => row.day).filter((day) => day !== "").sort();
  if (days.length === 0) return 0;
  const first = days[0];
  const last = days[days.length - 1];
  return Math.round((dayStartUtc(last) - dayStartUtc(first)) / DAY_MS) + 1;
}

/** The bucket a day belongs to; weeks start on Monday. */
function bucketOf(day: string, granularity: Granularity): string {
  if (granularity === "day") return day;
  const start = dayStartUtc(day);
  if (granularity === "week") {
    const monday = ((new Date(start).getUTCDay() + 6) % 7) * DAY_MS;
    return utcToDay(start - monday);
  }
  return day.slice(0, 7);
}

function nextBucket(bucket: string, granularity: Granularity): string {
  if (granularity === "day") return shiftDay(bucket, 1);
  if (granularity === "week") return shiftDay(bucket, 7);
  const [year, month] = bucket.split("-").map(Number);
  return month === 12
    ? `${year + 1}-01`
    : `${year}-${String(month + 1).padStart(2, "0")}`;
}

/** One point per period from the first score to the last, gaps included. */
export function activitySeries(
  rows: ScoreRow[],
  granularity: Granularity
): ActivityPoint[] {
  const days = rows.map((row) => row.day).filter((day) => day !== "").sort();
  if (days.length === 0) return [];

  // A date far in the past or future would ask for thousands of points.
  const first = bucketOf(days[0], granularity);
  const last = bucketOf(days[days.length - 1], granularity);

  const points = new Map<string, ActivityPoint & { sum: number }>();
  for (let bucket = first; bucket <= last; bucket = nextBucket(bucket, granularity)) {
    const date = new Date(granularity === "month" ? `${bucket}-01T00:00:00Z` : `${bucket}T00:00:00Z`);
    points.set(bucket, {
      key: bucket,
      label: (granularity === "month" ? utcMonth : utcDay).format(date),
      title: (granularity === "month" ? utcMonth : utcFullDay).format(date),
      count: 0,
      blanks: 0,
      scramble: 0,
      matching: 0,
      average: null,
      sum: 0,
    });
    if (points.size > MAX_ACTIVITY_POINTS) return [];
  }

  for (const row of rows) {
    const point = points.get(bucketOf(row.day, granularity));
    if (!point) continue;
    point.count += 1;
    point[row.exercise] += 1;
    point.sum += row.percent;
  }
  return [...points.values()].map(({ sum, ...point }) => ({
    ...point,
    average: point.count === 0 ? null : Math.round(sum / point.count),
  }));
}

/* Students ------------------------------------------------------------------ */

/** What puts one student ahead of another. */
export type RankMetric = "average" | "xp" | "scores";

export interface StudentStats {
  userId: string;
  userName: string | null;
  email: string | null;
  /** Best scores in view. */
  scores: number;
  /** Their mean, as a whole percentage. */
  average: number | null;
  /** Mean best score of each exercise; null where it has not been played. */
  byExercise: Record<WorksheetExercise, number | null>;
  /** XP earned on the worksheets in view. */
  xp: number;
  /** The highest rank earned on any one worksheet in view. */
  bestRank: string | null;
  /** When the latest of these scores was recorded. */
  lastPlayedAt: string | null;
  /** Exercises left part-way on the worksheets in view. */
  inProgress: number;
  /** Credits the practice tutor cost on the sessions in view. */
  tutorCredits: number;
}

/** One line per student with a score in view, best first by `metric`. */
export function rankStudents(
  rows: ScoreRow[],
  worksheets: PracticeReportWorksheet[],
  metric: RankMetric
): StudentStats[] {
  const students = new Map<string, StudentStats>();
  const percents = new Map<string, number[]>();
  const byExercise = new Map<string, Record<WorksheetExercise, number[]>>();
  const bestXp = new Map<string, number>();

  for (const row of rows) {
    if (!students.has(row.userId)) {
      students.set(row.userId, {
        userId: row.userId,
        userName: row.userName,
        email: row.email,
        scores: 0,
        average: null,
        byExercise: { blanks: null, scramble: null, matching: null },
        xp: 0,
        bestRank: null,
        lastPlayedAt: null,
        inProgress: 0,
        tutorCredits: 0,
      });
      percents.set(row.userId, []);
      byExercise.set(row.userId, { blanks: [], scramble: [], matching: [] });
      bestXp.set(row.userId, -1);
    }
    const stats = students.get(row.userId)!;
    stats.scores += 1;
    percents.get(row.userId)!.push(row.percent);
    byExercise.get(row.userId)![row.exercise].push(row.percent);
    if (stats.lastPlayedAt === null || Date.parse(row.playedAt) > Date.parse(stats.lastPlayedAt)) {
      stats.lastPlayedAt = row.playedAt;
    }
  }

  // XP, paused runs and tutor credits are facts of a whole worksheet or
  // session, so they follow the search and version filters but not the rest.
  const credited = new Set<string>();
  for (const worksheet of worksheets) {
    const stats = students.get(worksheet.userId);
    if (!stats) continue;
    stats.xp += worksheet.xp;
    stats.inProgress += worksheet.paused.length;
    bestXp.set(worksheet.userId, Math.max(bestXp.get(worksheet.userId)!, worksheet.xp));
    if (!credited.has(worksheet.sessionId)) {
      credited.add(worksheet.sessionId);
      stats.tutorCredits += worksheet.practiceCreditsUsed;
    }
  }

  for (const [userId, stats] of students) {
    stats.average = mean(percents.get(userId)!);
    for (const exercise of REPORT_EXERCISES) {
      stats.byExercise[exercise] = mean(byExercise.get(userId)![exercise]);
    }
    const xp = bestXp.get(userId)!;
    stats.bestRank = xp < 0 ? null : rankFor(xp).title;
  }

  return sortStudents([...students.values()], { key: metric, desc: true });
}

/* Sorting ------------------------------------------------------------------- */

export type StudentSortKey =
  | RankMetric
  | "name"
  | WorksheetExercise
  | "lastPlayedAt"
  | "inProgress"
  | "credits";

export type ScoreSortKey =
  | "userName"
  | "title"
  | "level"
  | "exercise"
  | "percent"
  | "points"
  | "playedAt"
  | "xp";

export interface SortState<K extends string> {
  key: K;
  desc: boolean;
}

type SortValue = number | string | null;

/** The value of an item for each key; null or "" means unknown. */
type SortValueOf<T, K extends string> = (item: T, key: K) => SortValue;

interface Named {
  userName: string | null;
  email: string | null;
}

const byName = (a: Named, b: Named): number =>
  (a.userName ?? a.email ?? "").localeCompare(b.userName ?? b.email ?? "");

/** In the order of `sort`; an unknown value goes last, whichever way it is sorted. */
function sortedBy<T, K extends string>(
  list: T[],
  sort: SortState<K>,
  value: SortValueOf<T, K>,
  tieBreak: (a: T, b: T) => number
): T[] {
  const known = (item: T): SortValue => {
    const raw = value(item, sort.key);
    return raw === "" ? null : raw;
  };
  return [...list].sort((a, b) => {
    const left = known(a);
    const right = known(b);
    if (left === null && right === null) return tieBreak(a, b);
    if (left === null) return 1;
    if (right === null) return -1;
    const compared =
      typeof left === "string" && typeof right === "string"
        ? left.localeCompare(right)
        : (left as number) - (right as number);
    return compared === 0 ? tieBreak(a, b) : sort.desc ? -compared : compared;
  });
}

const studentValue: SortValueOf<StudentStats, StudentSortKey> = (student, key) => {
  switch (key) {
    case "average":
      return student.average;
    case "xp":
      return student.xp;
    case "scores":
      return student.scores;
    case "name":
      return student.userName ?? student.email ?? "";
    case "lastPlayedAt":
      return student.lastPlayedAt;
    case "inProgress":
      return student.inProgress;
    case "credits":
      return student.tutorCredits;
    default:
      return student.byExercise[key];
  }
};

/** Students in the order of `sort`; equal values go by how many scores, then by name. */
export function sortStudents(
  students: StudentStats[],
  sort: SortState<StudentSortKey>
): StudentStats[] {
  return sortedBy(
    students,
    sort,
    studentValue,
    (a, b) => b.scores - a.scores || byName(a, b)
  );
}

const scoreValue: SortValueOf<ScoreRow, ScoreSortKey> = (row, key) => {
  switch (key) {
    case "userName":
      return row.userName ?? row.email ?? "";
    case "title":
      return row.title;
    case "level":
      return REPORT_LEVELS.indexOf(row.level);
    case "exercise":
      return REPORT_EXERCISES.indexOf(row.exercise);
    case "percent":
      return row.percent;
    case "points":
      return row.points;
    case "playedAt":
      return row.playedAt;
    case "xp":
      return row.worksheet.xp;
  }
};

/** Scores in the order of `sort`; equal values go by student, then by session. */
export function sortScores(rows: ScoreRow[], sort: SortState<ScoreSortKey>): ScoreRow[] {
  return sortedBy(
    rows,
    sort,
    scoreValue,
    (a, b) => byName(a, b) || a.title.localeCompare(b.title)
  );
}

/** The sort after a column header is clicked: reversed if it was already the one in use. */
export function nextSort<K extends string>(
  sort: SortState<K>,
  key: K,
  descFirst: boolean
): SortState<K> {
  return sort.key === key ? { key, desc: !sort.desc } : { key, desc: descFirst };
}
