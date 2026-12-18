import { z } from "zod";
import { starsFor } from "@/lib/worksheet/practice";
import { runHasProgress, sanitizeRun } from "@/lib/worksheet/run";
import type {
  ContentLevel,
  PracticeReport,
  PracticeReportSource,
  PracticeReportUser,
  PracticeReportWorksheet,
  PracticeScores,
  WorksheetExercise,
} from "@/types";

/** The session versions a worksheet can be made for, easiest first. */
export const REPORT_LEVELS: ContentLevel[] = ["simpler", "original", "advanced"];
/** The online exercises, in the order the worksheet prints them. */
export const REPORT_EXERCISES: WorksheetExercise[] = ["blanks", "scramble", "matching"];

// A stored best score. The bounds are those of the route that saves it.
const scoreSchema = z
  .object({
    percent: z.number().int().min(0).max(100),
    points: z.number().int().min(0).max(5000),
    max: z.number().int().min(1).max(5000),
    stars: z.literal([0, 1, 2, 3]).optional(),
    playedAt: z
      .string()
      .refine((value) => !Number.isNaN(Date.parse(value)), "not a date"),
  })
  .refine((score) => score.points <= score.max);

// Only what the report shows; the exercises and their answers are left unread.
const worksheetSchema = z.object({
  createdAt: z.string().min(1),
  xp: z.number().min(0).catch(0),
  scores: z.unknown().optional(),
  runs: z.unknown().optional(),
});

function asRecord(value: unknown): Record<string, unknown> | null {
  return typeof value === "object" && value !== null && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

/** The stored best scores that make sense; one that does not is left out. */
function readScores(raw: unknown): PracticeScores {
  const stored = asRecord(raw);
  if (!stored) return {};
  const scores: PracticeScores = {};
  for (const exercise of REPORT_EXERCISES) {
    const parsed = scoreSchema.safeParse(stored[exercise]);
    if (!parsed.success) continue;
    const { percent, points, max, stars, playedAt } = parsed.data;
    scores[exercise] = { percent, points, max, stars: stars ?? starsFor(percent), playedAt };
  }
  return scores;
}

/**
 * The exercises with a run that was left part-way, and the XP banked in every
 * saved run. The hub's rank bar counts a paused run's points and bonus XP
 * (savedRunsXp), so the report counts them too, run finished or not.
 */
function readRuns(raw: unknown): {
  paused: PracticeReportWorksheet["paused"];
  pausedXp: number;
} {
  const runs = asRecord(raw);
  if (!runs) return { paused: [], pausedXp: 0 };
  const paused: PracticeReportWorksheet["paused"] = [];
  let pausedXp = 0;
  for (const exercise of REPORT_EXERCISES) {
    const run = asRecord(runs[exercise]);
    if (!run) continue;
    // The worksheet's item count is not known here, so the position is only
    // checked to be a non-negative one.
    const checked = sanitizeRun(run, Number.MAX_SAFE_INTEGER);
    if (!checked) continue;
    pausedXp += checked.points + checked.bonusXp;
    if (runHasProgress(checked)) {
      paused.push({ exercise, savedAt: typeof run.savedAt === "string" ? run.savedAt : null });
    }
  }
  return { paused, pausedXp };
}

/**
 * The dashboard's practice report: one entry per stored worksheet, in the order
 * the sessions come in and the versions go from easiest to hardest, plus the
 * users in scope for the browser's filters. A worksheet that cannot be read is
 * skipped, so one bad row cannot hide the rest.
 */
export function buildPracticeReport(
  sources: PracticeReportSource[],
  users: PracticeReportUser[] = []
): PracticeReport {
  const worksheets: PracticeReportWorksheet[] = [];
  for (const source of sources) {
    const stored = asRecord(source.worksheets);
    if (!stored) continue;
    for (const level of REPORT_LEVELS) {
      const parsed = worksheetSchema.safeParse(stored[level]);
      if (!parsed.success) continue;
      const { paused, pausedXp } = readRuns(parsed.data.runs);
      worksheets.push({
        sessionId: source.id,
        title: source.title,
        sessionType: source.sessionType === "response" ? "response" : "discussion",
        userId: source.userId,
        userName: source.userName,
        email: source.email,
        level,
        createdAt: parsed.data.createdAt,
        xp: Math.round(parsed.data.xp) + pausedXp,
        scores: readScores(parsed.data.scores),
        paused,
        practiceCreditsUsed: Number.isFinite(source.practiceCreditsUsed)
          ? Math.max(0, source.practiceCreditsUsed)
          : 0,
      });
    }
  }
  return { users, worksheets };
}
