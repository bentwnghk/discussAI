import { percentOf, starsFor } from "@/lib/worksheet/practice";
import type { PracticeScores, WorksheetExercise } from "@/types";

/** One run can add at most this much XP: a sanity bound, not a target. */
export const MAX_XP_PER_RUN = 5000;

/** Keeps the better of the stored result and a new one for an exercise. */
export function mergeBestScore(
  scores: PracticeScores | undefined,
  exercise: WorksheetExercise,
  points: number,
  max: number,
  playedAt = new Date().toISOString()
): { scores: PracticeScores; isBest: boolean } {
  const percent = percentOf(points, max);
  const current = scores?.[exercise];
  if (current && current.percent >= percent) return { scores: scores ?? {}, isBest: false };
  return {
    scores: { ...scores, [exercise]: { percent, points, max, stars: starsFor(percent), playedAt } },
    isBest: true,
  };
}

/** Adds what a finished run earned to the worksheet's total XP. */
export function addXp(existing: number | undefined, earned: number): number {
  return Math.max(0, existing ?? 0) + Math.min(Math.max(0, Math.round(earned)), MAX_XP_PER_RUN);
}
