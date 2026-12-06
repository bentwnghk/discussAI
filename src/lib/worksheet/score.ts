import { percentOf, starsFor } from "@/lib/worksheet/practice";
import type { PracticeScores, WorksheetExercise } from "@/types";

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
