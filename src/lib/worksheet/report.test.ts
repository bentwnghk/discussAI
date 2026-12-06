import { describe, expect, test } from "vitest";
import { buildPracticeReport } from "@/lib/worksheet/report";
import type { PracticeReportSource, Worksheets } from "@/types";

const SESSION = "11111111-1111-4111-8111-111111111111";
const PLAYED = "2026-12-01T08:00:00.000Z";

function source(overrides: Partial<PracticeReportSource> = {}): PracticeReportSource {
  return {
    id: SESSION,
    title: "School rules",
    sessionType: "discussion",
    userId: "user-1",
    userName: "Chan Tai Man",
    email: "chan@example.com",
    worksheets: {},
    practiceCreditsUsed: 1.5,
    ...overrides,
  };
}

/** A stored worksheet with answers in it, as the generation route saves one. */
function stored(overrides: object = {}) {
  return {
    level: "original",
    createdAt: "2026-11-20T02:00:00.000Z",
    blanks: [[3]],
    prompts: [{ prompt: "Secret prompt", ideas: [{ sentences: [] }] }],
    matching: { pairs: [{ strategy: "Secret strategy", example: "Secret example", speaker: null }], order: [0] },
    xp: 120,
    scores: { blanks: { percent: 80, points: 16, max: 20, stars: 2, playedAt: PLAYED } },
    runs: {
      scramble: {
        index: 2,
        points: 10,
        bonusXp: 1,
        streak: 0,
        bestStreak: 2,
        item: null,
        savedAt: "2026-12-02T09:00:00.000Z",
      },
    },
    ...overrides,
  };
}

const report = (worksheets: unknown) =>
  buildPracticeReport([source({ worksheets })]).worksheets;

describe("buildPracticeReport", () => {
  test("has one entry per stored worksheet, hardest version last, each with who owns it", () => {
    const worksheets = report({
      advanced: stored({ level: "advanced" }),
      original: stored(),
      simpler: stored({ level: "simpler", createdAt: "2026-11-21T02:00:00.000Z" }),
    });

    expect(worksheets.map((worksheet) => worksheet.level)).toEqual([
      "simpler",
      "original",
      "advanced",
    ]);
    expect(worksheets[1]).toMatchObject({
      sessionId: SESSION,
      title: "School rules",
      sessionType: "discussion",
      userId: "user-1",
      userName: "Chan Tai Man",
      email: "chan@example.com",
      level: "original",
      createdAt: "2026-11-20T02:00:00.000Z",
      // 120 banked by finished runs, plus the paused scramble run's 10 + 1.
      xp: 131,
      practiceCreditsUsed: 1.5,
    });
  });

  test("keeps a response session a response", () => {
    const worksheets = buildPracticeReport([
      source({ sessionType: "response", worksheets: { original: stored() } }),
    ]).worksheets;

    expect(worksheets[0]?.sessionType).toBe("response");
  });

  test("gives a score saved without stars the ones it earns", () => {
    const worksheets = report({
      original: stored({ scores: { matching: { percent: 95, points: 19, max: 20, playedAt: PLAYED } } }),
    });

    expect(worksheets[0]?.scores.matching).toEqual({
      percent: 95,
      points: 19,
      max: 20,
      stars: 3,
      playedAt: PLAYED,
    });
  });

  test("leaves out a score that cannot be right, and keeps the rest", () => {
    const worksheets = report({
      original: stored({
        scores: {
          blanks: { percent: 120, points: 10, max: 20, playedAt: PLAYED },
          scramble: { percent: 50, points: 30, max: 20, playedAt: PLAYED },
          matching: { percent: 70, points: 14, max: 20, playedAt: "yesterday" },
        },
      }),
    });

    expect(worksheets[0]?.scores).toEqual({});
  });

  test("lists an exercise with a saved run part-way as paused, and only that", () => {
    const worksheets = report({
      original: stored({
        runs: {
          scramble: stored().runs.scramble,
          // Opened and left: nothing to go back to.
          matching: { index: 0, points: 0, bonusXp: 0, streak: 0, bestStreak: 0, item: null, savedAt: PLAYED },
          // Not a run at all.
          blanks: { index: "two", savedAt: PLAYED },
        },
      }),
    });

    expect(worksheets[0]?.paused).toEqual([
      { exercise: "scramble", savedAt: "2026-12-02T09:00:00.000Z" },
    ]);
  });

  test("never carries the exercises or their answers", () => {
    const worksheets = report({ original: stored() });

    expect(JSON.stringify(worksheets)).not.toContain("Secret");
    expect(worksheets[0]).not.toHaveProperty("prompts");
    expect(worksheets[0]).not.toHaveProperty("blanks");
  });

  test("skips what cannot be read, so one bad row hides no other", () => {
    const worksheets = buildPracticeReport([
      source({ id: "a", worksheets: null }),
      source({ id: "b", worksheets: ["not", "a", "record"] }),
      source({ id: "c", worksheets: { original: { level: "original" } } }),
      source({ id: "d", worksheets: { original: stored() } }),
    ]).worksheets;

    expect(worksheets.map((worksheet) => worksheet.sessionId)).toEqual(["d"]);
  });

  test("counts XP it cannot make sense of as none", () => {
    const worksheets = report({ original: stored({ xp: "lots", runs: {} }) });

    expect(worksheets[0]?.xp).toBe(0);
  });

  test("counts a paused run's points and bonus XP with the total, as the hub's rank bar does", () => {
    const worksheets = report({
      original: stored({
        runs: {
          // Left part-way: the hub banks its 10 points and 1 bonus XP.
          scramble: stored().runs.scramble,
          // The hub counts a run's XP even where there is nothing to resume.
          matching: { index: 0, points: 4, bonusXp: 2, streak: 0, bestStreak: 0, item: null, savedAt: PLAYED },
          // Not a run at all: nothing to add.
          blanks: { index: "two", points: 99, bonusXp: 99, savedAt: PLAYED },
        },
      }),
    });

    expect(worksheets[0]?.xp).toBe(120 + 10 + 1 + 4 + 2);
  });

  test("reads the worksheets the score and run routes write", () => {
    // What /api/worksheet, /api/worksheet/score and /api/worksheet/run leave in the column.
    const saved: Worksheets = {
      original: {
        level: "original",
        createdAt: "2026-11-20T02:00:00.000Z",
        blanks: [[3]],
        prompts: [],
        matching: { pairs: [], order: [] },
        scores: { blanks: { percent: 100, points: 20, max: 20, stars: 3, playedAt: PLAYED } },
        xp: 43,
        runs: {
          matching: {
            index: 1,
            points: 5,
            bonusXp: 0,
            streak: 0,
            bestStreak: 1,
            item: { pairs: [{ attempts: 1, hints: 0, status: "open", points: 0 }], picked: undefined },
            savedAt: PLAYED,
          },
        },
      },
    };

    const [worksheet] = report(saved);

    expect(worksheet?.scores.blanks?.percent).toBe(100);
    expect(worksheet?.paused).toEqual([{ exercise: "matching", savedAt: PLAYED }]);
    // 43 from finished runs, plus the paused matching run's 5 points.
    expect(worksheet?.xp).toBe(48);
  });
});
