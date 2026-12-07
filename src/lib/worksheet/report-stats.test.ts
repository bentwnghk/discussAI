import { describe, expect, test } from "vitest";
import { starsFor } from "@/lib/worksheet/practice";
import {
  DEFAULT_FILTERS,
  activitySeries,
  activeFilterCount,
  averageByExercise,
  averageByLevel,
  bandBreakdown,
  bandOf,
  defaultGranularity,
  filterWorksheets,
  formatCsvDate,
  formatHkt,
  formatHktDay,
  formatHktTime,
  granularitiesFor,
  hktDay,
  inProgressCount,
  lastActivity,
  nextSort,
  rangeDays,
  rangeLabel,
  rankStudents,
  scoreDistribution,
  scoreRowsIn,
  shiftDay,
  sortScores,
  sortStudents,
  spanDays,
  summarize,
  toggleSelection,
  type PracticeFilters,
} from "@/lib/worksheet/report-stats";
import type { PracticeReportWorksheet, PracticeScore } from "@/types";

const sheet = (overrides: Partial<PracticeReportWorksheet> = {}): PracticeReportWorksheet => ({
  sessionId: "s-1",
  title: "School rules",
  sessionType: "discussion",
  userId: "u-chan",
  userName: "Chan Tai Man",
  email: "chan@example.com",
  level: "original",
  createdAt: "2026-11-20T02:00:00.000Z",
  xp: 100,
  scores: {},
  paused: [],
  practiceCreditsUsed: 0,
  ...overrides,
});

const best = (percent: number, playedAt: string): PracticeScore => ({
  percent,
  points: percent / 5,
  max: 20,
  stars: starsFor(percent),
  playedAt,
});

// 20:00 on 6 Dec 2026 in Hong Kong.
const NOW = Date.parse("2026-12-06T12:00:00.000Z");
const filters = (overrides: Partial<PracticeFilters> = {}): PracticeFilters => ({
  ...DEFAULT_FILTERS,
  ...overrides,
});

/** Two students: Chan has two worksheets on one session, Lee one on another. */
const CHAN_ORIGINAL = sheet({
  scores: {
    blanks: best(80, "2026-12-01T02:00:00.000Z"),
    scramble: best(60, "2026-12-03T02:00:00.000Z"),
  },
  xp: 120,
  practiceCreditsUsed: 1.5,
});
const CHAN_SIMPLER = sheet({
  level: "simpler",
  xp: 20,
  practiceCreditsUsed: 1.5,
  scores: { blanks: best(40, "2026-12-05T02:00:00.000Z") },
  paused: [{ exercise: "matching", savedAt: "2026-12-05T03:00:00.000Z" }],
});
const LEE_ORIGINAL = sheet({
  sessionId: "s-2",
  title: "Uniform debate",
  userId: "u-lee",
  userName: "Lee Siu Ming",
  email: "lee@school.edu.hk",
  xp: 260,
  practiceCreditsUsed: 2,
  scores: {
    blanks: best(95, "2026-12-05T15:30:00.000Z"),
    matching: best(100, "2026-12-05T16:30:00.000Z"),
    scramble: best(35, "2026-12-04T02:00:00.000Z"),
  },
});
const WORKSHEETS = [CHAN_ORIGINAL, CHAN_SIMPLER, LEE_ORIGINAL];
const ROWS = scoreRowsIn(WORKSHEETS, DEFAULT_FILTERS, NOW);

describe("Hong Kong days", () => {
  test("an evening in UTC is already the next day where the students are", () => {
    expect(hktDay("2026-12-05T15:59:59.000Z")).toBe("2026-12-05");
    expect(hktDay("2026-12-05T16:00:00.000Z")).toBe("2026-12-06");
    expect(hktDay("not a date")).toBe("");
  });

  test("dates are shown as the other admin tabs show them", () => {
    expect(formatHkt("2026-12-06T08:05:00.000Z")).toBe("6 Dec 2026, 04:05 pm");
    expect(formatHkt("nope")).toBe("—");
    expect(formatHktTime("2026-12-06T08:05:00.000Z")).toBe("04:05 pm");
    expect(formatHktTime("nope")).toBe("");
  });

  test("a day alone is shown without the time, whatever the browser puts between them", () => {
    expect(formatHktDay("2026-12-06T08:05:00.000Z")).toBe("6 Dec 2026");
    expect(formatHktDay("nope")).toBe("—");
  });

  test("a date for a spreadsheet has no comma in it, and midnight is not the 24th hour", () => {
    expect(formatCsvDate("2026-12-06T08:05:00.000Z")).toBe("2026-12-06 16:05");
    expect(formatCsvDate("2026-12-05T16:00:00.000Z")).toBe("2026-12-06 00:00");
    expect(formatCsvDate("nope")).toBe("");
  });

  test("days shift over the ends of months and years", () => {
    expect(shiftDay("2026-12-01", -1)).toBe("2026-11-30");
    expect(shiftDay("2027-01-01", -1)).toBe("2026-12-31");
    expect(shiftDay("2026-12-31", 1)).toBe("2027-01-01");
  });
});

describe("the period filters", () => {
  test("the presets count back from today, in Hong Kong", () => {
    expect(rangeDays(filters(), NOW)).toBeNull();
    expect(rangeDays(filters({ range: "7d" }), NOW)).toEqual({
      from: "2026-11-30",
      to: "2026-12-06",
    });
    expect(rangeDays(filters({ range: "30d" }), NOW)?.from).toBe("2026-11-07");
    expect(rangeDays(filters({ range: "90d" }), NOW)?.from).toBe("2026-09-08");
    expect(rangeDays(filters({ range: "month" }), NOW)).toEqual({
      from: "2026-12-01",
      to: "2026-12-06",
    });
  });

  test("past midnight in Hong Kong, the presets have rolled over", () => {
    // 00:30 on 7 Dec in Hong Kong is still 6 Dec in UTC.
    expect(rangeDays(filters({ range: "7d" }), Date.parse("2026-12-06T16:30:00.000Z"))?.to).toBe(
      "2026-12-07"
    );
  });

  test("a custom period is the two days given, in whichever order, or open at one end", () => {
    expect(rangeDays(filters({ range: "custom" }), NOW)).toBeNull();
    expect(
      rangeDays(filters({ range: "custom", from: "2026-12-05", to: "2026-12-01" }), NOW)
    ).toEqual({ from: "2026-12-01", to: "2026-12-05" });
    expect(rangeDays(filters({ range: "custom", from: "2026-12-03" }), NOW)).toEqual({
      from: "2026-12-03",
      to: "9999-12-31",
    });
    expect(rangeDays(filters({ range: "custom", to: "2026-12-03" }), NOW)).toEqual({
      from: "0000-01-01",
      to: "2026-12-03",
    });
  });

  test("the period has a name for captions", () => {
    expect(rangeLabel(filters())).toBeNull();
    expect(rangeLabel(filters({ range: "30d" }))).toBe("Last 30 days");
    expect(
      rangeLabel(filters({ range: "custom", from: "2026-12-01", to: "2026-12-05" }))
    ).toBe("1 Dec 2026 – 5 Dec 2026");
    expect(rangeLabel(filters({ range: "custom", to: "2026-12-05" }))).toBe("Until 5 Dec 2026");
    expect(rangeLabel(filters({ range: "custom", from: "2026-12-01" }))).toBe(
      "Since 1 Dec 2026"
    );
  });
});

describe("which scores the filters select", () => {
  const percents = (chosen: PracticeFilters) =>
    scoreRowsIn(WORKSHEETS, chosen, NOW)
      .map((row) => row.percent)
      .sort((a, b) => a - b);

  test("with no filter, every best score", () => {
    expect(percents(filters())).toEqual([35, 40, 60, 80, 95, 100]);
    expect(ROWS).toHaveLength(6);
  });

  test("a search matches the name, the email or the title; every word has to", () => {
    expect(percents(filters({ search: "lee" }))).toEqual([35, 95, 100]);
    expect(percents(filters({ search: "SCHOOL.EDU" }))).toEqual([35, 95, 100]);
    expect(percents(filters({ search: "uniform" }))).toEqual([35, 95, 100]);
    expect(percents(filters({ search: "chan uniform" }))).toEqual([]);
  });

  test("a version keeps only its worksheets", () => {
    expect(percents(filters({ levels: ["simpler"] }))).toEqual([40]);
    expect(percents(filters({ levels: ["advanced"] }))).toEqual([]);
  });

  test("an exercise keeps only its scores", () => {
    expect(percents(filters({ exercises: ["blanks"] }))).toEqual([40, 80, 95]);
  });

  test("a period is judged by the day the score was recorded in Hong Kong", () => {
    const lee = filters({ search: "lee" });
    // Lee's 100% was at 00:30 on 6 Dec in Hong Kong: 5 Dec in UTC.
    expect(percents({ ...lee, range: "custom", from: "2026-12-01", to: "2026-12-05" })).toEqual([
      35, 95,
    ]);
    expect(percents({ ...lee, range: "custom", from: "2026-12-06" })).toEqual([100]);
    expect(percents(filters({ range: "7d" }))).toEqual([35, 40, 60, 80, 95, 100]);
  });

  test("a score whose date cannot be read is only left out once a period is set", () => {
    const odd = sheet({
      userId: "u-odd",
      scores: { blanks: { ...best(50, "somewhere"), playedAt: "somewhere" } },
    });
    const worksheets = [...WORKSHEETS, odd];

    expect(scoreRowsIn(worksheets, filters(), NOW)).toHaveLength(7);
    expect(scoreRowsIn(worksheets, filters({ range: "7d" }), NOW)).toHaveLength(6);
  });

  test("the worksheets behind the scores follow the search and version only", () => {
    // XP and tutor credits belong to a whole worksheet, so the exercise filter does not narrow them.
    const ids = (chosen: PracticeFilters) =>
      filterWorksheets(WORKSHEETS, chosen).map((worksheet) =>
        [worksheet.sessionId, worksheet.level].join(":")
      );

    expect(ids(filters())).toEqual(["s-1:original", "s-1:simpler", "s-2:original"]);
    expect(ids(filters({ exercises: ["blanks"], range: "7d" }))).toEqual([
      "s-1:original",
      "s-1:simpler",
      "s-2:original",
    ]);
    expect(ids(filters({ search: "uniform", levels: ["original"] }))).toEqual(["s-2:original"]);
  });

  test("only the chosen exercises count as left part-way", () => {
    expect(inProgressCount(WORKSHEETS, [])).toBe(1);
    expect(inProgressCount(WORKSHEETS, ["matching"])).toBe(1);
    expect(inProgressCount(WORKSHEETS, ["blanks"])).toBe(0);
  });
});

describe("the chip groups", () => {
  const all = ["simpler", "original", "advanced"] as const;

  test("a chip is added, and taken away again", () => {
    expect(toggleSelection([], all, "original")).toEqual(["original"]);
    expect(toggleSelection(["original"], all, "advanced")).toEqual(["original", "advanced"]);
    expect(toggleSelection(["original", "advanced"], all, "original")).toEqual(["advanced"]);
  });

  test("the chosen ones keep the group's order, whichever was clicked first", () => {
    expect(toggleSelection(["advanced"], all, "simpler")).toEqual(["simpler", "advanced"]);
  });

  test("none chosen and all chosen both mean all", () => {
    expect(toggleSelection(["original"], all, "original")).toEqual([]);
    expect(toggleSelection(["simpler", "original"], all, "advanced")).toEqual([]);
  });

  test("each group narrowing the report counts once", () => {
    expect(activeFilterCount(filters())).toBe(0);
    expect(
      activeFilterCount(
        filters({ search: "  ", levels: ["original"], exercises: ["blanks"], range: "all" })
      )
    ).toBe(2);
    expect(activeFilterCount(filters({ search: "lee", range: "month" }))).toBe(2);
  });
});

describe("the headline numbers", () => {
  test("count the students, the scores and the rest of what is in view", () => {
    expect(summarize(WORKSHEETS, ROWS)).toEqual({
      students: 2,
      notStarted: 0,
      scores: 6,
      worksheets: 3,
      average: 68,
      excellent: 2,
      excellentRate: 33,
      xp: 400,
      inProgress: 1,
    });
  });

  test("a student with a worksheet but no score in view is counted as not started", () => {
    const quiet = sheet({ userId: "u-quiet", userName: "Quiet Student", email: "q@example.com" });
    const view = [...WORKSHEETS, quiet];

    expect(summarize(view, scoreRowsIn(view, filters(), NOW)).notStarted).toBe(1);
    // Narrowed to the exercises Lee played, only Lee has a score.
    const narrowed = filterWorksheets(view, filters({ exercises: ["matching"] }));
    const rows = scoreRowsIn(view, filters({ exercises: ["matching"] }), NOW);
    expect(summarize(narrowed, rows)).toMatchObject({ students: 1, notStarted: 2, scores: 1 });
  });

  test("with nothing in view, the shares that need a score are unknown", () => {
    expect(summarize([], [])).toMatchObject({
      students: 0,
      scores: 0,
      average: null,
      excellentRate: null,
      xp: 0,
    });
  });
});

describe("the result bands", () => {
  test("are the star ratings of the games", () => {
    expect([0, 39, 40, 69, 70, 89, 90, 100].map(bandOf)).toEqual([
      "needs",
      "needs",
      "developing",
      "developing",
      "good",
      "good",
      "excellent",
      "excellent",
    ]);
  });

  test("each band's share is counted overall and per exercise", () => {
    const { overall, byExercise } = bandBreakdown(ROWS);

    expect(overall).toEqual([
      { band: "needs", count: 1, percent: 17 },
      { band: "developing", count: 2, percent: 33 },
      { band: "good", count: 1, percent: 17 },
      { band: "excellent", count: 2, percent: 33 },
    ]);
    expect(byExercise.map((group) => group.exercise)).toEqual([
      "blanks",
      "scramble",
      "matching",
    ]);
    expect(byExercise[0]).toMatchObject({ total: 3 });
    expect(byExercise[0].bands.map((band) => band.count)).toEqual([0, 1, 1, 1]);
    expect(byExercise[1].bands.map((band) => band.percent)).toEqual([50, 50, 0, 0]);
  });

  test("the distribution counts ten-point ranges, or star ratings", () => {
    const ranges = scoreDistribution(ROWS, "bands");
    expect(ranges).toHaveLength(11);
    expect(ranges.map((bar) => bar.label)).toEqual([
      "0–9", "10–19", "20–29", "30–39", "40–49", "50–59", "60–69", "70–79", "80–89", "90–99",
      "100",
    ]);
    // 35, 40, 60 and 80 are each alone in their range; 95 sits in 90–99 and the 100 apart.
    expect(ranges.map((bar) => bar.count)).toEqual([0, 0, 0, 1, 1, 0, 1, 0, 1, 1, 1]);
    expect(new Set(ranges.map((bar) => bar.key)).size).toBe(11);

    const stars = scoreDistribution(ROWS, "stars");
    expect(stars.map((bar) => [bar.label, bar.count])).toEqual([
      ["0 ★", 1],
      ["1 ★", 2],
      ["2 ★", 1],
      ["3 ★", 2],
    ]);
  });
});

describe("the averages", () => {
  test("each exercise's mean best score, and how many scores it is made of", () => {
    expect(averageByExercise(ROWS)).toEqual([
      { exercise: "blanks", average: 72, count: 3 },
      { exercise: "scramble", average: 48, count: 2 },
      { exercise: "matching", average: 100, count: 1 },
    ]);
    expect(averageByExercise([])[0]).toEqual({ exercise: "blanks", average: null, count: 0 });
  });

  test("each exercise's mean per session version", () => {
    expect(averageByLevel(ROWS)).toEqual([
      { exercise: "blanks", simpler: 40, original: 88, advanced: null },
      { exercise: "scramble", simpler: null, original: 48, advanced: null },
      { exercise: "matching", simpler: null, original: 100, advanced: null },
    ]);
  });
});

describe("the activity over time", () => {
  test("day by day, with the quiet days in between, by Hong Kong day", () => {
    const points = activitySeries(ROWS, "day");

    expect(points.map((point) => point.count)).toEqual([1, 0, 1, 1, 2, 1]);
    expect(points[0]).toMatchObject({
      label: "1 Dec",
      title: "Tue, 1 Dec 2026",
      blanks: 1,
      scramble: 0,
      matching: 0,
      average: 80,
    });
    expect(points[1]).toMatchObject({ label: "2 Dec", count: 0, average: null });
    // The 5th holds a score from each Chan worksheet; the 6th holds Lee's midnight match.
    expect(points[4]).toMatchObject({ label: "5 Dec", blanks: 2, average: 68 });
    expect(points[5]).toMatchObject({ label: "6 Dec", matching: 1, average: 100 });
  });

  test("by week, Monday to Sunday; or by month", () => {
    // 1 Dec 2026 is a Tuesday, so the week starts on Monday 30 Nov.
    const weeks = activitySeries(ROWS, "week");
    expect(weeks).toHaveLength(1);
    expect(weeks[0]).toMatchObject({ key: "2026-11-30", label: "30 Nov", count: 6 });

    const months = activitySeries(ROWS, "month");
    expect(months).toEqual([
      expect.objectContaining({ key: "2026-12", label: "Dec 2026", title: "Dec 2026", count: 6 }),
    ]);
  });

  test("a stretch too long for the chosen grouping has no points rather than thousands", () => {
    const far = [
      sheet({ userId: "u-a", scores: { blanks: best(50, "2025-01-01T02:00:00.000Z") } }),
      sheet({ userId: "u-b", scores: { blanks: best(50, "2026-12-06T02:00:00.000Z") } }),
    ];
    const rows = scoreRowsIn(far, DEFAULT_FILTERS, NOW);

    expect(spanDays(rows)).toBe(705);
    expect(activitySeries(rows, "day")).toEqual([]);
    expect(activitySeries(rows, "month")).toHaveLength(24);
    expect(granularitiesFor(705)).toEqual(["week", "month"]);
  });

  test("the grouping follows the length of the stretch", () => {
    expect(granularitiesFor(0)).toEqual(["day", "week", "month"]);
    expect(granularitiesFor(120)).toEqual(["day", "week", "month"]);
    expect(granularitiesFor(121)).toEqual(["week", "month"]);
    expect(granularitiesFor(840)).toEqual(["week", "month"]);
    expect(granularitiesFor(841)).toEqual(["month"]);
    expect(defaultGranularity(45)).toBe("day");
    expect(defaultGranularity(46)).toBe("week");
    expect(defaultGranularity(841)).toBe("month");
  });

  test("the span is the first recorded day to the last", () => {
    expect(spanDays([])).toBe(0);
    expect(spanDays(ROWS)).toBe(6);
  });
});

describe("the students", () => {
  const one = (list: ReturnType<typeof rankStudents>, userId: string) =>
    list.find((student) => student.userId === userId);

  test("each student's scores are gathered into one line", () => {
    const [leeLine, chanLine] = rankStudents(ROWS, WORKSHEETS, "average");

    expect(leeLine).toEqual({
      userId: "u-lee",
      userName: "Lee Siu Ming",
      email: "lee@school.edu.hk",
      scores: 3,
      average: 77,
      byExercise: { blanks: 95, scramble: 35, matching: 100 },
      xp: 260,
      bestRank: "Discussion Pro",
      lastPlayedAt: "2026-12-05T16:30:00.000Z",
      inProgress: 0,
      tutorCredits: 2,
    });
    expect(chanLine).toMatchObject({
      scores: 3,
      average: 60,
      byExercise: { blanks: 60, scramble: 60, matching: null },
      xp: 140,
      bestRank: "Chatty Challenger",
      lastPlayedAt: "2026-12-05T02:00:00.000Z",
      inProgress: 1,
      // Both of Chan's worksheets are on one session: its tutor credits count once.
      tutorCredits: 1.5,
    });
  });

  test("the best one by the chosen measure comes first", () => {
    expect(rankStudents(ROWS, WORKSHEETS, "average").map((student) => student.userId)).toEqual([
      "u-lee",
      "u-chan",
    ]);
    expect(rankStudents(ROWS, WORKSHEETS, "xp").map((student) => student.userId)).toEqual([
      "u-lee",
      "u-chan",
    ]);
    // As many scores each: by name.
    expect(rankStudents(ROWS, WORKSHEETS, "scores").map((student) => student.userId)).toEqual([
      "u-chan",
      "u-lee",
    ]);
  });

  test("XP, paused runs and tutor credits follow the worksheets in view", () => {
    const view = filterWorksheets(WORKSHEETS, filters({ levels: ["original"] }));
    const rows = scoreRowsIn(WORKSHEETS, filters({ levels: ["original"] }), NOW);
    const list = rankStudents(rows, view, "average");

    expect(one(list, "u-chan")).toMatchObject({ xp: 120, inProgress: 0, tutorCredits: 1.5 });
    expect(one(list, "u-lee")).toMatchObject({ xp: 260, tutorCredits: 2 });
  });

  test("a student with a score that is not a date still has a last-practised", () => {
    const odd = sheet({ userId: "u-odd", scores: { blanks: best(50, "not a date") } });
    const rows = scoreRowsIn([odd], filters(), NOW);

    expect(one(rankStudents(rows, [odd], "average"), "u-odd")).toMatchObject({
      scores: 1,
      lastPlayedAt: "not a date",
    });
  });
});

describe("sorting", () => {
  test("students sort by any column, with the higher numbers first when asked", () => {
    const list = rankStudents(ROWS, WORKSHEETS, "average");

    expect(sortStudents(list, { key: "xp", desc: true }).map((s) => s.userId)).toEqual([
      "u-lee",
      "u-chan",
    ]);
    expect(sortStudents(list, { key: "name", desc: false }).map((s) => s.userId)).toEqual([
      "u-chan",
      "u-lee",
    ]);
    expect(sortStudents(list, { key: "matching", desc: false }).map((s) => s.userId)).toEqual([
      "u-lee",
      "u-chan",
    ]);
  });

  test("a student without a value for the column goes last, whichever way it is sorted", () => {
    const list = rankStudents(ROWS, WORKSHEETS, "average");
    const sorted = sortStudents(list, { key: "matching", desc: true });
    const reversed = sortStudents(list, { key: "matching", desc: false });

    // Chan never finished Strategy Match.
    expect(sorted.map((s) => s.userId)).toEqual(["u-lee", "u-chan"]);
    expect(reversed.map((s) => s.userId)).toEqual(["u-lee", "u-chan"]);
  });

  test("zero is a value, not a missing one", () => {
    const list = rankStudents(ROWS, WORKSHEETS, "average");
    const zero = { ...list[0]!, userId: "u-zero", inProgress: 0 };

    expect(sortStudents([zero, ...list], { key: "inProgress", desc: false })[0]?.userId).toBe(
      "u-zero"
    );
  });

  test("scores sort by score, by when they were recorded, or by their exercise's order", () => {
    expect(sortScores(ROWS, { key: "percent", desc: false }).map((row) => row.percent)).toEqual([
      35, 40, 60, 80, 95, 100,
    ]);
    expect(
      sortScores(ROWS, { key: "playedAt", desc: true }).map((row) => row.percent)
    ).toEqual([100, 95, 40, 35, 60, 80]);
    expect(
      sortScores(ROWS, { key: "exercise", desc: false }).map((row) => row.exercise)
    ).toEqual(["blanks", "blanks", "blanks", "scramble", "scramble", "matching"]);
    expect(sortScores(ROWS, { key: "level", desc: false }).map((row) => row.level)).toEqual([
      "simpler",
      "original",
      "original",
      "original",
      "original",
      "original",
    ]);
  });

  test("a header click reverses its column, or starts a new one from the given end", () => {
    expect(nextSort({ key: "percent", desc: true }, "percent", true)).toEqual({
      key: "percent",
      desc: false,
    });
    expect(nextSort({ key: "percent", desc: true }, "playedAt", true)).toEqual({
      key: "playedAt",
      desc: true,
    });
    expect(nextSort({ key: "percent", desc: true }, "userName", false)).toEqual({
      key: "userName",
      desc: false,
    });
  });
});

describe("when a worksheet was last touched", () => {
  test("the latest of a score on it, a saved run, or the day it was made", () => {
    expect(lastActivity(CHAN_ORIGINAL)).toBe("2026-12-03T02:00:00.000Z");
    expect(lastActivity(CHAN_SIMPLER)).toBe("2026-12-05T03:00:00.000Z");
    expect(lastActivity(sheet())).toBe("2026-11-20T02:00:00.000Z");
  });

  test("a saved run without a date does not count", () => {
    const worksheet = sheet({ paused: [{ exercise: "blanks", savedAt: null }] });

    expect(lastActivity(worksheet)).toBe("2026-11-20T02:00:00.000Z");
  });
});
