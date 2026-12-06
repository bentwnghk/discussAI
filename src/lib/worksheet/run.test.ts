import { describe, expect, test } from "vitest";
import {
  itemHasProgress,
  runHasProgress,
  runTotal,
  sanitizeItem,
  sanitizeRun,
  savedRunsStreak,
  savedRunsXp,
} from "@/lib/worksheet/run";
import type { DialogueItem, PracticeItemState, Worksheet } from "@/types";

const ITEMS: DialogueItem[] = [
  { speaker: "Candidate A", text: "I believe a ban would improve concentration." },
  { speaker: "Candidate B", text: "Yes, but it is hard." },
];

const WORKSHEET: Worksheet = {
  level: "original",
  createdAt: "2026-01-01T00:00:00.000Z",
  blanks: [[3, 5], []],
  prompts: [],
  matching: { pairs: [{ strategy: "A", example: "x", speaker: null }], order: [0] },
};

describe("sanitizeRun", () => {
  const good = {
    index: 7,
    points: 30,
    bonusXp: 2,
    streak: 3,
    bestStreak: 5,
    item: { values: ["ban", ""], attempt: 1, hints: 0 },
    savedAt: "tampered",
  };

  test("keeps a well-formed snapshot and stamps it fresh", () => {
    const run = sanitizeRun(good, 20);
    expect(run).toMatchObject({ index: 7, points: 30, bonusXp: 2, streak: 3, bestStreak: 5 });
    expect(run?.savedAt).toBe("");
    expect(run?.item).toEqual({ values: ["ban", ""], attempt: 1, hints: 0 });
  });

  test.each([
    ["index beyond the run", { ...good, index: 20 }],
    ["a negative index", { ...good, index: -1 }],
    ["a non-number index", { ...good, index: "7" }],
    ["not an object", "run"],
    [null, null],
  ])("drops %s", (_case, raw) => {
    expect(sanitizeRun(raw, 20)).toBeNull();
  });

  test("keeps the run but drops an item with junk fields", () => {
    const run = sanitizeRun({ ...good, item: { values: [123] } }, 20);
    expect(run?.item).toBeNull();
  });

  test("fills defaults over missing numbers and drops an empty item", () => {
    const run = sanitizeRun({ index: 0 }, 5);
    expect(run).toEqual({
      index: 0,
      points: 0,
      bonusXp: 0,
      streak: 0,
      bestStreak: 0,
      item: null,
      savedAt: "",
    });
  });

  test("caps absurd values", () => {
    const run = sanitizeRun({ ...good, points: 1e12, streak: 1e9, item: { hints: 9 } }, 20);
    expect(run?.points).toBe(0);
    expect(run?.streak).toBe(0);
    expect(run?.item?.hints).toBeUndefined();
  });
});

describe("sanitizeItem", () => {
  test("keeps every field of a fill-in snapshot", () => {
    const item = sanitizeItem({
      values: ["ban", "improve"],
      locked: [true, false],
      verdicts: ["correct", "almost"],
      solvedAt: [1, 0],
      attempt: 2,
      hints: 1,
      outcome: { points: 8, solved: false },
    });
    expect(item).toEqual({
      values: ["ban", "improve"],
      locked: [true, false],
      verdicts: ["correct", "almost"],
      solvedAt: [1, 0],
      attempt: 2,
      hints: 1,
      outcome: { points: 8, solved: false },
    });
  });

  test("drops verdicts it does not know and pairs of the wrong shape", () => {
    const item = sanitizeItem({ verdicts: ["perfect"], pairs: [{ attempts: "many" }] });
    expect(item).toBeNull();
  });

  test("keeps a well-formed matching board", () => {
    const item = sanitizeItem({
      pairs: [
        { attempts: 1, hints: 0, status: "open", points: 0 },
        { attempts: 1, hints: 2, status: "right", points: 6 },
      ],
      picked: 1,
    });
    expect(item?.pairs).toHaveLength(2);
    expect(item?.picked).toBe(1);
  });
});

describe("progress detection", () => {
  test("a fresh item counts as none", () => {
    expect(
      itemHasProgress({ values: ["", ""], locked: [false, false], attempt: 0, outcome: null })
    ).toBe(false);
    expect(
      itemHasProgress({ pairs: [{ attempts: 0, hints: 0, status: "open", points: 0 }] })
    ).toBe(false);
    expect(itemHasProgress(null)).toBe(false);
  });

  test.each([
    ["typed values", { values: ["b"] }],
    ["a solved blank", { locked: [true] }],
    ["a used try", { attempt: 1 }],
    ["a used hint", { hints: 1 }],
    ["placed tiles", { order: [2] }],
    ["an outcome", { outcome: { points: 5, solved: true } }],
    ["a settled pair", { pairs: [{ attempts: 1, hints: 0, status: "right" as const, points: 10 }] }],
  ])("%s counts as progress", (_case, item) => {
    expect(itemHasProgress(item as PracticeItemState)).toBe(true);
  });

  test("a run with only a fresh item is not resumable", () => {
    expect(
      runHasProgress({ index: 0, points: 0, bonusXp: 0, streak: 0, bestStreak: 0, item: { values: [""] }, savedAt: "" })
    ).toBe(false);
  });

  test("points, position or a started item make a run resumable", () => {
    expect(runHasProgress({ index: 0, points: 10, bonusXp: 0, streak: 1, bestStreak: 1, item: null, savedAt: "" })).toBe(true);
    expect(runHasProgress({ index: 4, points: 0, bonusXp: 0, streak: 0, bestStreak: 0, item: null, savedAt: "" })).toBe(true);
    expect(runHasProgress(null)).toBe(false);
    expect(runHasProgress(undefined)).toBe(false);
  });
});

describe("runTotal", () => {
  test("counts the turns with blanks for the listening game", () => {
    expect(runTotal("blanks", ITEMS, WORKSHEET)).toBe(1);
    expect(runTotal("matching", ITEMS, WORKSHEET)).toBe(1);
    expect(runTotal("scramble", ITEMS, WORKSHEET)).toBe(0);
  });
});

describe("saved runs seed the hub", () => {
  const runs = {
    blanks: { index: 3, points: 30, bonusXp: 2, streak: 2, bestStreak: 4, item: null, savedAt: "" },
    matching: { index: 1, points: 10, bonusXp: 1, streak: 3, bestStreak: 3, item: null, savedAt: "" },
  };
  test("the XP of every paused run", () => {
    expect(savedRunsXp(runs)).toBe(43);
    expect(savedRunsXp(undefined)).toBe(0);
  });
  test("the best streak among them", () => {
    expect(savedRunsStreak(runs)).toBe(3);
    expect(savedRunsStreak(undefined)).toBe(0);
  });
});
