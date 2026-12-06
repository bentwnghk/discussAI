import { describe, expect, test } from "vitest";
import {
  attemptPoints,
  blankHint,
  buildBlankTurns,
  buildMatching,
  buildSentences,
  estimateSegments,
  fillPoints,
  gradeBlank,
  gradeOrder,
  itemPoints,
  orderHint,
  percentOf,
  rankFor,
  starsFor,
  streakBonus,
} from "@/lib/worksheet/practice";
import { mergeBestScore, addXp } from "@/lib/worksheet/score";
import type { DialogueItem, Worksheet } from "@/types";

const ITEMS: DialogueItem[] = [
  { speaker: "Candidate A", text: "I believe a ban would improve concentration." },
  { speaker: "Candidate B", text: "Yes, but it is hard." },
];

const WORKSHEET: Worksheet = {
  level: "original",
  createdAt: "2026-01-01T00:00:00.000Z",
  blanks: [[3, 5], []],
  prompts: [
    {
      prompt: "Should phones be banned?",
      ideas: [
        {
          sentences: [
            { kind: "scramble", english: "Phones distract many students.", chinese: "手機令學生分心。", scrambled: ["students.", "phones", "many", "distract"] },
            { kind: "translate", english: "A ban improves concentration.", chinese: "禁令改善專注力。", blanks: [2, 3] },
          ],
        },
      ],
    },
  ],
  matching: {
    pairs: [
      { strategy: "Agreeing (同意)", example: "Yes, but it is hard.", speaker: "Candidate B" },
      { strategy: "Giving opinions", example: "I believe a ban would help.", speaker: "Candidate A" },
      { strategy: "Asking", example: "What do you think?", speaker: null },
    ],
    order: [2, 0, 1],
  },
};

describe("buildBlankTurns", () => {
  test("keeps the turns that have blanks, with the words to type in order", () => {
    const turns = buildBlankTurns(ITEMS, WORKSHEET);
    expect(turns).toHaveLength(1);
    expect(turns[0].turn).toBe(0);
    expect(turns[0].answers).toEqual(["ban", "improve"]);
    expect(turns[0].parts.map((p) => p.text).join("")).toBe(ITEMS[0].text);
  });
});

describe("buildSentences", () => {
  test("lists scrambles and translations in worksheet order", () => {
    const sentences = buildSentences(WORKSHEET);
    expect(sentences.map((s) => s.kind)).toEqual(["scramble", "translate"]);
    expect(sentences[0].words).toEqual(["phones", "distract", "many", "students."]);
    expect(sentences[1].answers).toEqual(["improves", "concentration"]);
  });
});

describe("buildMatching", () => {
  test("shows English strategies and the stored shuffle of the examples", () => {
    const { strategies, examples } = buildMatching(WORKSHEET);
    expect(strategies[0].strategy).toBe("Agreeing");
    expect(examples.map((e) => e.id)).toEqual([2, 0, 1]);
  });

  test("reshuffles when the stored order does not fit", () => {
    const { examples } = buildMatching({ ...WORKSHEET, matching: { ...WORKSHEET.matching, order: [0] } });
    expect(examples.map((e) => e.id).sort()).toEqual([0, 1, 2]);
  });
});

describe("gradeBlank", () => {
  test.each([
    ["Concentration", "concentration", "correct"],
    ["  ban. ", "ban", "correct"],
    ["don’t", "don't", "correct"],
    ["concentraton", "concentration", "almost"],
    ["", "ban", "empty"],
    ["car", "ban", "wrong"],
    ["bat", "ban", "wrong"],
  ])("%j against %j is %s", (given, correct, verdict) => {
    expect(gradeBlank(given, correct)).toBe(verdict);
  });
});

describe("gradeOrder", () => {
  const words = ["phones", "distract", "many", "students."];
  test("accepts the right order, ignoring case", () => {
    expect(gradeOrder(["Phones", "distract", "many", "students."], words).correct).toBe(true);
  });
  test("marks the words that are in the wrong place", () => {
    const grade = gradeOrder(["phones", "many", "distract", "students."], words);
    expect(grade.correct).toBe(false);
    expect(grade.placed).toEqual([true, false, false, true]);
  });
  test("is wrong when words are missing", () => {
    expect(gradeOrder(["phones", "distract"], words).correct).toBe(false);
  });
});

describe("points", () => {
  test("full, then half, then nothing", () => {
    expect([1, 2, 3].map(attemptPoints)).toEqual([10, 5, 0]);
  });
  test("a hint costs points but never the whole item", () => {
    expect(itemPoints(1, 0)).toBe(10);
    expect(itemPoints(1, 2)).toBe(6);
    expect(itemPoints(2, 3)).toBe(1);
    expect(itemPoints(3, 0)).toBe(0);
  });
  test("blanks share the item's points", () => {
    expect(fillPoints([1, 1], 0)).toBe(10);
    expect(fillPoints([1, 2], 0)).toBe(8);
    expect(fillPoints([1, 99], 0)).toBe(5);
    expect(fillPoints([99, 99], 1)).toBe(0);
  });
  test("stars and percentages", () => {
    expect(percentOf(75, 100)).toBe(75);
    expect(percentOf(5, 0)).toBe(0);
    expect([95, 75, 50, 10].map(starsFor)).toEqual([3, 2, 1, 0]);
  });
  test("streak bonus starts at three in a row and is capped", () => {
    expect([2, 3, 4, 20].map(streakBonus)).toEqual([0, 1, 2, 5]);
  });
  test("ranks follow XP", () => {
    expect(rankFor(0).title).toBe("Rookie Speaker");
    expect(rankFor(60).title).toBe("Chatty Challenger");
    expect(rankFor(280).title).toBe("Oral Exam Hero");
    expect(rankFor(1200)).toMatchObject({ title: "Diamond Dialogue Master", next: null });
    // The last stretch is long on purpose: a great full pass earns ~500-700 XP.
    expect(rankFor(999)).toMatchObject({ title: "Golden Orator", next: 1200 });
  });
});

describe("hints", () => {
  test("a blank hint gives its first letter and length, not the word", () => {
    expect(blankHint("concentration")).toBe("Starts with “c” and has 13 letters.");
  });
  test("a scramble hint reveals a few more words each time but never the whole sentence", () => {
    const words = ["phones", "distract", "many", "students."];
    expect(orderHint(words, 1)).toContain("“phones”");
    expect(orderHint(words, 3)).toContain("“phones distract many”");
    expect(orderHint(words, 3)).not.toContain("students");
  });
});

describe("estimateSegments", () => {
  test("splits the duration by text length and covers it all", () => {
    const segments = estimateSegments([{ text: "aaaa" }, { text: "aaaaaaaa" }], 12);
    expect(segments).toEqual([
      { start: 0, end: 4 },
      { start: 4, end: 12 },
    ]);
  });
});

describe("addXp", () => {
  test("adds each run's XP to the saved total", () => {
    expect(addXp(undefined, 12)).toBe(12);
    expect(addXp(12, 8)).toBe(20);
  });
  test("clamps a run's contribution and tolerates junk", () => {
    expect(addXp(10, 9999)).toBe(10 + 5000);
    expect(addXp(10, -5)).toBe(10);
    expect(addXp(10, 7.6)).toBe(18);
  });
});

describe("mergeBestScore", () => {
  test("stores a first score", () => {
    const { scores, isBest } = mergeBestScore(undefined, "blanks", 15, 20, "now");
    expect(isBest).toBe(true);
    expect(scores.blanks).toEqual({ percent: 75, points: 15, max: 20, stars: 2, playedAt: "now" });
  });
  test("keeps a better earlier score", () => {
    const first = mergeBestScore(undefined, "blanks", 18, 20).scores;
    const { scores, isBest } = mergeBestScore(first, "blanks", 10, 20);
    expect(isBest).toBe(false);
    expect(scores.blanks?.percent).toBe(90);
  });
  test("replaces a worse one and leaves other exercises alone", () => {
    const first = {
      ...mergeBestScore(undefined, "blanks", 10, 20).scores,
      ...mergeBestScore(undefined, "matching", 20, 20).scores,
    };
    const { scores } = mergeBestScore(first, "blanks", 20, 20);
    expect(scores.blanks?.percent).toBe(100);
    expect(scores.matching?.percent).toBe(100);
  });
});
