import { describe, expect, test } from "vitest";
import {
  buildWorksheet,
  pickBlankIndexes,
  scrambleSentence,
  splitAtBlanks,
  tokenize,
  type WorksheetDraft,
} from "@/lib/worksheet/build";
import type { DialogueItem } from "@/types";

const TEXT = "I believe a ban would improve concentration, because phones distract students.";

describe("pickBlankIndexes", () => {
  test("blanks the suggested words, in order, one token each", () => {
    const indexes = pickBlankIndexes(TEXT, ["ban", "concentration", "distract"]);
    const words = tokenize(TEXT);
    expect(indexes.map((i) => words[i].word)).toEqual(["ban", "concentration", "distract"]);
  });

  test("ignores words that are not in the turn and function words, then tops up", () => {
    const indexes = pickBlankIndexes(TEXT, ["elephant", "the"]);
    expect(indexes).toHaveLength(2);
    const words = tokenize(TEXT);
    for (const i of indexes) expect(words[i].word.length).toBeGreaterThanOrEqual(3);
  });

  test("never exceeds three blanks", () => {
    expect(pickBlankIndexes(TEXT, ["ban", "improve", "concentration", "phones", "students"])).toHaveLength(3);
  });

  test("keeps consecutive words consecutive", () => {
    const indexes = pickBlankIndexes(TEXT, ["improve", "concentration", "phones"]);
    expect(indexes[1] - indexes[0]).toBe(1);
  });

  test("does not blank the same occurrence twice", () => {
    const indexes = pickBlankIndexes("Phones are phones.", ["phones", "phones"]);
    expect(new Set(indexes).size).toBe(indexes.length);
  });
});

describe("splitAtBlanks", () => {
  test("keeps punctuation outside the blanks and rebuilds the text", () => {
    const parts = splitAtBlanks(TEXT, pickBlankIndexes(TEXT, ["concentration"]));
    expect(parts.map((p) => p.text).join("")).toBe(TEXT);
    expect(parts.filter((p) => p.blank).map((p) => p.text)).toContain("concentration");
    expect(parts.find((p) => p.text.includes(","))?.blank).toBe(false);
  });
});

describe("scrambleSentence", () => {
  test("uses the same words in a different order, deterministically", () => {
    const sentence = "A ban would improve concentration in class.";
    const first = scrambleSentence(sentence, "k");
    expect(first).toEqual(scrambleSentence(sentence, "k"));
    expect([...first].sort()).toEqual(
      sentence.split(" ").map((w, i) => (i === 0 ? w.toLowerCase() : w)).sort()
    );
    expect(first.join(" ")).not.toBe(sentence.replace(/^A/, "a"));
  });
});

const ITEMS: DialogueItem[] = [
  { speaker: "Candidate A", text: TEXT },
  { speaker: "Candidate B", text: "That is a fair point, but teachers should set clear rules." },
];

const DRAFT: WorksheetDraft = {
  blanks: [["ban", "improve"], []],
  prompts: [
    {
      prompt: "Should phones be banned?",
      ideas: [
        {
          sentences: [
            {
              kind: "translate",
              english: "Phones can be useful tools for learning.",
              chinese: "手機是有用的學習工具。",
              blankWords: ["useful", "tools"],
            },
            { kind: "scramble", english: "Too short", chinese: "太短", blankWords: [] },
          ],
        },
      ],
    },
  ],
  matching: [
    { strategy: "Conceding (承認)", example: "That is a fair point", speaker: "Candidate B" },
    { strategy: "Conceding (承認)", example: "duplicate", speaker: "Candidate B" },
    { strategy: "Suggesting (建議)", example: "teachers should set clear rules", speaker: "Candidate B" },
    { strategy: "Opening (開場)", example: "I believe a ban would improve concentration", speaker: "Candidate A" },
  ],
};

describe("buildWorksheet", () => {
  test("gives every turn 2-3 blanks, drops unusable sentences and duplicate strategies", () => {
    const ws = buildWorksheet(ITEMS, DRAFT, "simpler");
    expect(ws.level).toBe("simpler");
    for (const blanks of ws.blanks) {
      expect(blanks.length).toBeGreaterThanOrEqual(2);
      expect(blanks.length).toBeLessThanOrEqual(3);
    }
    expect(ws.prompts[0].ideas[0].sentences).toHaveLength(1);
    expect(ws.matching.pairs).toHaveLength(3);
  });

  test("shuffles the examples so that none is level with its strategy", () => {
    const { order } = buildWorksheet(ITEMS, DRAFT, "original").matching;
    expect([...order].sort()).toEqual([0, 1, 2]);
    order.forEach((pair, row) => expect(pair).not.toBe(row));
  });

  test("does not repeat the same answer pattern from one worksheet to the next", () => {
    const draft: WorksheetDraft = {
      ...DRAFT,
      matching: Array.from({ length: 8 }, (_, i) => ({
        strategy: `Strategy ${i}`,
        example: `Example ${i}`,
        speaker: "Candidate A",
      })),
    };
    const patterns = new Set(
      Array.from({ length: 10 }, () =>
        buildWorksheet(ITEMS, draft, "original").matching.order.join(",")
      )
    );
    expect(patterns.size).toBeGreaterThan(5);
  });

  test("fails when there is nothing to build exercises from", () => {
    expect(() => buildWorksheet(ITEMS, { ...DRAFT, matching: [] }, "original")).toThrow();
  });
});
