import { describe, expect, test } from "vitest";
import { coachRequestSchema, describeCoachItem, type CoachRequest } from "@/lib/worksheet/coach";
import type { DialogueItem, LearningNotes, Worksheet } from "@/types";

const ITEMS: DialogueItem[] = [
  { speaker: "Candidate A", text: "I believe a ban would improve concentration." },
  { speaker: "Candidate B", text: "Yes, but it is hard." },
];
const NOTES: LearningNotes = {
  ideas: "",
  language: "",
  communication_strategies: "<strong>Agreeing</strong><br>• Show you agree<br><em>Yes, but it is hard.</em>",
};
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
      { strategy: "Agreeing", example: "Yes, but it is hard.", speaker: "Candidate B" },
      { strategy: "Asking", example: "What do you think?", speaker: null },
    ],
    order: [1, 0],
  },
};

const base = {
  sessionId: "8a1c6a37-8f0b-4a37-9a33-2f4e5a3b1c11",
  level: "original",
  mode: "feedback",
} as const;

const request = (extra: Partial<CoachRequest> & Pick<CoachRequest, "kind" | "ref" | "answer">) =>
  ({ ...base, ...extra }) as CoachRequest;

describe("describeCoachItem", () => {
  test("a blank turn: sentence with gaps, answers from the server's copy", () => {
    const item = describeCoachItem(request({ kind: "blank", ref: { turn: 0 }, answer: ["ben", "improve"] }), ITEMS, NOTES, WORKSHEET);
    expect(item?.task).toContain("I believe a ____ would ____ concentration.");
    expect(item?.correctAnswer).toBe("ban, improve");
    expect(item?.studentAnswer).toBe("ben, improve");
    expect(item?.context).toContain("Yes, but it is hard.");
  });

  test("a turn with no blanks, or out of range, is refused", () => {
    expect(describeCoachItem(request({ kind: "blank", ref: { turn: 1 }, answer: [] }), ITEMS, NOTES, WORKSHEET)).toBeNull();
    expect(describeCoachItem(request({ kind: "blank", ref: { turn: 9 }, answer: [] }), ITEMS, NOTES, WORKSHEET)).toBeNull();
  });

  test("a scramble: the right sentence and the order the student made", () => {
    const item = describeCoachItem(
      request({ kind: "scramble", ref: { prompt: 0, idea: 0, sentence: 0 }, answer: ["many", "phones"] }),
      ITEMS, NOTES, WORKSHEET
    );
    expect(item?.correctAnswer).toBe("Phones distract many students.");
    expect(item?.studentAnswer).toBe("many phones");
    expect(item?.context).toContain("手機令學生分心");
  });

  test("a kind that does not match the stored sentence is refused", () => {
    expect(
      describeCoachItem(request({ kind: "translate", ref: { prompt: 0, idea: 0, sentence: 0 }, answer: [] }), ITEMS, NOTES, WORKSHEET)
    ).toBeNull();
  });

  test("a translation: its blanks", () => {
    const item = describeCoachItem(
      request({ kind: "translate", ref: { prompt: 0, idea: 0, sentence: 1 }, answer: ["improve", "focus"] }),
      ITEMS, NOTES, WORKSHEET
    );
    expect(item?.correctAnswer).toBe("improves, concentration");
  });

  test("a translation: words accepted in place of the worksheet's are passed on as alternatives", () => {
    const item = describeCoachItem(
      request({
        kind: "translate",
        ref: { prompt: 0, idea: 0, sentence: 1 },
        answer: ["improves", "focus"],
        alternatives: [1, 7],
      }),
      ITEMS, NOTES, WORKSHEET
    );
    expect(item?.acceptedAlternatives).toBe('blank 2: "focus" instead of "concentration"');
  });

  test("a match: names what the chosen example actually shows", () => {
    const item = describeCoachItem(request({ kind: "match", ref: { pair: 0 }, answer: ["1"] }), ITEMS, NOTES, WORKSHEET);
    expect(item?.correctAnswer).toContain("Yes, but it is hard.");
    expect(item?.studentAnswer).toContain("What do you think?");
    expect(item?.studentAnswer).toContain("Asking");
    expect(item?.context).toContain("Show you agree");
  });

  test("an unknown pair is refused", () => {
    expect(describeCoachItem(request({ kind: "match", ref: { pair: 7 }, answer: [] }), ITEMS, NOTES, WORKSHEET)).toBeNull();
  });
});

describe("coachRequestSchema", () => {
  test("accepts a well-formed request and rejects junk", () => {
    expect(coachRequestSchema.safeParse({ ...base, kind: "blank", ref: { turn: 0 }, answer: ["a"] }).success).toBe(true);
    expect(coachRequestSchema.safeParse({ ...base, kind: "x", ref: {}, answer: [] }).success).toBe(false);
    expect(coachRequestSchema.safeParse({ ...base, kind: "blank", ref: {}, answer: [], hintLevel: 9 }).success).toBe(false);
  });
});
