import { z } from "zod";
import { htmlToText, splitAtBlanks } from "@/lib/worksheet/build";
import { buildMatching, buildSentences } from "@/lib/worksheet/practice";
import type { DialogueItem, LearningNotes, Worksheet } from "@/types";

export const coachRequestSchema = z.object({
  sessionId: z.uuid(),
  level: z.enum(["original", "simpler", "advanced"]),
  mode: z.enum(["hint", "feedback"]),
  kind: z.enum(["blank", "scramble", "translate", "match"]),
  /** blank: `turn`. scramble/translate: `prompt`, `idea`, `sentence`. match: `pair`. */
  ref: z.object({
    turn: z.number().int().min(0).optional(),
    prompt: z.number().int().min(0).optional(),
    idea: z.number().int().min(0).optional(),
    sentence: z.number().int().min(0).optional(),
    pair: z.number().int().min(0).optional(),
  }),
  /**
   * blank / translate: the words typed. scramble: the words in the order given.
   * match: the pair number of the example the student chose.
   */
  answer: z.array(z.string().max(300)).max(60),
  /** feedback: whether the answer was right, and whether this was the last try. */
  correct: z.boolean().optional(),
  final: z.boolean().optional(),
  /** translate: 0-based blanks whose word differs from the worksheet's but was accepted as right. */
  alternatives: z.array(z.number().int().min(0).max(59)).max(60).optional(),
  /** hint: how many hints this item has had, this one included. */
  hintLevel: z.number().int().min(1).max(3).optional(),
});

export type CoachRequest = z.infer<typeof coachRequestSchema>;

export interface CoachItem {
  exercise: string;
  /** What the student was asked to do. */
  task: string;
  /** Background for the model: the surrounding turns, the notes on a strategy. */
  context: string;
  /** The right answer, which the model may state only after the last try. */
  correctAnswer: string;
  /** What the student answered; empty before the first try. */
  studentAnswer: string;
  /** Words the student chose that differ from the worksheet's but were accepted as right. */
  acceptedAlternatives?: string;
}

const MAX_NOTES = 2500;

const withBlanks = (parts: { text: string; blank: boolean }[]) =>
  parts.map((part) => (part.blank ? "____" : part.text)).join("");

/** The item a coach request is about, or null when it points at nothing in the worksheet. */
export function describeCoachItem(
  request: CoachRequest,
  items: DialogueItem[],
  notes: LearningNotes,
  worksheet: Worksheet
): CoachItem | null {
  const { kind, ref, answer } = request;

  if (kind === "blank") {
    const turn = ref.turn;
    if (turn === undefined || !items[turn]) return null;
    const parts = splitAtBlanks(items[turn].text, worksheet.blanks[turn] ?? []);
    const words = parts.filter((part) => part.blank).map((part) => part.text);
    if (words.length === 0) return null;
    const around = [turn - 1, turn + 1]
      .filter((i) => items[i])
      .map((i) => `[${items[i].speaker}] ${items[i].text}`)
      .join("\n");
    return {
      exercise: "Fill in the blanks while listening to the discussion",
      task: `The student hears ${items[turn].speaker} say this and types the missing words, in order: "${withBlanks(parts)}"`,
      context: `Full sentence: "${items[turn].text}"${around ? `\nNeighbouring turns:\n${around}` : ""}`,
      correctAnswer: words.join(", "),
      studentAnswer: answer.join(", "),
    };
  }

  if (kind === "scramble" || kind === "translate") {
    const found = buildSentences(worksheet).find(
      (s) =>
        s.promptIndex === ref.prompt && s.ideaIndex === ref.idea && s.sentenceIndex === ref.sentence
    );
    if (!found || found.kind !== kind) return null;
    const context = `Discussion question: "${found.prompt}"\nChinese meaning: ${found.chinese}`;
    if (kind === "scramble") {
      return {
        exercise: "Word scramble: put the words in the right order",
        task: `The student drags these words into order: ${found.tiles.join(" / ")}`,
        context,
        correctAnswer: found.english,
        studentAnswer: answer.join(" "),
      };
    }
    const accepted = [...new Set(request.alternatives ?? [])]
      .filter((i) => i < found.answers.length && answer[i]?.trim())
      .sort((a, b) => a - b)
      .map((i) => `blank ${i + 1}: "${answer[i].trim()}" instead of "${found.answers[i]}"`);
    return {
      exercise: "Translation: fill the blanks of the English sentence",
      task: `The student reads the Chinese sentence and types the missing words, in order, into: "${withBlanks(found.parts)}"`,
      context,
      correctAnswer: found.answers.join(", "),
      studentAnswer: answer.join(", "),
      ...(accepted.length > 0 ? { acceptedAlternatives: accepted.join("; ") } : {}),
    };
  }

  const { strategies, examples } = buildMatching(worksheet);
  const pair = strategies.find((s) => s.id === ref.pair);
  if (!pair) return null;
  const chosen = answer.length > 0 ? examples.find((e) => String(e.id) === answer[0]) : undefined;
  const strategyNotes = htmlToText(notes.communication_strategies).slice(0, MAX_NOTES);
  return {
    exercise: "Matching communication strategies with examples from the discussion",
    task: `The student matches the strategy "${pair.strategy}" with the example that shows it. The examples on offer: ${examples
      .map((e) => `"${e.example}"`)
      .join(" | ")}`,
    context: `Study notes on communication strategies:\n${strategyNotes}`,
    correctAnswer: `"${pair.example}"${pair.speaker ? ` (said by ${pair.speaker})` : ""}`,
    studentAnswer: chosen
      ? `"${chosen.example}" (which actually shows the strategy "${chosen.strategy}")`
      : "",
  };
}
