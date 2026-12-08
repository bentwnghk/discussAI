import { pickBlankIndexes } from "@/lib/worksheet/build";
import { buildBlankTurns, buildMatching, buildSentences, rankFor } from "@/lib/worksheet/practice";
import type {
  DialogueItem,
  Worksheet,
  WorksheetExercise,
  WorksheetMatch,
  WorksheetPrompt,
  WorksheetSentence,
} from "@/types";

/**
 * One sample session that every landing-page mockup is cut from: a group
 * discussion, the worksheet stored for it, and the practice report a teacher
 * would see. The worksheet is a real `Worksheet`, and what the mockups show is
 * derived with the app's own builders, so blanks land where real ones do.
 */

export const SAMPLE_TITLE = "Should mobile phones be banned on campus?";
export const SAMPLE_TOPIC = "Your school is planning to ban mobile phones on campus.";
export const SAMPLE_CODE = "A7K2Q9";

/* Discussion -------------------------------------------------------------- */

interface SampleTurn {
  speaker: DialogueItem["speaker"];
  text: string;
  /** Key content words to blank out, as the worksheet prompt asks the model for them. */
  blanks: string[];
}

const TURNS: SampleTurn[] = [
  {
    speaker: "Candidate A",
    text: "Good morning, everyone. Today we're discussing whether the school should ban phones on campus. To begin with, I believe a ban would help us concentrate in lessons.",
    blanks: ["discussing", "concentrate"],
  },
  {
    speaker: "Candidate B",
    text: "That's a good point, and I'd go further. Many of us check messages every few minutes, which makes it hard to follow the teacher.",
    blanks: ["check", "messages", "minutes"],
  },
  {
    speaker: "Candidate C",
    text: "That's a fair point, although a total ban could backfire. If students can't reach their parents in an emergency, many will simply sneak a phone in instead.",
    blanks: ["backfire", "reach", "sneak"],
  },
  {
    speaker: "Candidate D",
    text: "I agree with Candidate C. Surely the aim is to encourage responsible use, rather than punishing everyone for the actions of a few.",
    blanks: ["encourage", "responsible", "punishing"],
  },
  {
    speaker: "Candidate A",
    text: "That's true. Perhaps the school could allow phones on campus, but require everyone to keep them in a locker during lessons. What do you all think?",
    blanks: ["allow", "require", "locker"],
  },
  {
    speaker: "Candidate B",
    text: "I like that idea. It strikes a balance between convenience and discipline, and students could still use their phones at lunchtime.",
    blanks: ["strikes", "balance", "lunchtime"],
  },
  {
    speaker: "Candidate C",
    text: "Building on that, the school could also introduce phone-free zones, such as the library, where silence really matters.",
    blanks: ["introduce", "phone-free", "silence"],
  },
  {
    speaker: "Candidate D",
    text: "So, to sum up, most of us agree that a complete ban goes too far. Lockers seem to be a more practical solution, so shall we move on?",
    blanks: ["complete", "practical", "solution"],
  },
];

export const SAMPLE_ITEMS: DialogueItem[] = TURNS.map(({ speaker, text }) => ({ speaker, text }));

/** The turn the mockups single out: its key words are blanked on the worksheet and rebuilt on the phone. */
export const KEY_TURN = 2;

/* Worksheet --------------------------------------------------------------- */

/** A translation item: the Chinese to translate, with these content words blanked in the English. */
function translate(english: string, chinese: string, blankWords: string[]): WorksheetSentence {
  return { kind: "translate", english, chinese, blanks: pickBlankIndexes(english, blankWords, { min: 2, max: 4 }) };
}

/** A scramble item: the words as the student is handed them, which must not already be in order. */
function scramble(english: string, chinese: string, scrambled: string[]): WorksheetSentence {
  return { kind: "scramble", english, chinese, scrambled };
}

const PROMPTS: WorksheetPrompt[] = [
  {
    prompt: "Why could banning phones be a good idea?",
    ideas: [
      {
        sentences: [
          scramble(
            "A ban would help us concentrate in lessons.",
            "禁令有助我們上課時集中精神。",
            ["concentrate", "a", "in", "help", "lessons.", "ban", "us", "would"]
          ),
          translate(
            "Many of us check messages every few minutes during lessons.",
            "我們許多人在課堂上每隔幾分鐘便查看一次訊息。",
            ["check", "messages", "minutes"]
          ),
        ],
      },
      {
        sentences: [
          translate(
            "Phones are a constant distraction, which makes it hard to follow the teacher.",
            "手機不斷令人分心，使我們難以跟上老師的講解。",
            ["constant", "distraction", "hard"]
          ),
          scramble(
            "We should respect our teachers and pay attention in class.",
            "我們應該尊重老師，在上課時留心聽講。",
            ["attention", "teachers", "our", "in", "pay", "we", "class.", "should", "and", "respect"]
          ),
        ],
      },
    ],
  },
  {
    prompt: "What problems could the policy cause?",
    ideas: [
      {
        sentences: [
          // The line the hero follows from the transcript to the worksheet to the phone.
          scramble("A total ban could backfire.", "全面禁令可能會適得其反。", ["backfire.", "could", "total", "ban", "a"]),
          translate(
            "Students may need to contact their parents in an emergency.",
            "學生在緊急情況下可能需要聯絡家長。",
            ["contact", "parents", "emergency"]
          ),
        ],
      },
    ],
  },
];

/** Strategies as the study notes name them, each with a line a candidate really says above. */
const PAIRS: WorksheetMatch[] = [
  {
    strategy: "Initiating discussion",
    example: "Good morning, everyone. Today we're discussing whether the school should ban phones on campus.",
    speaker: "Candidate A",
  },
  {
    strategy: "Responding and agreeing/disagreeing",
    example: "I agree with Candidate C.",
    speaker: "Candidate D",
  },
  {
    strategy: "Building on others' ideas",
    example: "Building on that, the school could also introduce phone-free zones, such as the library.",
    speaker: "Candidate C",
  },
  {
    strategy: "Maintaining discussion",
    example: "What do you all think?",
    speaker: "Candidate A",
  },
  {
    strategy: "Elaborating with examples",
    example: "Many of us check messages every few minutes, which makes it hard to follow the teacher.",
    speaker: "Candidate B",
  },
  {
    strategy: "Summarizing",
    example: "So, to sum up, most of us agree that a complete ban goes too far.",
    speaker: "Candidate D",
  },
];

export const SAMPLE_WORKSHEET: Worksheet = {
  level: "original",
  createdAt: "2026-12-05T09:30:00.000Z",
  // The app's own picker: the suggested words where they really occur in each turn.
  blanks: TURNS.map((turn) => pickBlankIndexes(turn.text, turn.blanks)),
  prompts: PROMPTS,
  matching: {
    pairs: PAIRS,
    // The shuffled column the student sees: A is pair 4, B is pair 0, and so on.
    order: [4, 0, 5, 2, 1, 3],
  },
};

/** The turns with blanks, in the order Listen & Fill plays them. */
export const BLANK_TURNS = buildBlankTurns(SAMPLE_ITEMS, SAMPLE_WORKSHEET);
/** Every sentence, in the order of the printed exercise. */
export const PRACTICE_SENTENCES = buildSentences(SAMPLE_WORKSHEET);
/** The matching column as printed and as played online. */
export const MATCHING = buildMatching(SAMPLE_WORKSHEET);

/** Marks printed at the head of each exercise, counted the way the Word file counts them. */
export const PRINT_MARKS: Record<WorksheetExercise, number> = {
  blanks: SAMPLE_WORKSHEET.blanks.reduce((sum, turn) => sum + turn.length, 0),
  scramble: PROMPTS.reduce(
    (sum, prompt) =>
      sum +
      prompt.ideas.reduce(
        (ideaSum, idea) =>
          ideaSum +
          idea.sentences.reduce(
            (sentenceSum, sentence) => sentenceSum + (sentence.kind === "translate" ? sentence.blanks.length : 1),
            0
          ),
        0
      ),
    0
  ),
  matching: PAIRS.length,
};

/* Online practice --------------------------------------------------------- */

export const SAMPLE_XP = 196;
export const SAMPLE_STREAK = 3;

/** The student's best result on each game, as the hub and the report show it. */
export const SAMPLE_SCORES: Record<WorksheetExercise, { percent: number; points: number; max: number }> = {
  blanks: { percent: 100, points: BLANK_TURNS.length * 10, max: BLANK_TURNS.length * 10 },
  scramble: { percent: 83, points: 50, max: PRACTICE_SENTENCES.length * 10 },
  matching: { percent: 83, points: 5, max: MATCHING.strategies.length },
};

/* Practice report --------------------------------------------------------- */

export interface SampleStudent {
  name: string;
  email: string;
  /** Best result on each exercise; null where it has not been played. */
  byExercise: Record<WorksheetExercise, number | null>;
  average: number;
  xp: number;
  lastPlayed: string;
}

const STUDENTS: Omit<SampleStudent, "average">[] = [
  { name: "Ng Jun-hei", email: "junhei.ng@school.edu.hk", byExercise: { blanks: 84, scramble: 87, matching: 81 }, xp: 847, lastPlayed: "25 Nov 2026, 01:47 pm" },
  { name: "Chan Ka-yi", email: "kayi.chan@school.edu.hk", byExercise: { blanks: 78, scramble: 87, matching: 85 }, xp: 520, lastPlayed: "26 Nov 2026, 01:08 pm" },
  { name: "Wong Sze-ning", email: "sening.wong@school.edu.hk", byExercise: { blanks: 74, scramble: 86, matching: 86 }, xp: 451, lastPlayed: "19 Nov 2026, 06:58 pm" },
  { name: "Lam Tsz-ching", email: "tszching.lam@school.edu.hk", byExercise: { blanks: 67, scramble: 83, matching: 81 }, xp: 376, lastPlayed: "15 Nov 2026, 06:55 pm" },
  { name: "Chow Hiu-tung", email: "hiutung.chow@school.edu.hk", byExercise: { blanks: 68, scramble: 73, matching: 74 }, xp: 598, lastPlayed: "23 Nov 2026, 03:17 pm" },
  { name: "Lee Tai-man", email: "taiman.lee@school.edu.hk", byExercise: { blanks: 66, scramble: 60, matching: 81 }, xp: 336, lastPlayed: "5 Dec 2026, 07:51 pm" },
  { name: "Cheung Ho-yin", email: "hoyin.cheung@school.edu.hk", byExercise: { blanks: 65, scramble: 50, matching: 63 }, xp: 496, lastPlayed: "12 Nov 2026, 05:31 pm" },
  { name: "Tsang Yat-tong", email: "yatlong.tsang@school.edu.hk", byExercise: { blanks: 33, scramble: 28, matching: 41 }, xp: 249, lastPlayed: "16 Nov 2026, 06:02 pm" },
];

const averageOf = (byExercise: SampleStudent["byExercise"]): number => {
  const scores = Object.values(byExercise).filter((score): score is number => score !== null);
  return scores.length === 0 ? 0 : Math.round(scores.reduce((sum, score) => sum + score, 0) / scores.length);
};

/** Best first, by the average of their best scores. */
export const SAMPLE_STUDENTS: SampleStudent[] = STUDENTS.map((student) => ({
  ...student,
  average: averageOf(student.byExercise),
})).sort((a, b) => b.average - a.average || b.xp - a.xp);

export type Band = "needs" | "developing" | "good" | "excellent";

/** Share of best scores in each result band: per game, in game order, and overall. */
export const SAMPLE_BANDS: { byExercise: Record<Band, number>[]; overall: Record<Band, number> } = {
  byExercise: [
    { needs: 5, developing: 35, good: 45, excellent: 15 },
    { needs: 16, developing: 36, good: 37, excellent: 11 },
    { needs: 5, developing: 27, good: 54, excellent: 14 },
  ],
  overall: { needs: 8, developing: 33, good: 46, excellent: 13 },
};

export const SAMPLE_REPORT = {
  students: SAMPLE_STUDENTS.length,
  /** Students who have a worksheet but no score yet. */
  notStarted: 1,
  scores: 61,
  worksheets: 27,
  average: 70,
  excellent: 8,
  excellentRate: 13,
  xp: SAMPLE_STUDENTS.reduce((sum, student) => sum + student.xp, 0),
  inProgress: 9,
  /** Mean best score on each exercise, and how many scores it is the mean of. */
  averages: [
    { exercise: "blanks" as WorksheetExercise, average: 70, count: 20 },
    { exercise: "scramble" as WorksheetExercise, average: 68, count: 19 },
    { exercise: "matching" as WorksheetExercise, average: 73, count: 22 },
  ],
  updated: "08:00 pm",
};

/** The rank title the hub shows for a student's XP, from the app's own table. */
export const rankTitle = (xp: number): string => rankFor(xp).title;
