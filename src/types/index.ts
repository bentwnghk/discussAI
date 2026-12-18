export const SPEAKER_COLORS: Record<string, string> = {
  "Candidate A": "bg-blue-50 dark:bg-blue-950 border-l-blue-400",
  "Candidate B": "bg-yellow-50 dark:bg-yellow-950 border-l-yellow-400",
  "Candidate C": "bg-green-50 dark:bg-green-950 border-l-green-400",
  "Candidate D": "bg-pink-50 dark:bg-pink-950 border-l-pink-400",
  "Speaker": "bg-indigo-50 dark:bg-indigo-950 border-l-indigo-400",
};

export const SPEAKER_COLORS_HEX: Record<string, string> = {
  "Candidate A": "#E3F2FD",
  "Candidate B": "#FFFDE7",
  "Candidate C": "#E8F5E8",
  "Candidate D": "#FDECEA",
};

export type Speaker = "Candidate A" | "Candidate B" | "Candidate C" | "Candidate D";

export type DialogueMode = "Normal" | "Deeper";
export type InputMethod = "Upload Files" | "Enter Topic";
export type SessionType = "discussion" | "response";
export type VoiceOption = string;

export type AdjustLevel = "simpler" | "advanced";
export type ContentLevel = "original" | AdjustLevel;

export interface DialogueItem {
  text: string;
  speaker: Speaker | "Speaker";
}

export interface LearningNotes {
  ideas: string;
  language: string;
  communication_strategies: string;
}

export interface AdjustedVersion {
  level: AdjustLevel;
  transcript: DialogueItem[];
  learningNotes: LearningNotes;
  audioUrl: string | null;
  charactersCount: number;
  createdAt: string;
}

export type AdjustedVersions = Partial<Record<AdjustLevel, AdjustedVersion>>;

export type WorksheetExercise = "blanks" | "scramble" | "matching";

export type WorksheetSentence =
  | { kind: "scramble"; english: string; chinese: string; scrambled: string[] }
  | { kind: "translate"; english: string; chinese: string; blanks: number[] };

/** Sentences of one idea for a prompt in the Ideas section. */
export interface WorksheetIdea {
  sentences: WorksheetSentence[];
}

export interface WorksheetPrompt {
  prompt: string;
  ideas: WorksheetIdea[];
}

export interface WorksheetMatch {
  strategy: string;
  example: string;
  speaker: string | null;
}

/**
 * A worksheet for one version of a session. Holds the answers for every
 * exercise: which ones go into the Word file is chosen when downloading.
 */
export interface Worksheet {
  level: ContentLevel;
  createdAt: string;
  /** Best result of each exercise played online; a new worksheet starts without. */
  scores?: PracticeScores;
  /** XP earned online, kept across visits; a new worksheet starts at 0. */
  xp?: number;
  /** Where the student stopped in each exercise, so they can pick up again. */
  runs?: PracticeRuns;
  /** Per transcript turn, the indexes of the words to blank out (see `tokenize`). */
  blanks: number[][];
  prompts: WorksheetPrompt[];
  matching: {
    pairs: WorksheetMatch[];
    /** order[row] = index of the pair whose example is printed in that row. */
    order: number[];
  };
}

export type Worksheets = Partial<Record<ContentLevel, Worksheet>>;

/** The best result of one online exercise. */
export interface PracticeScore {
  /** Points earned out of the points available, as a whole percentage. */
  percent: number;
  points: number;
  max: number;
  stars: 0 | 1 | 2 | 3;
  playedAt: string;
}

export type PracticeScores = Partial<Record<WorksheetExercise, PracticeScore>>;

/** What one item of a paused run looked like when the student left. */
export interface PracticeItemState {
  /** Typed answers (fill in the blanks, translation) or placed tile indexes (scramble). */
  values?: string[];
  /** Blank positions already graded right. */
  locked?: boolean[];
  /** The per-blank result of the last check. */
  verdicts?: ("correct" | "almost" | "wrong" | "empty" | null)[];
  /** The attempt (1-based) each blank was solved at; 0 means still open. */
  solvedAt?: number[];
  /** Tries used on the item so far. */
  attempt?: number;
  hints?: number;
  /** Scramble: the sentence built so far, as tile indexes. */
  order?: number[];
  /** Scramble: per-position correctness of the last check. */
  placedOk?: boolean[];
  /** Matching: progress per strategy. */
  pairs?: { attempts: number; hints: number; status: "open" | "right" | "revealed"; points: number }[];
  /** Matching: the strategy the student had selected. */
  picked?: number;
  /** Set on a finished item that is waiting for "Next". */
  outcome?: { points: number; solved: boolean } | null;
}

/** A paused run: the position and points the student left off at. */
export interface PracticeRun {
  /** Item position in the run; for matching, the number of strategies settled. */
  index: number;
  points: number;
  bonusXp: number;
  streak: number;
  bestStreak: number;
  /** The item in progress, or its finished state waiting for "Next"; null between items. */
  item: PracticeItemState | null;
  savedAt: string;
}

export type PracticeRuns = Partial<Record<WorksheetExercise, PracticeRun>>;

/** A saved session as the admin practice report reads it: who owns it, and its worksheets. */
export interface PracticeReportSource {
  id: string;
  title: string;
  sessionType: string;
  userId: string;
  userName: string | null;
  email: string | null;
  /** The raw `worksheets` column; checked field by field before anything is reported. */
  worksheets: unknown;
  practiceCreditsUsed: number;
}

/**
 * One session version's worksheet as the admin practice report sees it: the
 * best scores, the XP and the paused runs, never the exercises or their answers.
 */
export interface PracticeReportWorksheet {
  sessionId: string;
  title: string;
  sessionType: SessionType;
  userId: string;
  userName: string | null;
  email: string | null;
  level: ContentLevel;
  /** When the worksheet was created. */
  createdAt: string;
  /** XP earned on it online, including what runs left part-way have banked (as the hub's rank bar counts it). */
  xp: number;
  /** Best result of each exercise finished so far; empty until one is. */
  scores: PracticeScores;
  /** Exercises left part-way, and when the run was last saved. */
  paused: { exercise: WorksheetExercise; savedAt: string | null }[];
  /** Credits the practice tutor cost on the whole session. */
  practiceCreditsUsed: number;
}

/** A user in the practice report's scope, so the browser can filter by class or audience. */
export interface PracticeReportUser {
  id: string;
  name: string | null;
  email: string | null;
  role: string;
  schoolId: string | null;
  /** Every class the user is in or teaches, so one pick narrows their rows. */
  classes: { id: string; name: string }[];
}

/** What `/api/admin/practice` sends: who is in scope, and every stored worksheet, without its answers. */
export interface PracticeReport {
  users: PracticeReportUser[];
  worksheets: PracticeReportWorksheet[];
}

/** What the history page needs to know about a stored worksheet. */
export type WorksheetSummaries = Partial<
  Record<ContentLevel, { createdAt: string; scores?: PracticeScores; xp?: number }>
>;

export interface AdjustResponse {
  items: DialogueItem[];
  learningNotes: LearningNotes;
  charactersCount: number;
  generationId: string | null;
  usedOwnApiKey: boolean;
  creditsConsumed: number;
}

export interface Dialogue {
  scratchpad: string;
  topic: string | null;
  dialogue: DialogueItem[];
  learning_notes: LearningNotes;
}

export interface DiscussionSession {
  id: string;
  userId: string;
  title: string;
  sessionType: SessionType;
  dialogueMode: DialogueMode;
  inputMethod: InputMethod;
  inputText: string | null;
  transcript: DialogueItem[];
  learningNotes: LearningNotes;
  audioUrl: string | null;
  accessCode: string | null;
  charactersCount: number;
  ttsCostHKD: number;
  usedOwnApiKey: boolean;
  createdAt: Date;
}

/**
 * Lightweight projection of a saved session: everything the history list
 * renders, without the large text/JSONB columns (inputText, transcript,
 * learningNotes, adjustedVersions) that only the detail page needs.
 */
export interface SessionSummary {
  id: string;
  title: string;
  sessionType: SessionType;
  dialogueMode: string;
  inputMethod: string;
  charactersCount: number;
  ttsCostHKD: number;
  usedOwnApiKey: boolean;
  creditsUsed: number | null;
  adjustmentsCreditsUsed: number;
  /** Credits spent on listen-aloud clicks in the study notes. */
  playbackCreditsUsed: number;
  /** Credits spent on the online practice tutor (hints, feedback, answer checks). */
  practiceCreditsUsed: number;
  lastAdjustedAt: string | null;
  createdAt: string;
}

/**
 * A saved session with its full content, as shown on the session detail page:
 * {@link SessionSummary} plus the large text/JSONB columns and a few derived
 * values.
 */
export interface SessionDetail extends SessionSummary {
  inputText: string | null;
  transcript: DialogueItem[];
  learningNotes: LearningNotes;
  audioUrl: string | null;
  ttsVoice: string | null;
  adjustedVersions: AdjustedVersions | null;
  worksheets: WorksheetSummaries;
  accessCode: string | null;
  /** Set on a copy kept from /listen: its teacher copy needs the source's answers code. */
  sourceSessionId: string | null;
  /** Cost of the original generation: the recorded cost, or today's default. */
  generationCost: number;
  /** generationCost plus every level adjustment, listen-aloud click and practice tutor call. */
  totalCreditsUsed: number;
  audioExpiresAt: string | null;
  /** Versions whose audio file is gone: Listen & Fill has nothing to play for them. */
  levelsWithoutAudio: ContentLevel[];
}

export interface GenerateRequest {
  inputMethod: InputMethod;
  dialogueMode: DialogueMode;
  text: string;
  apiKey?: string;
}

export interface GenerateResponse {
  dialogue: DialogueItem[];
  learningNotes: LearningNotes;
  scratchpad: string;
  charactersCount: number;
  ttsCostHKD: number;
  title: string;
  extractedText: string;
  generationId: string | null;
  usedOwnApiKey: boolean;
  creditsConsumed: number;
}

export interface RespondResponse {
  response: DialogueItem[];
  learningNotes: LearningNotes;
  scratchpad: string;
  charactersCount: number;
  ttsCostHKD: number;
  title: string;
  extractedText: string;
  generationId: string | null;
  usedOwnApiKey: boolean;
  creditsConsumed: number;
}

export interface PrepareResponse {
  questions: string[] | null;
  extractedText: string;
}

export interface TTSRequest {
  text: string;
  voice: string;
  apiKey?: string;
}

export type WizardKind = "discussion" | "response";

export interface WizardPrompt {
  prompt: string;
  hints: string[];
}

export interface WizardPromptsResponse {
  topic: string;
  context: string;
  prompts: WizardPrompt[];
  extractedText: string;
}

export interface StudentIdea {
  prompt: string;
  idea: string;
}
