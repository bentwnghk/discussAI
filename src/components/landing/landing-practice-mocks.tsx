"use client";

import {
  Fragment,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type CSSProperties,
  type ReactNode,
  type RefObject,
} from "react";
import {
  ArrowLeft,
  BookOpen,
  CheckCircle2,
  ClipboardList,
  Download,
  Ear,
  FileText,
  Gamepad2,
  Lightbulb,
  MessageCircle,
  Pin,
  Play,
  Puzzle,
  RefreshCw,
  Shuffle,
  Sparkles,
  Star,
  Trophy,
  Undo2,
  Volume2,
  type LucideIcon,
} from "lucide-react";
import { englishStrategy, splitAtBlanks } from "@/lib/worksheet/build";
import { EXERCISE_LABELS, POINTS_PER_ITEM, blankHint, orderHint, percentOf, rankFor, starsFor, type PracticeSentence } from "@/lib/worksheet/practice";
import { cn, formatCredits } from "@/lib/utils";
import {
  ACCENTS,
  MockBlank,
  MockButton,
  MockFeedback,
  MockHintButton,
  MockScore,
  MockScoreChips,
  MockTile,
  PhoneFrame,
  SPEAKER_STYLE,
  listenUrl,
  mockApp,
  mockCard,
  mockCardTitle,
  useQr,
} from "@/components/landing/landing-mocks";
import {
  BLANK_TURNS,
  KEY_TURN,
  MATCHING,
  PRACTICE_SENTENCES,
  PRINT_MARKS,
  SAMPLE_CODE,
  SAMPLE_ITEMS,
  SAMPLE_SCORES,
  SAMPLE_STREAK,
  SAMPLE_TITLE,
  SAMPLE_WORKSHEET,
  SAMPLE_XP,
} from "@/components/landing/landing-sample";
import type { WorksheetExercise, WorksheetSentence } from "@/types";

/**
 * Mockups of the worksheet feature: the card it starts from, the three games
 * as they play on a phone, and the Word file it prints as. Sizes and wording
 * follow `worksheet-card.tsx`, `practice-game.tsx`, `exercises.tsx` and
 * `worksheet-docx.ts`.
 */

export const GAMES: WorksheetExercise[] = ["blanks", "scramble", "matching"];

/** A scramble as the online game hands it out: tiles, and the prompt above them. */
type ScrambleSentence = PracticeSentence & { kind: "scramble" };

const GAME: Record<WorksheetExercise, { icon: LucideIcon; blurb: string; unit: string; count: number }> = {
  blanks: {
    icon: Ear,
    blurb: "Listen to the discussion and catch the missing words",
    unit: "turns",
    count: BLANK_TURNS.length,
  },
  scramble: {
    icon: Shuffle,
    blurb: "Build sentences from tiles and translate from Chinese",
    unit: "sentences",
    count: PRACTICE_SENTENCES.length,
  },
  matching: {
    icon: Puzzle,
    blurb: "Match each strategy with what the speaker really said",
    unit: "pairs",
    count: MATCHING.strategies.length,
  },
};

/** The exercises as the Word file titles them. */
const PRINTED: Record<WorksheetExercise, { english: string; chinese: string }> = {
  blanks: { english: "Fill in the Blanks", chinese: "填充題" },
  scramble: { english: "Word Scramble & Translation", chinese: "重組句子及翻譯" },
  matching: { english: "Matching", chinese: "配對題" },
};

/** The scramble the hero follows from the transcript to the worksheet to the phone. */
const KEY_SENTENCE_INDEX = PRACTICE_SENTENCES.findIndex(
  (sentence) => sentence.kind === "scramble" && sentence.english === "A total ban could backfire."
);

/* ------------------------------------------------------------------ */
/* The session page's Worksheet tab                                    */
/* ------------------------------------------------------------------ */

const SESSION_TABS: { icon: LucideIcon; label: string; zh: string; active?: boolean }[] = [
  { icon: Pin, label: "Task", zh: "任務" },
  { icon: FileText, label: "Transcript", zh: "逐字稿" },
  { icon: BookOpen, label: "Ideas", zh: "內容要點" },
  { icon: Lightbulb, label: "Language", zh: "語言學習" },
  { icon: MessageCircle, label: "Strategies", zh: "溝通策略" },
  { icon: ClipboardList, label: "Worksheet", zh: "工作紙", active: true },
];

/** The tabs along the top of a saved session, with Worksheet open. */
export function SessionTabBar({ className }: { className?: string }) {
  const ref = useRef<HTMLDivElement>(null);

  // The real bar scrolls, and brings the open tab into view; so does this one.
  useEffect(() => {
    const el = ref.current;
    if (el) el.scrollLeft = el.scrollWidth;
  }, []);

  return (
    <div
      ref={ref}
      className={cn(
        "flex gap-1.5 overflow-x-auto pb-2 [scrollbar-width:none] [&::-webkit-scrollbar]:hidden",
        className
      )}
    >
      {SESSION_TABS.map(({ icon: Icon, label, zh, active }) => (
        <span
          key={label}
          className={cn(
            "flex shrink-0 items-center gap-1.5 rounded-full border px-3.5 py-2 text-sm",
            active ? "border-transparent bg-emerald-600 text-white" : "border-neutral-200 bg-neutral-100",
            mockApp
          )}
        >
          <Icon className="size-4" />
          <span className="font-semibold">{label}</span>
          <span className="hidden text-xs opacity-80 sm:inline">{zh}</span>
        </span>
      ))}
    </div>
  );
}

const RADIO_CARD = "flex items-start gap-3 rounded-xl border-2 p-3";

/** The Worksheet card of a saved session, with a worksheet ready and "Play online" chosen. */
export function WorksheetCardMock({
  worksheetCost,
  practiceCoachCost,
  className,
}: {
  worksheetCost: number;
  /** What a hint or a piece of tutor feedback costs; 0 leaves the sentence out, as the app does. */
  practiceCoachCost: number;
  className?: string;
}) {
  const costText =
    worksheetCost === 0 ? "Free with your own API key" : `${formatCredits(worksheetCost)} credits`;
  const practiceCostText = practiceCoachCost === 0 ? null : `${formatCredits(practiceCoachCost)} credits each`;

  return (
    <div className={cn(mockApp, className)}>
      <SessionTabBar />
      {/* A query container, so the card lays out by its own width, as the real one does by the page's. */}
      <div className={cn(mockCard, "@container space-y-4")}>
        <div className="px-4">
          <p className={mockCardTitle}>
            <ClipboardList className="size-5" />
            Worksheet 工作紙
          </p>
        </div>
        <div className="space-y-4 px-4">
          <p className="text-sm text-neutral-500">
            Practise with the Original 原版 version. Each version has its own worksheet.
          </p>

          <div className="grid gap-3 @3xl:grid-cols-2">
            <span className={cn(RADIO_CARD, "border-neutral-900 bg-neutral-900/5")}>
              <Gamepad2 className="mt-0.5 size-5 shrink-0" />
              <span>
                <span className="block text-sm font-semibold">Play online 線上練習</span>
                <span className="block text-xs text-neutral-500">
                  Interactive games with audio, hints and instant feedback
                </span>
              </span>
            </span>
            <span className={RADIO_CARD}>
              <Download className="mt-0.5 size-5 shrink-0" />
              <span>
                <span className="block text-sm font-semibold">Print it 下載Word</span>
                <span className="block text-xs text-neutral-500">
                  A printable Word worksheet, with a teacher copy
                </span>
              </span>
            </span>
          </div>

          <div className="space-y-3">
            <div className="flex flex-wrap items-center gap-2">
              <MockButton size="md">
                <Gamepad2 className="size-4" />
                Start practising 開始練習
              </MockButton>
              <MockButton look="ghost">
                <RefreshCw />
                Make a new one ({costText})
              </MockButton>
            </div>
            <p className="text-xs text-neutral-500">
              Opens a new page with the audio and the three games, without the transcript or study notes. Your best
              scores are saved.{practiceCostText ? ` The AI tutor's hints and feedback cost ${practiceCostText}.` : ""}
            </p>
            <ul className="flex flex-wrap gap-2 text-xs">
              {GAMES.map((exercise) => (
                <li
                  key={exercise}
                  className="flex items-center gap-1.5 rounded-full bg-neutral-100 px-3 py-1 font-medium"
                >
                  {EXERCISE_LABELS[exercise]}
                  <MockScore percent={SAMPLE_SCORES[exercise].percent} size="size-3.5" />
                </li>
              ))}
            </ul>
          </div>
        </div>
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* The practice hub                                                    */
/* ------------------------------------------------------------------ */

/** The rank bar at the top of the practice page. */
export function RankCard({ className }: { className?: string }) {
  const rank = rankFor(SAMPLE_XP);
  const span = rank.next === null ? 1 : rank.next - rank.from;
  const percent = rank.next === null ? 100 : Math.round(((SAMPLE_XP - rank.from) / span) * 100);
  return (
    <div className={cn("rounded-2xl bg-gradient-to-r from-amber-100 to-orange-100 p-4", mockApp, className)}>
      <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-2">
        <div className="flex items-center gap-2 font-bold">
          <Trophy className="size-5 text-amber-600" />
          {rank.title}
        </div>
        <MockScoreChips xp={SAMPLE_XP} streak={SAMPLE_STREAK} />
      </div>
      <div className="mt-3 h-2.5 overflow-hidden rounded-full bg-white/70">
        <span className="block h-full rounded-full bg-amber-500" style={{ width: `${percent}%` }} />
      </div>
      <p className="mt-1 text-xs text-neutral-500">
        {rank.next === null ? "Top rank reached!" : `${rank.next - SAMPLE_XP} XP to the next rank`}
      </p>
    </div>
  );
}

const CONFETTI_COLORS = ["#f59e0b", "#10b981", "#0ea5e9", "#8b5cf6", "#ec4899"];

/** A few pieces of the confetti a result screen throws, kept over the card they belong to. */
function Confetti() {
  const pieces = [
    { left: "6%", top: "14%", rotate: 28, color: 0 },
    { left: "16%", top: "66%", rotate: -40, color: 3 },
    { left: "30%", top: "3%", rotate: -30, color: 2 },
    { left: "72%", top: "5%", rotate: 12, color: 1 },
    { left: "84%", top: "38%", rotate: 52, color: 4 },
    { left: "76%", top: "78%", rotate: -18, color: 2 },
  ];
  return (
    <span aria-hidden className="pointer-events-none absolute inset-0 overflow-hidden">
      {pieces.map((piece, i) => (
        <i
          key={i}
          className="absolute block h-3 w-2 rounded-sm"
          style={{
            left: piece.left,
            top: piece.top,
            rotate: `${piece.rotate}deg`,
            backgroundColor: CONFETTI_COLORS[piece.color],
          }}
        />
      ))}
    </span>
  );
}

const RESULT = { exercise: "scramble" as WorksheetExercise, points: SAMPLE_SCORES.scramble.points, bonusXp: 2 };

/** The screen a finished game ends on. */
export function ResultCard({ className }: { className?: string }) {
  const { exercise, points, bonusXp } = RESULT;
  const max = GAME[exercise].count * POINTS_PER_ITEM;
  const accent = ACCENTS[exercise];
  const percent = percentOf(points, max);
  const stars = starsFor(percent);
  const headline =
    stars === 3
      ? "Perfect performance!"
      : stars === 2
        ? "Great job!"
        : stars === 1
          ? "Nice effort!"
          : "Good start, try again!";

  return (
    <div className={cn("relative mx-auto w-full max-w-sm text-center", mockApp, className)}>
      <Confetti />
      <div className={cn("relative rounded-3xl p-6 ring-2", accent.soft, accent.ring)}>
        <p className={cn("text-sm font-semibold uppercase tracking-wide", accent.text)}>{EXERCISE_LABELS[exercise]}</p>
        <p className={cn(mockCardTitle, "justify-center text-2xl font-extrabold")}>{headline}</p>
        <MockStarsLarge count={stars} />
        <p className="text-4xl font-black tabular-nums">{percent}%</p>
        <p className="text-sm text-neutral-500">
          {points} of {max} points{bonusXp > 0 ? ` · +${bonusXp} streak bonus XP` : ""}
        </p>
        <p className="mt-2 text-xs font-medium text-neutral-500">New personal best!</p>
      </div>
      <div className="mt-5 flex flex-wrap justify-center gap-2">
        <MockButton look="game" tone={accent.solid} size="xl" className="h-11 px-5">
          <Sparkles />
          Play again
        </MockButton>
        <MockButton look="outline" size="xl" className="h-11 px-5 font-normal">
          All games
        </MockButton>
      </div>
    </div>
  );
}

/** The result screen's stars: the app's own size. */
function MockStarsLarge({ count }: { count: number }) {
  return (
    <span className="my-4 flex justify-center gap-1">
      {[1, 2, 3].map((n) => (
        <Star
          key={n}
          className={cn("size-12", n <= count ? "fill-amber-400 text-amber-400" : "fill-transparent text-neutral-300")}
        />
      ))}
    </span>
  );
}

export interface GameTabProps {
  id: string;
  controls: string;
  onPick: () => void;
  /** Whether the bar under the open tab is filling, and whether it is held. */
  filling: boolean;
  paused: boolean;
}

/** One of the hub's three game cards, which here also picks the game to look at. */
export function GameTabCard({
  exercise,
  active,
  tab,
}: {
  exercise: WorksheetExercise;
  active: boolean;
  tab: GameTabProps;
}) {
  const { icon: Icon, blurb, unit, count } = GAME[exercise];
  const accent = ACCENTS[exercise];
  return (
    <button
      type="button"
      role="tab"
      id={tab.id}
      // The card says more than its name; the tab is named for the game alone.
      aria-label={EXERCISE_LABELS[exercise]}
      aria-selected={active}
      aria-controls={tab.controls}
      tabIndex={active ? 0 : -1}
      onClick={tab.onPick}
      className={cn(
        "relative flex h-full w-full flex-col items-center gap-2 overflow-hidden rounded-2xl p-3 text-center ring-2 transition-[transform,box-shadow,opacity] outline-none focus-visible:ring-4 sm:flex-col sm:items-start sm:gap-3 sm:rounded-3xl sm:p-5 sm:text-left",
        accent.soft,
        accent.ring,
        mockApp,
        active
          ? "-translate-y-1 opacity-100 shadow-[0_18px_40px_-18px_rgb(8_16_32/0.8)] ring-4"
          : "opacity-70 hover:-translate-y-0.5 hover:opacity-100"
      )}
    >
      <span
        className={cn(
          "flex size-11 shrink-0 items-center justify-center rounded-2xl text-white shadow-md sm:size-14",
          accent.bg,
          active && "rotate-6"
        )}
      >
        <Icon className="size-6 sm:size-7" />
      </span>
      <span className="min-w-0">
        <span className={cn("block text-sm font-extrabold sm:text-lg", accent.text)}>{EXERCISE_LABELS[exercise]}</span>
        <span className="mt-1 hidden text-sm text-neutral-500 sm:block">{blurb}</span>
      </span>
      <span className="mt-auto hidden w-full items-center justify-between gap-2 pt-2 text-xs font-semibold sm:flex">
        <span className="text-neutral-500">
          {count} {unit} · {count * POINTS_PER_ITEM} pts
        </span>
        <MockScore percent={SAMPLE_SCORES[exercise].percent} />
      </span>
      {active && tab.filling && (
        <span
          aria-hidden
          data-paused={tab.paused || undefined}
          className={cn("landing-tab-fill absolute inset-x-0 bottom-0 h-1", accent.bg)}
        />
      )}
    </button>
  );
}

/* ------------------------------------------------------------------ */
/* A game in play, at the size of a phone                              */
/* ------------------------------------------------------------------ */

function GameHeader({ exercise, index, total }: { exercise: WorksheetExercise; index: number; total: number }) {
  const accent = ACCENTS[exercise];
  const percent = total > 0 ? Math.round((index / total) * 100) : 0;
  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between gap-2">
        <span className="inline-flex h-7 shrink-0 items-center gap-1 rounded-xl px-2.5 text-[0.8rem] font-medium">
          <ArrowLeft className="size-4" />
          Games
        </span>
        <span className={cn("truncate text-base font-bold", accent.text)}>{EXERCISE_LABELS[exercise]}</span>
        <MockScoreChips xp={SAMPLE_XP} streak={SAMPLE_STREAK} />
      </div>
      <div className="h-3 overflow-hidden rounded-full bg-neutral-100">
        <span className={cn("block h-full rounded-full", accent.bg)} style={{ width: `${percent}%` }} />
      </div>
      <p className="text-xs text-neutral-500">
        {Math.min(index + 1, total)} / {total}
      </p>
    </div>
  );
}

function ListenAndFill() {
  const turn = BLANK_TURNS[KEY_TURN];
  const index = BLANK_TURNS.indexOf(turn);
  const open = turn.answers.length - 1;
  return (
    <div className="space-y-5">
      <GameHeader exercise="blanks" index={index} total={BLANK_TURNS.length} />
      <div className="space-y-4">
        <div className="flex items-center gap-3">
          <span className="flex size-12 shrink-0 items-center justify-center rounded-full bg-sky-600 text-white">
            <Play className="size-5 fill-current" />
          </span>
          <div>
            <span className={cn("rounded-full px-3 py-1 text-sm font-bold", SPEAKER_STYLE[turn.speaker])}>
              {turn.speaker}
            </span>
            <p className="mt-1 flex items-center gap-1 text-xs text-neutral-500">
              <Volume2 className="size-3.5" />
              Listen, then type the missing words.
            </p>
          </div>
        </div>

        <div className="rounded-2xl border-2 border-neutral-200 bg-white p-4 text-lg leading-[2.6rem] sm:p-5">
          {turn.parts.map((part, i) => {
            // The blanks before the last one are solved and locked; the last is the one being typed.
            if (!part.blank) return <span key={i}>{part.text}</span>;
            const blank = turn.answers.indexOf(part.text);
            return <MockBlank key={i} answer={part.text} solved={blank < open} />;
          })}
        </div>

        <MockFeedback
          tone="hint"
          title="Hint"
          detail={`Blank ${open + 1}: ${blankHint(turn.answers[open])}`}
          message="The word means to take something somewhere secretly. Listen for it just before “a phone in”."
          chinese="這個字解作「偷偷帶」。留意它在 “a phone in” 之前。"
        />

        <div className="flex flex-wrap items-center gap-2">
          <MockButton look="game" tone="bg-emerald-600" size="xl">
            <CheckCircle2 />
            Check again
          </MockButton>
          <MockHintButton left={2} />
          <span className="text-xs text-neutral-500">1 try left · worth 5 points</span>
        </div>
      </div>
    </div>
  );
}

function SentenceBuilder() {
  const found = PRACTICE_SENTENCES[KEY_SENTENCE_INDEX];
  if (!found || found.kind !== "scramble") return null;
  const sentence: ScrambleSentence = { ...found, kind: "scramble" };
  // Three tiles placed in the right order; two still in the bank.
  const placed = [4, 2, 3];
  const pool = sentence.tiles.map((_, i) => i).filter((i) => !placed.includes(i));
  return (
    <div className="space-y-5">
      <GameHeader exercise="scramble" index={KEY_SENTENCE_INDEX} total={PRACTICE_SENTENCES.length} />
      <p className="rounded-xl bg-neutral-100 px-3 py-2 text-sm">
        <span className="font-semibold">Question: </span>
        {sentence.prompt}
      </p>
      <div className="space-y-4">
        <div className="rounded-2xl bg-violet-50 p-4">
          <p className="text-xs font-semibold uppercase tracking-wide text-violet-700">Put the words in order 重組句子</p>
          <p className="mt-1 text-lg font-bold">{sentence.chinese}</p>
        </div>

        <div className="flex min-h-24 flex-wrap content-start gap-2 rounded-2xl border-2 border-dashed border-neutral-300 bg-white p-3">
          {placed.map((tile) => (
            <MockTile key={tile}>{sentence.tiles[tile]}</MockTile>
          ))}
        </div>

        <div className="flex min-h-14 flex-wrap gap-2">
          {pool.map((tile) => (
            <MockTile key={tile}>{sentence.tiles[tile]}</MockTile>
          ))}
        </div>

        <MockFeedback
          tone="hint"
          title="Hint"
          detail={orderHint(sentence.words, 1)}
          message="It is a short sentence about what a complete ban might do. Start with the article, then say which kind of ban."
          chinese="這是一個關於全面禁令可能帶來甚麼後果的短句。先由冠詞開始，再說明是哪一種禁令。"
        />

        <div className="flex flex-wrap items-center gap-2">
          <MockButton look="game" tone="bg-emerald-600" size="xl" disabled>
            <CheckCircle2 />
            Check
          </MockButton>
          <MockButton look="outline" className="h-10 px-3">
            <Undo2 />
            Clear
          </MockButton>
          <MockHintButton left={2} />
        </div>
      </div>
    </div>
  );
}

function StrategyMatch() {
  const { strategies, examples } = MATCHING;
  // The first strategy is matched; the second is the one picked.
  const settled = 1;
  const picked = 1;
  return (
    <div className="space-y-5">
      <GameHeader exercise="matching" index={settled} total={strategies.length} />
      <p className="text-sm text-neutral-500">
        Tap a strategy, then tap the example from the discussion that shows it.
      </p>
      <ul className="space-y-2">
        {strategies.slice(0, 4).map((strategy, i) => {
          const done = i < settled;
          return (
            <li key={strategy.id}>
              <span
                className={cn(
                  "block w-full rounded-2xl border-2 border-b-4 px-4 py-3 text-left font-bold",
                  done
                    ? "border-emerald-500 bg-emerald-50 text-emerald-900"
                    : i === picked
                      ? "border-pink-500 bg-pink-100"
                      : "border-pink-200 bg-white"
                )}
              >
                <span className="mr-2 inline-flex size-6 items-center justify-center rounded-full bg-pink-500 align-middle text-xs text-white">
                  {i + 1}
                </span>
                {strategy.strategy}
                {done && <span className="ml-2">✓</span>}
              </span>
              {done && <p className="mt-1 rounded-xl bg-neutral-100 px-3 py-2 text-sm italic">“{strategy.example}”</p>}
            </li>
          );
        })}
      </ul>
      <ul className="space-y-2">
        {examples.slice(0, 3).map((example) => {
          const used = example.id < settled;
          return (
            <li key={example.id}>
              <span
                className={cn(
                  "block w-full rounded-2xl border-2 border-b-4 px-4 py-3 text-left text-sm italic",
                  used
                    ? "border-transparent bg-neutral-100/50 text-neutral-500 opacity-40"
                    : "border-neutral-200 bg-white"
                )}
              >
                “{example.example}”
                {example.speaker && (
                  <span className="mt-1 block text-xs font-semibold not-italic text-neutral-500">{example.speaker}</span>
                )}
              </span>
            </li>
          );
        })}
      </ul>
      <MockFeedback
        tone="hint"
        title="Hint"
        detail={`Look for an example that ${strategies[picked].speaker} says.`}
        message="That candidate speaks more than once. One of their turns begins by adding to an idea someone else has just offered."
        chinese="這位考生發言多於一次。其中一個發言是以延伸他人剛提出的想法開始的。"
      />
      <MockHintButton left={2} />
    </div>
  );
}

/** A practice game in play on a phone. The frame is 412 by 880 before scaling. */
export function PhoneGame({ game, className }: { game: WorksheetExercise; className?: string }) {
  return (
    <PhoneFrame className={className}>
      <div className={cn("pt-1", mockApp)}>
        {game === "blanks" ? (
          <ListenAndFill />
        ) : game === "scramble" ? (
          <SentenceBuilder />
        ) : (
          <StrategyMatch />
        )}
      </div>
    </PhoneFrame>
  );
}

/* ------------------------------------------------------------------ */
/* The Word file                                                       */
/* ------------------------------------------------------------------ */

/** Colours of the Word file, and its measures in the pixels of a 600 × 848 page (A4). */
const SHEET = {
  ink: "#1F2937",
  muted: "#6B7280",
  rule: "#9CA3AF",
  answer: "#B91C1C",
  hair: "#D1D5DB",
  highlight: "#FEF3C7",
};
const SHEET_ACCENT: Record<WorksheetExercise, string> = { blanks: "#2563EB", scramble: "#7C3AED", matching: "#DB2777" };
const SHEET_TINT: Record<WorksheetExercise, string> = { blanks: "#EFF6FF", scramble: "#F5F3FF", matching: "#FDF2F8" };
const SHEET_SPEAKER: Record<string, string> = {
  "Candidate A": "#DBEAFE",
  "Candidate B": "#FEF9C3",
  "Candidate C": "#DCFCE7",
  "Candidate D": "#FCE7F3",
};
const BLANK = "_".repeat(13);
const CONTENT = 486;
const MARGIN = 57;
/** The text of a page stops above its bottom margin. */
const TEXT_BOTTOM = 848 - MARGIN;
const PAGE_OF: Record<WorksheetExercise, number> = { blanks: 1, scramble: 2, matching: 3 };
const TOTAL_MARKS = PRINT_MARKS.blanks + PRINT_MARKS.scramble + PRINT_MARKS.matching;

/** An element's top edge, in the page's own (unscaled) pixels. */
function offsetWithin(element: HTMLElement, page: HTMLElement): number {
  let top = 0;
  let node: HTMLElement | null = element;
  while (node && node !== page) {
    top += node.offsetTop;
    node = node.offsetParent as HTMLElement | null;
  }
  return top;
}

/**
 * Word never splits a table row or an exercise across pages: whatever does not
 * fit moves to the next page. This measures the page's units (elements marked
 * `data-unit`) and returns the index of the first that would run into the
 * bottom margin, so the page ends where the real one would, whatever fonts
 * are installed.
 */
function usePageCut(): [RefObject<HTMLDivElement | null>, number] {
  const ref = useRef<HTMLDivElement>(null);
  const [cut, setCut] = useState(Number.POSITIVE_INFINITY);

  useLayoutEffect(() => {
    const page = ref.current;
    if (!page) return;
    const units = Array.from(page.querySelectorAll<HTMLElement>("[data-unit]"));
    let first = units.length;
    for (const [index, unit] of units.entries()) {
      if (offsetWithin(unit, page) + unit.offsetHeight > TEXT_BOTTOM) {
        first = index;
        break;
      }
    }
    // A heading with nothing under it on this page waits with what follows it.
    while (first > 0 && units[first - 1]?.dataset.unit === "heading") first -= 1;
    setCut(first);
  }, []);

  return [ref, cut];
}

/** A paragraph of the sheet: `after`, `before` and `line` are the Word file's spacing. */
function sheetText(
  { after = 0, before = 0, line = 1.25, ...style }: CSSProperties & { after?: number; before?: number; line?: number }
): CSSProperties {
  return { margin: 0, marginBottom: after, marginTop: before, lineHeight: line, ...style };
}

/** A text with its blanks: underscores for students, the answers for teachers. */
function SheetText({ text, blankIndexes, answers }: { text: string; blankIndexes: number[]; answers: boolean }) {
  return (
    <>
      {splitAtBlanks(text, blankIndexes).map((part, i) =>
        part.blank ? (
          answers ? (
            <span key={i} style={{ fontWeight: 700, color: SHEET.answer, textDecoration: "underline" }}>
              {part.text}
            </span>
          ) : (
            <span key={i}>{BLANK}</span>
          )
        ) : (
          <span key={i}>{part.text}</span>
        )
      )}
    </>
  );
}

/** "Listen to the audio": the QR quick link the Word file prints above the first exercise. */
export function QrQuickLink({
  code,
  /** What its text is set at: the Word file's 10.5px, or more to stand on its own. */
  size = 10.5,
  className,
}: {
  code: string;
  size?: number;
  className?: string;
}) {
  const qr = useQr(listenUrl(code));
  const side = size * 5.9;
  return (
    <div className={cn("flex items-center gap-3", className)} style={{ fontSize: size }}>
      <p style={sheetText({ line: 1.3 })}>
        <span style={{ fontWeight: 700, fontSize: "1.05em" }}>Listen to the audio</span>
        <br />
        <span style={{ fontSize: "0.9em", color: SHEET.muted }}>
          Scan the QR code, or go to the Listen page and enter the access code {code}.
        </span>
      </p>
      <span
        className="shrink-0 overflow-hidden rounded-[2px] bg-white"
        style={{ width: side, height: side, boxShadow: qr ? undefined : "inset 0 0 0 1px #e5e7eb" }}
      >
        {qr && (
          // eslint-disable-next-line @next/next/no-img-element
          <img src={qr} alt="" width={side} height={side} style={{ display: "block", width: "100%" }} />
        )}
      </span>
    </div>
  );
}

function ExerciseHeading({
  exercise,
  marks,
  answers,
}: {
  exercise: WorksheetExercise;
  marks: number;
  answers: boolean;
}) {
  const accent = SHEET_ACCENT[exercise];
  const { english, chinese } = PRINTED[exercise];
  return (
    <div
      style={{
        display: "flex",
        justifyContent: "space-between",
        alignItems: "baseline",
        gap: 8,
        paddingTop: 6,
        paddingBottom: 5,
        borderBottom: `1.5px solid ${accent}`,
      }}
    >
      <span>
        <span style={{ fontWeight: 700, fontSize: 15, color: accent }}>Exercise {PAGE_OF[exercise]}</span>
        <span style={{ fontWeight: 700, fontSize: 14, marginLeft: 7 }}>{english} </span>
        <span style={{ fontWeight: 700, fontSize: 12, color: SHEET.muted }}>{chinese}</span>
      </span>
      <span style={{ fontSize: 10, color: SHEET.muted, whiteSpace: "nowrap" }}>
        {answers ? `${marks} marks` : `Score: ______ / ${marks}`}
      </span>
    </div>
  );
}

function Instructions({ exercise, lines }: { exercise: WorksheetExercise; lines: string[] }) {
  return (
    <div
      style={{
        background: SHEET_TINT[exercise],
        borderLeft: `3px solid ${SHEET_ACCENT[exercise]}`,
        padding: "5px 9px",
      }}
    >
      <p style={sheetText({ after: 3, fontWeight: 700, fontSize: 10, color: SHEET_ACCENT[exercise] })}>Instructions</p>
      {lines.map((line) => (
        <p key={line} style={sheetText({ after: 3.5, fontSize: 10.5, line: 1.3 })}>
          {line}
        </p>
      ))}
    </div>
  );
}

const HAIRLINE = `0.5px solid ${SHEET.hair}`;

/** The transcript with its blanks: one row a turn, as Word lays the table out. */
function BlanksPage({ answers, cut }: { answers: boolean; cut: number }) {
  return (
    <>
      <ExerciseHeading exercise="blanks" marks={PRINT_MARKS.blanks} answers={answers} />
      <div style={{ height: 8 }} />
      <Instructions
        exercise="blanks"
        lines={[
          "Listen to the audio and follow the transcript. Fill in each blank with ONE word that you hear.",
          "Some blanks are next to each other: write one word in each blank. The blanks get harder towards the end, so listen carefully!",
        ]}
      />
      <div style={{ height: 8 }} />
      <div>
        {SAMPLE_ITEMS.map((item, i) => (
          <div
            key={i}
            data-unit="row"
            hidden={i >= cut}
            style={{ display: "grid", gridTemplateColumns: "88px 1fr", marginTop: i ? -0.5 : 0 }}
          >
            <div
              style={{
                background: SHEET_SPEAKER[item.speaker] ?? "#F3F4F6",
                border: HAIRLINE,
                padding: "5px 6px",
                lineHeight: 1.15,
              }}
            >
              <div style={{ fontWeight: 700, fontSize: 13 }}>{i + 1}</div>
              <div style={{ fontWeight: 700, fontSize: 9, color: SHEET.muted }}>{item.speaker}</div>
            </div>
            <div
              style={{
                border: HAIRLINE,
                padding: "5px 8px",
                display: "flex",
                alignItems: "center",
                // The line the hero follows, marked as a student would.
                background: i === KEY_TURN ? SHEET.highlight : undefined,
              }}
            >
              <p style={sheetText({ fontSize: 11, line: 1.75 })}>
                <SheetText text={item.text} blankIndexes={SAMPLE_WORKSHEET.blanks[i] ?? []} answers={answers} />
              </p>
            </div>
          </div>
        ))}
      </div>
    </>
  );
}

const INDENT = { paddingLeft: 28 };
const SCRAMBLE_BOX: CSSProperties = {
  padding: "2px 6px",
  background: "#F5F3FF",
  borderLeft: `2.25px solid ${SHEET_ACCENT.scramble}`,
};

function ScrambleBlock({
  sentence,
  label,
  answers,
}: {
  sentence: Extract<WorksheetSentence, { kind: "scramble" }>;
  label: string;
  answers: boolean;
}) {
  return (
    <div style={INDENT}>
      <p style={sheetText({ before: 8, after: 3, fontSize: 11 })}>
        <span style={{ fontWeight: 700 }}>{label}</span>
        <span style={{ fontSize: 9.5, fontStyle: "italic", color: SHEET.muted }}>
          {"  "}Put the words in the correct order to match the Chinese.
        </span>
      </p>
      <p style={sheetText({ after: 3, fontSize: 11, color: SHEET.muted })}>{sentence.chinese}</p>
      <p style={{ ...SCRAMBLE_BOX, margin: 0, marginBottom: 2, fontSize: 11, lineHeight: 1.3 }}>
        {sentence.scrambled.map((word, i) => (
          <Fragment key={i}>
            {i > 0 && <span style={{ color: SHEET_ACCENT.scramble }}> / </span>}
            <span style={{ fontWeight: 700 }}>{word}</span>
          </Fragment>
        ))}
      </p>
      <div style={{ height: 24, marginTop: 6, borderBottom: `0.5px solid ${SHEET.rule}`, display: "flex", alignItems: "flex-end" }}>
        {answers && (
          <span style={{ fontSize: 11, fontWeight: 700, color: SHEET.answer, lineHeight: 1.2 }}>{sentence.english}</span>
        )}
      </div>
      <div style={{ height: 24, borderBottom: `0.5px solid ${SHEET.rule}` }} />
    </div>
  );
}

function TranslateBlock({
  sentence,
  label,
  answers,
}: {
  sentence: Extract<WorksheetSentence, { kind: "translate" }>;
  label: string;
  answers: boolean;
}) {
  return (
    <div style={INDENT}>
      <p style={sheetText({ before: 8, after: 3, fontSize: 11 })}>
        <span style={{ fontWeight: 700 }}>{label}</span>
        <span style={{ fontSize: 9.5, fontStyle: "italic", color: SHEET.muted }}>
          {"  "}Translate into English by filling in the blanks.
        </span>
      </p>
      <p style={{ ...SCRAMBLE_BOX, margin: 0, marginBottom: 3, fontSize: 11.5, lineHeight: 1.3 }}>{sentence.chinese}</p>
      <p style={sheetText({ before: 3, after: 3, fontSize: 11.5, line: 1.9 })}>
        <SheetText text={sentence.english} blankIndexes={sentence.blanks} answers={answers} />
      </p>
    </div>
  );
}

/** Each sentence's number in the printed exercise, as "2.1", "2.2" and so on. */
const SENTENCE_NUMBER: Record<string, number> = (() => {
  const numbers: Record<string, number> = {};
  let number = 0;
  SAMPLE_WORKSHEET.prompts.forEach((prompt, pi) =>
    prompt.ideas.forEach((idea, ii) =>
      idea.sentences.forEach((_sentence, si) => {
        number += 1;
        numbers[`${pi}:${ii}:${si}`] = number;
      })
    )
  );
  return numbers;
})();

/** The exercise as the file orders it: a prompt, each idea under it, and each sentence under that. */
type ScrambleUnit =
  | { kind: "prompt"; pi: number }
  | { kind: "idea"; pi: number; ii: number }
  | { kind: "sentence"; pi: number; ii: number; si: number };

const SCRAMBLE_UNITS: ScrambleUnit[] = SAMPLE_WORKSHEET.prompts.flatMap((prompt, pi) => [
  { kind: "prompt" as const, pi },
  ...prompt.ideas.flatMap((idea, ii) => [
    { kind: "idea" as const, pi, ii },
    ...idea.sentences.map((_sentence, si) => ({ kind: "sentence" as const, pi, ii, si })),
  ]),
]);

function ScramblePage({ answers, cut }: { answers: boolean; cut: number }) {
  return (
    <>
      <ExerciseHeading exercise="scramble" marks={PRINT_MARKS.scramble} answers={answers} />
      <div style={{ height: 5 }} />
      <Instructions
        exercise="scramble"
        lines={[
          "Read each prompt and the ideas about it. For a scrambled sentence, read the Chinese meaning and write the words in the correct order (begin with a capital letter and end with a full stop). For a Chinese sentence, fill in the blanks to complete the English sentence.",
        ]}
      />
      <div style={{ height: 5 }} />
      {SCRAMBLE_UNITS.map((unit, index) => {
        const hidden = index >= cut;
        if (unit.kind === "prompt") {
          const prompt = SAMPLE_WORKSHEET.prompts[unit.pi];
          return (
            <p
              key={index}
              data-unit="heading"
              hidden={hidden}
              style={sheetText({ before: 14, after: 4, fontSize: 11, background: "#EDE9FE", padding: "2px 0" })}
            >
              <span style={{ fontWeight: 700, color: SHEET_ACCENT.scramble }}> Prompt {unit.pi + 1} </span>
              <span style={{ fontWeight: 700 }}> {prompt.prompt}</span>
            </p>
          );
        }
        if (unit.kind === "idea") {
          return (
            <p
              key={index}
              data-unit="heading"
              hidden={hidden}
              style={sheetText({ before: 10, fontSize: 10, fontWeight: 700, color: SHEET_ACCENT.scramble })}
            >
              Idea {String.fromCharCode(65 + unit.ii)}
            </p>
          );
        }
        const sentence = SAMPLE_WORKSHEET.prompts[unit.pi].ideas[unit.ii].sentences[unit.si];
        const label = `2.${SENTENCE_NUMBER[`${unit.pi}:${unit.ii}:${unit.si}`]}`;
        return (
          <div key={index} data-unit="block" hidden={hidden}>
            {sentence.kind === "scramble" ? (
              <ScrambleBlock sentence={sentence} label={label} answers={answers} />
            ) : (
              <TranslateBlock sentence={sentence} label={label} answers={answers} />
            )}
          </div>
        );
      })}
    </>
  );
}

function MatchingPage({ answers }: { answers: boolean }) {
  const { pairs, order } = SAMPLE_WORKSHEET.matching;
  const letterOf = (pairIndex: number) => String.fromCharCode(65 + order.findIndex((p) => p === pairIndex));
  const columnA = Math.round(CONTENT * 0.4);
  const gap = 18;
  const columnB = CONTENT - columnA - gap;
  const cell: CSSProperties = { border: HAIRLINE, padding: "5.5px 7px" };
  const header = (text: string, width: number) => (
    <div style={{ width, background: SHEET_ACCENT.matching, border: HAIRLINE, padding: "4px 7px" }}>
      <span style={{ fontWeight: 700, color: "#FFFFFF", fontSize: 10.5 }}>{text}</span>
    </div>
  );
  return (
    <>
      <ExerciseHeading exercise="matching" marks={PRINT_MARKS.matching} answers={answers} />
      <div style={{ height: 8 }} />
      <Instructions
        exercise="matching"
        lines={[
          `Each example on the right was said in the discussion. Match each communication strategy (1–${pairs.length}) with the example (A–${String.fromCharCode(64 + pairs.length)}) that shows it. Write the letter on the line. Each example is used once.`,
        ]}
      />
      <div style={{ height: 8 }} />
      <div style={{ display: "flex", alignItems: "stretch" }}>
        <div style={{ width: columnA }}>
          {header("Communication Strategy", columnA)}
          {pairs.map((pair, row) => (
            <div key={row} style={cell}>
              <p style={sheetText({ after: 5, fontSize: 10.5 })}>
                <span style={{ fontWeight: 700, color: SHEET_ACCENT.matching }}>{row + 1}. </span>
                <span style={{ fontWeight: 700 }}>{englishStrategy(pair.strategy)}</span>
              </p>
              <p style={sheetText({ fontSize: 9.5, color: SHEET.muted })}>
                Answer:{" "}
                {answers ? (
                  <span style={{ fontWeight: 700, color: SHEET.answer }}>{letterOf(row)}</span>
                ) : (
                  <span style={{ letterSpacing: 1, color: SHEET.rule }}>{"_".repeat(16)}</span>
                )}
              </p>
            </div>
          ))}
        </div>
        <div style={{ width: gap }} />
        <div style={{ width: columnB }}>
          {header("Example from the discussion", columnB)}
          {order.map((pairIndex, row) => {
            const example = pairs[pairIndex];
            return (
              <div
                key={row}
                style={{
                  ...cell,
                  background: SHEET_TINT.matching,
                  display: "flex",
                  flexDirection: "column",
                  justifyContent: "center",
                }}
              >
                <p style={sheetText({ fontSize: 10.5, fontStyle: "italic" })}>
                  <span style={{ fontWeight: 700, color: SHEET_ACCENT.matching, fontStyle: "normal" }}>
                    {String.fromCharCode(65 + row)}.{" "}
                  </span>
                  “{example.example}”
                </p>
                {example.speaker && (
                  <p style={sheetText({ before: 2, fontSize: 8.5, color: SHEET.muted })}>— {example.speaker}</p>
                )}
              </div>
            );
          })}
        </div>
      </div>
    </>
  );
}

/** One page of the worksheet as Word prints it: 600 × 848 before scaling. */
export function WorksheetPaper({
  page,
  answers = false,
  className,
}: {
  page: WorksheetExercise;
  /** The teacher's copy: every answer filled in, in red. */
  answers?: boolean;
  className?: string;
}) {
  const [pageRef, cut] = usePageCut();
  return (
    <div
      ref={pageRef}
      className={cn("landing-sheet-font relative h-[848px] w-[600px] overflow-hidden bg-white", className)}
      style={{ color: SHEET.ink, boxShadow: "0 30px 60px -20px rgb(8 16 32 / 0.45)" }}
    >
      <div
        aria-hidden
        style={{
          position: "absolute",
          top: 25,
          left: MARGIN,
          right: MARGIN,
          display: "flex",
          justifyContent: "space-between",
          fontSize: 8,
          color: SHEET.muted,
        }}
      >
        <span>Mr.🆖 DiscussAI</span>
        <span style={answers ? { color: SHEET.answer } : undefined}>
          {answers ? "Teacher copy" : "Student worksheet"}
        </span>
      </div>

      <div style={{ position: "absolute", top: MARGIN, left: MARGIN, width: CONTENT }}>
        {page === "blanks" && (
          <div style={{ marginBottom: 10 }}>
            <p
              style={sheetText({
                after: 2,
                fontWeight: 700,
                fontSize: 9,
                letterSpacing: 0.5,
                color: answers ? SHEET.answer : SHEET_ACCENT.blanks,
              })}
            >
              {answers ? "TEACHER COPY  ·  ANSWER KEY" : "WORKSHEET"}
            </p>
            <p style={sheetText({ after: 3, fontWeight: 700, fontSize: 19, line: 1.15 })}>{SAMPLE_TITLE}</p>
            <p style={sheetText({ after: 4, fontSize: 10.5, color: SHEET.muted })}>
              Consolidation Practice&nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp;Original
            </p>
            <div style={{ paddingTop: 4, borderBottom: `2.25px solid ${SHEET.ink}` }} />
            {!answers && (
              <>
                <div style={{ display: "flex", marginTop: 6, marginBottom: 4, fontSize: 10.5 }}>
                  {NAME_LINE.map(([label, width]) => (
                    <span key={label} style={{ width, display: "flex", gap: 3 }}>
                      {label}
                      <span style={{ flex: 1, overflow: "hidden", whiteSpace: "nowrap", color: SHEET.rule }}>
                        {"_".repeat(40)}
                      </span>
                    </span>
                  ))}
                </div>
                <p style={sheetText({ fontSize: 10.5, fontWeight: 700, textAlign: "right", marginBottom: 6 })}>
                  Total score: {"______"} / {TOTAL_MARKS}
                </p>
              </>
            )}
            <QrQuickLink code={SAMPLE_CODE} />
          </div>
        )}
        {page === "blanks" ? (
          <BlanksPage answers={answers} cut={cut} />
        ) : page === "scramble" ? (
          <ScramblePage answers={answers} cut={cut} />
        ) : (
          <MatchingPage answers={answers} />
        )}
      </div>

      <div
        aria-hidden
        style={{ position: "absolute", bottom: 22, left: 0, right: 0, textAlign: "center", fontSize: 8, color: SHEET.muted }}
      >
        Page {PAGE_OF[page]} of 3
      </div>
    </div>
  );
}

/** The Name / Class / No. / Date line, its stops where the Word file sets them. */
const NAME_LINE: readonly (readonly [string, number])[] = [
  ["Name:", 196],
  ["Class:", 101],
  ["No.:", 81],
  ["Date:", 108],
];

/** Two more sheets behind the first, as a worksheet comes off the printer. */
export function PaperStack({ children }: { children: ReactNode }) {
  return (
    <div className="relative">
      <div
        aria-hidden
        className="absolute inset-0 rotate-[2.5deg] rounded-[3px] bg-white shadow-[0_24px_48px_-24px_rgb(8_16_32/0.6)]"
      />
      <div
        aria-hidden
        className="absolute inset-0 rotate-[-1.75deg] rounded-[3px] bg-white shadow-[0_18px_36px_-20px_rgb(8_16_32/0.5)]"
      />
      <div className="relative">{children}</div>
    </div>
  );
}
