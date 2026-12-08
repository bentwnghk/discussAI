"use client";

import { useRef, useState, type ComponentType, type ReactNode } from "react";
import { MotionConfig, motion } from "motion/react";
import {
  ArrowRight,
  BarChart3,
  ClipboardCheck,
  Coins,
  Download,
  Ear,
  FileCheck2,
  Headphones,
  KeyRound,
  Layers,
  Lightbulb,
  ListChecks,
  Play,
  Puzzle,
  QrCode,
  RotateCcw,
  Shuffle,
  SlidersHorizontal,
  Smartphone,
  Sprout,
  Trophy,
  Users,
  Zap,
  type LucideIcon,
} from "lucide-react";
import { cn, formatCredits } from "@/lib/utils";
import {
  AnimatedSection,
  Eyebrow,
  GoogleIcon,
  Marker,
  SectionHeading,
  ScaledFrame,
  SignInButton,
  Tag,
  cardVariants,
  container,
  useRotatingTabs,
  type Accent,
} from "@/components/landing/landing-primitives";
import { Hero, creditsLine } from "@/components/landing/landing-hero";
import {
  AudioCardMock,
  IdeaGrowthCard,
  LevelLadder,
  ListenPhone,
  ModeToggleMock,
  WorksheetQrCard,
} from "@/components/landing/landing-showcases";
import {
  GAMES,
  GameTabCard,
  PaperStack,
  PhoneGame,
  RankCard,
  ResultCard,
  WorksheetCardMock,
  WorksheetPaper,
} from "@/components/landing/landing-practice-mocks";
import { TeacherReportMock, type ReportView } from "@/components/landing/landing-teacher-mock";
import { listenUrl, useQr } from "@/components/landing/landing-mocks";
import { SAMPLE_CODE } from "@/components/landing/landing-sample";
import type { WorksheetExercise } from "@/types";

export interface LandingPageProps {
  welcomeCredits: number;
  generationCost: number;
  responseCost: number;
  adjustCost: number;
  adjustResponseCost: number;
  /** Credits one worksheet costs for a group discussion. */
  worksheetCost: number;
  /** Credits one hint or piece of tutor feedback costs in the online practice. */
  practiceCoachCost: number;
}

/* ------------------------------------------------------------------ */
/* Shared                                                              */
/* ------------------------------------------------------------------ */

/** One band of the page. `dark` is an ink band; `white` breaks up a run of paper ones. */
function Band({
  id,
  dark = false,
  white = false,
  className,
  children,
}: {
  id?: string;
  dark?: boolean;
  white?: boolean;
  className?: string;
  children: ReactNode;
}) {
  return (
    <section
      id={id}
      className={cn(
        "relative overflow-hidden py-14 sm:py-20",
        dark ? "bg-ink text-chalk" : white ? "bg-background text-foreground" : "bg-paper text-foreground",
        className
      )}
    >
      {children}
    </section>
  );
}

function Point({
  icon: Icon,
  title,
  dark = false,
  children,
}: {
  icon: ComponentType<{ className?: string }>;
  title: string;
  dark?: boolean;
  children: ReactNode;
}) {
  return (
    <motion.div variants={cardVariants} className="flex items-start gap-4">
      <span
        aria-hidden
        className={cn(
          "flex size-10 shrink-0 items-center justify-center rounded-xl border border-b-[3px]",
          dark ? "border-white/15 bg-white/[0.07] text-gold" : "border-rule bg-sheet text-foreground"
        )}
      >
        <Icon className="size-5" />
      </span>
      <div>
        <h3 className={cn("font-semibold", dark ? "text-chalk" : "text-foreground")}>{title}</h3>
        <p className={cn("mt-1 text-sm leading-relaxed", dark ? "text-chalk/65" : "text-muted-foreground")}>{children}</p>
      </div>
    </motion.div>
  );
}

/** The label of something drawn rather than written, for anyone who cannot see the drawing. */
function picture(label: string) {
  return { role: "img" as const, "aria-label": label };
}

function costLabel(cost: number, noun: string) {
  return cost > 0 ? `${formatCredits(cost)} credits per ${noun}` : `${noun}s are free`;
}

/** The interface face, for the small in-app pictures along the journey. */
const mockFont = "font-sans text-neutral-900";

const GAME_BG: Record<WorksheetExercise, string> = {
  blanks: "bg-sky-500",
  scramble: "bg-violet-500",
  matching: "bg-pink-500",
};

/* ------------------------------------------------------------------ */
/* Journey                                                             */
/* ------------------------------------------------------------------ */

const CANDIDATE_CHIPS: [string, string][] = [
  ["A", "bg-blue-100 text-blue-800"],
  ["B", "bg-yellow-100 text-yellow-800"],
  ["C", "bg-green-100 text-green-800"],
  ["D", "bg-pink-100 text-pink-800"],
];

const WAVEFORM = [4, 9, 13, 7, 15, 10, 5, 12, 16, 6, 11, 14, 8, 4, 10, 15, 9, 5, 13, 7, 11, 16, 8, 5];
const GAME_TILES: [WorksheetExercise, LucideIcon][] = [
  ["blanks", Ear],
  ["scramble", Shuffle],
  ["matching", Puzzle],
];

/** A session's QR code as the Listen page and the Word file show it. */
function QrTile() {
  const qr = useQr(listenUrl(SAMPLE_CODE));
  return (
    <div className="flex items-center gap-3 rounded-xl border border-neutral-200 bg-white p-2.5">
      <span className="size-12 shrink-0 overflow-hidden rounded-[2px] bg-white ring-1 ring-neutral-200">
        {qr && (
          // eslint-disable-next-line @next/next/no-img-element
          <img src={qr} alt="" width={48} height={48} style={{ display: "block", width: "100%" }} />
        )}
      </span>
      <span className="min-w-0">
        <span className="block text-xs font-semibold">Listen &amp; Study</span>
        <span className="block font-mono text-xs font-bold tracking-widest">{SAMPLE_CODE}</span>
      </span>
      <Headphones className="ml-auto size-5 shrink-0 text-neutral-400" />
    </div>
  );
}

/** Small pictures of what each step leaves you holding. */
const VISUALS: Record<string, ReactNode> = {
  think: (
    <div className="rounded-xl border border-neutral-200 bg-white p-3">
      <div className="flex items-center gap-2 text-[11px] text-neutral-500">
        <span className="shrink-0 font-semibold text-emerald-700">Guided</span>
        <span className="h-1 flex-1 overflow-hidden rounded-full bg-neutral-100">
          <span className="block h-full w-1/2 rounded-full bg-neutral-900" />
        </span>
        2 of 4
      </div>
      <p className="mt-2 text-sm leading-snug font-semibold">What problems could the policy cause?</p>
      <p className="mt-2 rounded-md border border-emerald-200 bg-emerald-50 px-2 py-1 text-xs text-emerald-900">
        好難 contact 屋企人，有急事點算？
      </p>
    </div>
  ),
  hear: (
    <div className="rounded-xl border border-neutral-200 bg-white p-3">
      <div className="grid grid-cols-4 gap-1.5">
        {CANDIDATE_CHIPS.map(([letter, color]) => (
          <span key={letter} className={cn("rounded-md px-1.5 py-1 text-center text-[11px] font-bold", color)}>
            {letter}
          </span>
        ))}
      </div>
      <div className="mt-2.5 flex items-center gap-2">
        <span className="flex size-6 shrink-0 items-center justify-center rounded-full bg-neutral-900 text-white">
          <Play className="ml-px size-3 fill-current" />
        </span>
        <span aria-hidden className="flex h-4 flex-1 items-center gap-px">
          {WAVEFORM.map((height, i) => (
            <i key={i} className="flex-1 rounded-sm bg-neutral-300" style={{ height }} />
          ))}
        </span>
      </div>
    </div>
  ),
  level: (
    <div className="space-y-1.5">
      <span className="block rounded-lg border border-neutral-200 bg-white px-3 py-1.5 text-center text-xs font-semibold">
        Simpler 簡單
      </span>
      <span className="block rounded-lg bg-neutral-900 px-3 py-1.5 text-center text-xs font-semibold text-white">
        Original 原版
      </span>
      <span className="block rounded-lg border border-neutral-200 bg-white px-3 py-1.5 text-center text-xs font-semibold">
        Advanced 進階
      </span>
    </div>
  ),
  practise: (
    <div className="grid grid-cols-3 gap-2">
      {GAME_TILES.map(([exercise, Icon]) => (
        <span
          key={exercise}
          className={cn("flex aspect-square items-center justify-center rounded-xl text-white", GAME_BG[exercise])}
        >
          <Icon className="size-5" />
        </span>
      ))}
    </div>
  ),
  take: <QrTile />,
};

interface JourneyStep {
  key: keyof typeof VISUALS;
  accent: Accent;
  title: string;
  text: string;
  tags: string[];
}

/** The whole workflow in five steps; what the app offers hangs off the step it belongs to. */
const JOURNEY: JourneyStep[] = [
  {
    key: "think",
    accent: "gold",
    title: "Think it through",
    text: "Upload a past paper, a photo or a DOCX — or just type a topic. Guided questions draw out your own ideas, in English, Chinese or both.",
    tags: ["PDF · DOCX · photos", "Guided mode", "Quick mode"],
  },
  {
    key: "hear",
    accent: "sky",
    title: "Hear it discussed",
    text: "Four candidates build your ideas into a realistic discussion — or you answer in a one-minute individual response.",
    tags: ["Part A · Discussion", "Part B · Response", "Four AI voices", "Normal or Deeper"],
  },
  {
    key: "level",
    accent: "violet",
    title: "Pick your level",
    text: "One tap rewrites the audio, transcript, Study Notes and worksheet as Simpler or Advanced. Every version is kept.",
    tags: ["Simpler 簡單", "Original 原版", "Advanced 進階"],
  },
  {
    key: "practise",
    accent: "pink",
    title: "Practise it",
    text: "Your session becomes a worksheet of three games. Play it online with hints and XP, or print it with a teacher copy.",
    tags: ["Listen & Fill", "Sentence Builder", "Strategy Match", "Word file"],
  },
  {
    key: "take",
    accent: "teal",
    title: "Take it with you",
    text: "Scan a QR code to listen on any phone, download the MP3, or export the Word document. It all stays in your History.",
    tags: ["QR · no sign-in", "MP3", "Word export", "History"],
  },
];

function JourneySection() {
  return (
    <Band id="journey" className="scroll-mt-16">
      <div className={container}>
        <SectionHeading
          eyebrow="How it works"
          accent="ink"
          title="Your Paper 4 journey, start to finish"
          description="The same rhythm for both parts of the exam: think, listen, pick a level, then practise until it sticks."
        />
        <div className="relative mt-10">
          {/* The line the steps sit on, seen in the gaps between them. */}
          <div aria-hidden className="absolute top-[46px] right-[10%] left-[10%] hidden h-px bg-rule lg:block" />
          <AnimatedSection as="ol" className="relative grid gap-4 sm:grid-cols-2 lg:grid-cols-5 lg:gap-5" staggerDelay={0.08}>
            {JOURNEY.map((step, index) => (
              <motion.li key={step.key} variants={cardVariants} className="flex flex-col rounded-2xl bg-sheet p-5 ring-1 ring-ink/10">
                <div className="flex items-center gap-3">
                  <span className="flex size-[52px] shrink-0 items-center justify-center rounded-full bg-foreground font-label text-sm font-semibold text-background ring-4 ring-sheet">
                    {index + 1}
                  </span>
                  <h3 className="font-display text-xl leading-tight font-extrabold tracking-tight">{step.title}</h3>
                </div>
                {/* Its picture, on every screen: the mocks are fluid, so they hold at 390px too. */}
                <div className={cn("mt-4 flex min-h-[112px] flex-col justify-center", mockFont)}>{VISUALS[step.key]}</div>
                <p className="mt-4 text-sm leading-relaxed text-muted-foreground">{step.text}</p>
                <ul className="mt-4 flex flex-wrap gap-1.5">
                  {step.tags.map((tag) => (
                    <li key={tag}>
                      <Tag>{tag}</Tag>
                    </li>
                  ))}
                </ul>
              </motion.li>
            ))}
          </AnimatedSection>
        </div>
      </div>
    </Band>
  );
}

/* ------------------------------------------------------------------ */
/* Play online                                                         */
/* ------------------------------------------------------------------ */

const GAME_SCREEN: Record<WorksheetExercise, string> = {
  blanks:
    "Listen & Fill on a phone: Candidate C's turn with three blanks, two already right, a hint for the third, and Check again, Hint and a try count underneath.",
  scramble:
    "Sentence Builder on a phone: the Chinese for a sentence to rebuild, three of its five word tiles placed and two still in the bank, a hint, and Check, Clear and Hint underneath.",
  matching:
    "Strategy Match on a phone: four communication strategies, the first matched to a line from the discussion and the second selected, with three example lines to choose from and a hint.",
};

/** A game in play, filling the tab panel; it changes when the tab above it does. */
function GamePanel({ game, className }: { game: WorksheetExercise; className?: string }) {
  // The new screen mounts at once and fades up in its own time; nothing waits for the last one to leave.
  return (
    <motion.div
      key={game}
      id="game-panel"
      role="tabpanel"
      aria-labelledby={`game-tab-${game}`}
      initial={{ opacity: 0, y: 14 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.28 }}
      className={cn("flex justify-center", className)}
    >
      <p className="sr-only">{GAME_SCREEN[game]}</p>
      {/* A definite width at xl: the phone sits in the grid's `auto` middle track, and a
          percentage-only canvas gives an `auto` track nothing to measure — it would collapse. */}
      <div aria-hidden className="flex w-full justify-center xl:w-[305px]">
        <ScaledFrame width={412} height={880} maxScale={0.74}>
          <PhoneGame game={game} />
        </ScaledFrame>
      </div>
    </motion.div>
  );
}

/** The three games, changing on their own; the tabs are the hub's own game cards. */
function PlayShowcase({ practiceCoachCost, worksheetCost }: { practiceCoachCost: number; worksheetCost: number }) {
  const showcase = useRef<HTMLDivElement>(null);
  const tabs = useRotatingTabs(GAMES.length, showcase);
  const game = GAMES[tabs.active] ?? GAMES[0];

  return (
    <div
      ref={showcase}
      onMouseEnter={() => tabs.setPaused(true)}
      onMouseLeave={() => tabs.setPaused(false)}
      onFocus={() => tabs.setPaused(true)}
      onBlur={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget)) tabs.setPaused(false);
      }}
    >
      <div role="tablist" aria-label="Online practice games" onKeyDown={tabs.onKeyDown} className="grid grid-cols-3 gap-2 sm:gap-3">
        {GAMES.map((exercise, index) => (
          <GameTabCard
            key={exercise}
            exercise={exercise}
            active={index === tabs.active}
            tab={{
              id: `game-tab-${exercise}`,
              controls: "game-panel",
              onPick: () => tabs.select(index),
              filling: tabs.rotating,
              paused: tabs.paused,
            }}
          />
        ))}
      </div>

      {/* The phone, and two more cards of the same page. Narrow: stacked under it;
          wide: either side of it, as stickers. */}
      <div className="mt-6 grid gap-6 sm:grid-cols-2 xl:mt-10 xl:grid-cols-[minmax(0,1fr)_auto_minmax(0,1fr)] xl:items-center">
        <GamePanel game={game} className="sm:col-span-2 xl:order-2 xl:col-span-1" />
        <div aria-hidden className="w-full max-w-[320px] -rotate-2 justify-self-center sm:justify-self-end xl:order-1 xl:max-w-[248px]">
          <RankCard />
        </div>
        <div aria-hidden className="w-full max-w-[340px] rotate-2 justify-self-center sm:justify-self-start xl:order-3 xl:max-w-[272px]">
          <ResultCard />
        </div>
      </div>

      <p className="mt-6 text-center text-sm text-chalk/60">
        Your best scores are saved. An AI tutor gives hints and explains every answer
        {practiceCoachCost === 0 ? " for free" : ` for ${formatCredits(practiceCoachCost)} credits each`}. A
        worksheet costs {worksheetCost > 0 ? `${formatCredits(worksheetCost)} credits` : "nothing"} once, for all
        three games.
      </p>
    </div>
  );
}

function PlaySection({ worksheetCost, practiceCoachCost }: { worksheetCost: number; practiceCoachCost: number }) {
  return (
    <Band id="practice" dark className="scroll-mt-16">
      <div className={container}>
        <SectionHeading
          dark
          eyebrow="Worksheets & practice · Play online 線上練習"
          accent="sky"
          title={
            <>
              Don&apos;t just listen. <Marker color="gold">Practise.</Marker>
            </>
          }
          description="Every session becomes a worksheet cut from your own discussion. Play it until it sticks, with hints, instant feedback and XP."
        />

        <div className="mt-10 grid items-start gap-10 lg:grid-cols-12 lg:gap-12">
          <AnimatedSection className="order-2 flex flex-col gap-7 lg:col-span-4 lg:order-1" staggerDelay={0.1}>
            {/* Where the feature lives in the app; on a phone the band is long enough without it. */}
            <motion.div variants={cardVariants} className="hidden md:block">
              <h3 className="mb-3 font-label text-xs font-medium uppercase tracking-[0.16em] text-chalk/75">
                Where you find it
              </h3>
              <div
                {...picture(
                  "A saved session with its Worksheet tab open: Play online chosen over Print it, a Start practising button, and the best score of each game."
                )}
              >
                <WorksheetCardMock worksheetCost={worksheetCost} practiceCoachCost={practiceCoachCost} />
              </div>
            </motion.div>
            <Point icon={Zap} dark title="Instant feedback, an AI tutor too">
              Two tries on every item, and what you get right locks in. Up to three hints per item — each costs 2
              points — and a short explanation after every answer, in English and Chinese.
            </Point>
            <Point icon={Trophy} dark title="XP, streaks and ranks">
              Answers right first time build a streak and earn bonus XP, from Rookie Speaker up to Diamond
              Dialogue Master.
            </Point>
            <Point icon={RotateCcw} dark title="Saved where you left it">
              Best scores stay on the worksheet, and a game left half-way resumes at the same item.
            </Point>
          </AnimatedSection>

          <AnimatedSection className="order-1 lg:col-span-8 lg:order-2">
            <motion.div variants={cardVariants}>
              <PlayShowcase practiceCoachCost={practiceCoachCost} worksheetCost={worksheetCost} />
            </motion.div>
          </AnimatedSection>
        </div>
      </div>
    </Band>
  );
}

/* ------------------------------------------------------------------ */
/* Print it                                                            */
/* ------------------------------------------------------------------ */

const PAGES: { exercise: WorksheetExercise; label: string; short: string }[] = [
  { exercise: "blanks", label: "1. Fill in the Blanks 填充題", short: "Fill in the Blanks" },
  { exercise: "scramble", label: "2. Word Scramble & Translation 重組句子及翻譯", short: "Word Scramble & Translation" },
  { exercise: "matching", label: "3. Matching 配對題", short: "Matching" },
];
const PAGE_DOT: Record<WorksheetExercise, string> = {
  blanks: "bg-sky-500",
  scramble: "bg-violet-500",
  matching: "bg-pink-500",
};

const SHEET_PICTURE: Record<WorksheetExercise, string> = {
  blanks:
    "its title, a Name, Class, No. and Date line, a QR code to the audio, and the transcript with key words blanked out",
  scramble:
    "each discussion prompt with sentences to rebuild from scrambled words, and Chinese sentences to complete in English",
  matching: "a table matching communication strategies with lines from the discussion",
};

/** The nine strategies the Study Notes of a discussion cover, as Strategy Match names them. */
const STRATEGIES: [string, string][] = [
  ["Initiating discussion", "開始討論"],
  ["Maintaining discussion", "維持討論"],
  ["Transitioning between topics", "轉換話題"],
  ["Responding and agreeing/disagreeing", "回應及表達同意/不同意"],
  ["Elaborating with examples", "舉例說明"],
  ["Building on others' ideas", "延伸他人想法"],
  ["Asking for clarification", "要求澄清"],
  ["Rephrasing", "重新表述"],
  ["Summarizing", "總結"],
];

const COPY_BUTTON =
  "inline-flex h-10 items-center gap-2 rounded-lg px-4 text-sm font-semibold transition-colors outline-none focus-visible:ring-2 focus-visible:ring-foreground/40 [&_svg]:size-4";

/** The Word file, page by page, in both copies; the copy switch is the card's own pair of buttons. */
function PrintShowcase({ worksheetCost }: { worksheetCost: number }) {
  const [page, setPage] = useState<WorksheetExercise>("blanks");
  const [answers, setAnswers] = useState(false);
  const copyClass = (on: boolean) =>
    on ? "bg-ink text-chalk" : "border border-rule bg-sheet text-foreground hover:bg-rule/60";

  return (
    <div className="grid items-start gap-10 lg:grid-cols-12 lg:gap-12">
      <div className="lg:col-span-7">
        <div role="tablist" aria-label="Pages of the worksheet" className="flex flex-wrap gap-2">
          {PAGES.map((item) => {
            const active = item.exercise === page;
            return (
              <button
                key={item.exercise}
                type="button"
                role="tab"
                aria-selected={active}
                aria-controls="sheet-panel"
                onClick={() => setPage(item.exercise)}
                className={cn(
                  "inline-flex h-10 items-center gap-2 rounded-xl border border-b-2 px-3 font-label text-xs font-medium transition-colors outline-none focus-visible:ring-2 focus-visible:ring-foreground/40",
                  active ? "border-ink bg-ink text-chalk" : "border-rule bg-sheet text-foreground/75 hover:text-foreground"
                )}
              >
                <span aria-hidden className={cn("size-2 rounded-[2px]", PAGE_DOT[item.exercise])} />
                {item.label}
              </button>
            );
          })}
        </div>

        <div
          id="sheet-panel"
          role="tabpanel"
          aria-label={`${PAGES.find((item) => item.exercise === page)?.short}: the ${answers ? "teacher copy with every answer in red" : "student worksheet"}`}
          className="mt-6"
        >
          <p className="sr-only">A page of the Word file with {SHEET_PICTURE[page]}.</p>
          <div aria-hidden>
            <PaperStack>
              <motion.div
                key={`${page}:${answers}`}
                initial={{ opacity: 0, rotate: -1.5 }}
                animate={{ opacity: 1, rotate: 0 }}
                transition={{ duration: 0.3 }}
              >
                <ScaledFrame width={600} height={848} maxScale={0.96}>
                  <WorksheetPaper page={page} answers={answers} />
                </ScaledFrame>
              </motion.div>
            </PaperStack>
          </div>
        </div>
      </div>

      <AnimatedSection className="flex flex-col gap-6 lg:col-span-5" staggerDelay={0.1}>
        <motion.div variants={cardVariants}>
          <h3 className="mb-3 font-label text-xs font-medium uppercase tracking-[0.16em] text-muted-foreground">
            Which copy
          </h3>
          <div role="group" aria-label="Which copy of the worksheet" className="flex flex-wrap gap-2">
            <button type="button" aria-pressed={!answers} onClick={() => setAnswers(false)} className={cn(COPY_BUTTON, copyClass(!answers))}>
              <Download aria-hidden />
              Student worksheet 學生版
            </button>
            <button type="button" aria-pressed={answers} onClick={() => setAnswers(true)} className={cn(COPY_BUTTON, copyClass(answers))}>
              <ClipboardCheck aria-hidden />
              Teacher copy with answers 教師版
            </button>
          </div>
        </motion.div>
        <Point icon={ListChecks} title="Three exercises, one discussion">
          Fill in the Blanks, Word Scramble &amp; Translation and Matching, all cut from the session you just
          heard. Choose which go into the file.
        </Point>
        <Point icon={FileCheck2} title="Answers stay with the teacher">
          The teacher copy has every answer filled in, in red. A student who kept a shared session needs the
          teacher&apos;s answers code to download it.
        </Point>
        <Point icon={QrCode} title="Audio built in">
          Fill in the Blanks comes with a QR code on the page: scan it to hear the recording the blanks are cut
          from, on any phone.
        </Point>

        {/* What was the Skills section: the strategies Strategy Match teaches. */}
        <motion.div variants={cardVariants} className="border-t border-rule pt-6">
          <Eyebrow accent="pink">Skills you&apos;ll master</Eyebrow>
          <p className="mt-3 text-sm leading-relaxed text-muted-foreground">
            Your Study Notes name the communication strategies in the discussion. Strategy Match — Exercise 3
            of the worksheet — pairs each one with the line a candidate really said it in:
          </p>
          <ul className={cn("mt-4 grid grid-cols-2 gap-2", mockFont)}>
            {STRATEGIES.map(([english, chinese], index) => (
              <li key={english} className="flex items-center gap-2.5 rounded-2xl border-2 border-b-4 border-pink-200 bg-white px-3 py-2.5">
                <span className="flex size-6 shrink-0 items-center justify-center rounded-full bg-pink-500 text-xs font-bold text-white">
                  {index + 1}
                </span>
                <span className="min-w-0">
                  <span className="block text-[13px] leading-tight font-bold [overflow-wrap:anywhere]">{english}</span>
                  <span className="block text-xs text-neutral-500">{chinese}</span>
                </span>
              </li>
            ))}
          </ul>
          <p className="mt-4 flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-muted-foreground">
            <Coins className="h-3.5 w-3.5 text-amber-500" aria-hidden />
            <span>
              {worksheetCost > 0
                ? `${formatCredits(worksheetCost)} credits once for all three exercises. Downloading again is free.`
                : "Worksheets are free."}{" "}
              Free with your own API key.
            </span>
          </p>
        </motion.div>
      </AnimatedSection>
    </div>
  );
}

function PrintSection({ worksheetCost }: { worksheetCost: number }) {
  return (
    <Band id="worksheet" className="scroll-mt-16">
      <div className={container}>
        <SectionHeading
          eyebrow="Worksheets & practice · Print it 下載Word"
          accent="violet"
          title="Prefer paper? Print the worksheet."
          description="Choose the exercises and download the Word file: a student copy for everyone, and a teacher copy with every answer."
        />
        <div className="mt-10">
          <PrintShowcase worksheetCost={worksheetCost} />
        </div>
      </div>
    </Band>
  );
}

/* ------------------------------------------------------------------ */
/* For teachers                                                        */
/* ------------------------------------------------------------------ */

function TeacherSection() {
  const [view, setView] = useState<ReportView>("overview");
  return (
    <Band id="teachers" dark className="scroll-mt-16">
      <div className={container}>
        <SectionHeading
          dark
          eyebrow="For teachers 教師"
          accent="pink"
          title={
            <>
              Print it for class. <Marker color="gold">See who practised.</Marker>
            </>
          }
          description="Share a session with your class, keep the answers to yourself, and follow every student's practice from one report."
        />

        <AnimatedSection className="mt-10">
          <motion.div variants={cardVariants}>
            <TeacherReportMock view={view} onView={setView} />
          </motion.div>
        </AnimatedSection>

        <AnimatedSection as="ul" className="mt-10 grid gap-8 md:grid-cols-3" staggerDelay={0.1}>
          <Point icon={Smartphone} dark title="Homework without accounts">
            Set it and share the code, or the QR on the worksheet. Students hear the discussion on their own
            phones with no sign-in at all — and keeping a copy to practise needs just a Google account.
          </Point>
          <Point icon={KeyRound} dark title="The answers stay yours">
            The class prints a student copy with every blank empty. Yours is the only one with the answers, in
            red — and for anyone else, your answers code is the only key to it.
          </Point>
          <Point icon={BarChart3} dark title="One practice report">
            Each student&apos;s best score on every exercise, their XP and rank, and who left a game half-way.
            Filter by period, version or exercise; export the table as CSV.
          </Point>
        </AnimatedSection>
        <p className="mt-8 text-center text-xs text-chalk/50">
          The report is part of the admin dashboard, which teacher accounts reach from the account menu.
        </p>
      </div>
    </Band>
  );
}

/* ------------------------------------------------------------------ */
/* Guided mode                                                         */
/* ------------------------------------------------------------------ */

const GUIDED_STEPS = [
  {
    icon: ListChecks,
    title: "AI reads your paper",
    desc: "Upload a past paper, a photo or a DOCX — or just type a topic. Guided mode picks out the topic, the background and every question prompt.",
  },
  {
    icon: Lightbulb,
    title: "You think, it asks",
    desc: "One question at a time. Stuck? Tap “I'm not sure” for guiding questions that point your thinking without giving the answer away.",
  },
  {
    icon: Sprout,
    title: "Write in any words you like",
    desc: "English, Chinese or both. Short notes are fine — every idea counts, and there is no wrong answer.",
  },
  {
    icon: Users,
    title: "AI grows your ideas",
    desc: "The candidates agree, build on and politely challenge your points. The Study Notes show how each idea was developed — and their Ideas section is where your worksheet's sentences come from.",
  },
];

function GuidedSection() {
  return (
    <Band id="guided" className="scroll-mt-16">
      <div className={container}>
        <SectionHeading
          eyebrow="Guided mode"
          accent="gold"
          title="Your ideas first. AI helps you grow them."
          description="Most tools hand you a model answer to memorise. Guided mode makes you think first — just like in the real exam — then builds the discussion around what you wrote."
        />
        <div className="mt-10 grid items-center gap-10 lg:grid-cols-12 lg:gap-12">
          <AnimatedSection className="flex flex-col gap-6 lg:col-span-5">
            <motion.div variants={cardVariants} {...picture("The How would you like to work toggle, with Guided mode chosen over Quick mode.")}>
              <ModeToggleMock />
            </motion.div>
            <motion.p variants={cardVariants} className="-mt-2 text-center text-xs text-muted-foreground">
              Guided thinking is free — credits are only used when you generate.
            </motion.p>
            <AnimatedSection as="ul" className="flex flex-col gap-5" staggerDelay={0.08}>
              {GUIDED_STEPS.map(({ icon, title, desc }) => (
                <Point key={title} icon={icon} title={title}>
                  {desc}
                </Point>
              ))}
            </AnimatedSection>
          </AnimatedSection>

          <AnimatedSection className="lg:col-span-7">
            <motion.div
              variants={cardVariants}
              {...picture(
                "A Guided mode session: the question in front of the student, their own idea in Chinese and English, how Candidate C developed it, and the phrases it was polished into."
              )}
            >
              <div className="lg:pl-6">
                <IdeaGrowthCard />
              </div>
            </motion.div>
          </AnimatedSection>
        </div>
      </div>
    </Band>
  );
}

/* ------------------------------------------------------------------ */
/* Adjust Level                                                        */
/* ------------------------------------------------------------------ */

const ADJUST_POINTS = [
  {
    icon: Layers,
    title: "Everything changes together",
    desc: "Audio, transcript, Study Notes and worksheet are rewritten as one, so the vocabulary table, the strategies and every exercise match what you hear.",
  },
  {
    icon: SlidersHorizontal,
    title: "Same ideas, new language",
    desc: "The arguments, speakers and length stay put. Simpler uses everyday words and short sentences; Advanced reaches for richer vocabulary and more complex structures.",
  },
  {
    icon: RotateCcw,
    title: "Every version is kept",
    desc: "Switch between levels any time in History, export any version to Word, and share all of them through the same access code.",
  },
];

function AdjustSection({ adjustCost, adjustResponseCost }: { adjustCost: number; adjustResponseCost: number }) {
  return (
    <Band id="adjust" white className="scroll-mt-16">
      <div className={container}>
        <SectionHeading
          eyebrow="Adjust Level 調整程度"
          accent="violet"
          title="Too hard or too easy? Change the level."
          description="One tap rewrites the audio, transcript and Study Notes to suit your English level — and makes that level its own worksheet."
        />
        <AnimatedSection className="mt-10">
          <motion.div
            variants={cardVariants}
            {...picture("The Adjust Level card's three levels, each with the same sentence at that level and the three games of its own worksheet.")}
          >
            <LevelLadder />
          </motion.div>
        </AnimatedSection>
        <p className="mt-1 text-center font-label text-xs text-muted-foreground md:hidden">Swipe to compare the levels →</p>
        <AnimatedSection as="ul" className="mx-auto mt-8 grid max-w-5xl gap-6 sm:grid-cols-3" staggerDelay={0.1}>
          {ADJUST_POINTS.map(({ icon, title, desc }) => (
            <Point key={title} icon={icon} title={title}>
              {desc}
            </Point>
          ))}
        </AnimatedSection>
        <p className="mx-auto mt-8 flex max-w-3xl flex-wrap items-center justify-center gap-x-2 gap-y-1 text-center text-xs text-muted-foreground">
          <Coins className="h-3.5 w-3.5 text-amber-500" aria-hidden />
          <span>
            {costLabel(adjustCost, "discussion version")} · {costLabel(adjustResponseCost, "response version")} ·
            free with your own API key
          </span>
        </p>
      </div>
    </Band>
  );
}

/* ------------------------------------------------------------------ */
/* Listen anywhere                                                     */
/* ------------------------------------------------------------------ */

const LISTEN_POINTS = [
  {
    icon: QrCode,
    title: "A code and a QR for every session",
    desc: "They appear next to the audio in the app, on the Word export — and on the worksheet itself. Nothing extra to set up.",
  },
  {
    icon: Headphones,
    title: "Opens on any phone, no sign-in",
    desc: "Scan the QR code or type the six-character code on the Listen page to hear the audio and read the task, transcript and Study Notes.",
  },
  {
    icon: Ear,
    title: "Made for Listen & Fill",
    desc: "The QR code is printed right above Exercise 1, so homework comes with the recording the blanks are cut from.",
  },
  {
    icon: ArrowRight,
    title: "Keep a copy, worksheet and all",
    desc: "Sign in on the listening page to keep the session in your history, with its worksheet and online practice. The copy is yours alone.",
  },
];

function ListenSection() {
  return (
    <Band id="listen" className="scroll-mt-16">
      <div className={container}>
        <SectionHeading
          eyebrow="Listen 隨時隨地聽"
          accent="teal"
          title="Scan once. Listen anywhere."
          description="No sign-in needed: every session gets an access code and a QR code that open a public page with the audio, transcript and Study Notes."
        />
        <div className="mt-10 grid items-center gap-10 lg:grid-cols-12">
          <AnimatedSection className="lg:col-span-7">
            <motion.div
              variants={cardVariants}
              {...picture(
                "The Audio card of a session with its access code and QR code, the corner of a printed worksheet carrying the same QR code, and a phone showing the Listen & Study page."
              )}
            >
              <div className="grid gap-5 sm:grid-cols-[1.15fr_0.85fr]">
                <div className="flex flex-col gap-5">
                  <AudioCardMock />
                  <div className="hidden sm:block sm:max-w-[320px]">
                    <WorksheetQrCard />
                  </div>
                </div>
                <ListenPhone />
              </div>
            </motion.div>
          </AnimatedSection>
          <AnimatedSection as="ul" className="flex flex-col gap-6 lg:col-span-5" staggerDelay={0.1}>
            {LISTEN_POINTS.map(({ icon, title, desc }) => (
              <Point key={title} icon={icon} title={title}>
                {desc}
              </Point>
            ))}
          </AnimatedSection>
        </div>
      </div>
    </Band>
  );
}

/* ------------------------------------------------------------------ */
/* Final CTA                                                           */
/* ------------------------------------------------------------------ */

function FinalCta({
  welcomeCredits,
  generationCost,
  responseCost,
  worksheetCost,
}: Pick<LandingPageProps, "welcomeCredits" | "generationCost" | "responseCost" | "worksheetCost">) {
  return (
    <section className="relative overflow-hidden bg-ink py-16 text-chalk sm:py-24">
      <div
        aria-hidden
        className="pointer-events-none absolute inset-0 bg-[repeating-linear-gradient(to_bottom,transparent_0,transparent_35px,rgb(244_245_241/0.045)_35px,rgb(244_245_241/0.045)_36px)]"
      />
      <div className={cn(container, "relative")}>
        <AnimatedSection className="mx-auto max-w-3xl text-center">
          <motion.h2
            variants={cardVariants}
            className="font-display text-4xl leading-[1.02] font-extrabold tracking-[-0.03em] text-balance sm:text-6xl"
          >
            Ready to speak like a <span className="text-gold">5**</span>?
          </motion.h2>
          <motion.p variants={cardVariants} className="mx-auto mt-5 max-w-xl text-lg leading-relaxed text-chalk/70">
            Think it through, hear it discussed, pick your level, then practise it until it sticks — for both
            parts of HKDSE Paper 4.
          </motion.p>
          <motion.div variants={cardVariants} className="mt-8">
            <SignInButton>
              <GoogleIcon />
              Sign in with Google
              <ArrowRight className="ml-1" aria-hidden />
            </SignInButton>
          </motion.div>
          <motion.p variants={cardVariants} className="mt-5 text-sm text-chalk/60">
            {`${creditsLine(welcomeCredits, {
              discussion: generationCost,
              response: responseCost,
              worksheet: worksheetCost,
            })}.`}
          </motion.p>
        </AnimatedSection>
      </div>
    </section>
  );
}

/* ------------------------------------------------------------------ */
/* Page                                                                */
/* ------------------------------------------------------------------ */

export function LandingPage({
  welcomeCredits,
  generationCost,
  responseCost,
  adjustCost,
  adjustResponseCost,
  worksheetCost,
  practiceCoachCost,
}: LandingPageProps) {
  return (
    <MotionConfig reducedMotion="user">
      <div className="relative font-body">
        <Hero welcomeCredits={welcomeCredits} generationCost={generationCost} responseCost={responseCost} worksheetCost={worksheetCost} />
        <JourneySection />
        <PlaySection worksheetCost={worksheetCost} practiceCoachCost={practiceCoachCost} />
        <PrintSection worksheetCost={worksheetCost} />
        <TeacherSection />
        <GuidedSection />
        <AdjustSection adjustCost={adjustCost} adjustResponseCost={adjustResponseCost} />
        <ListenSection />
        <FinalCta welcomeCredits={welcomeCredits} generationCost={generationCost} responseCost={responseCost} worksheetCost={worksheetCost} />
      </div>
    </MotionConfig>
  );
}
