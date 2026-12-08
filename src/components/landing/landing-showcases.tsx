"use client";

import { ArrowRight, BookOpen, ClipboardList, Download, FileText, Headphones, KeyRound, Lightbulb, Play, Sparkles, Sprout, Zap } from "lucide-react";
import { motion, type Variants } from "motion/react";
import { EXERCISE_LABELS } from "@/lib/worksheet/practice";
import { cn } from "@/lib/utils";
import {
  ACCENTS,
  MockButton,
  SPEAKER_ROW,
  listenUrl,
  mockApp,
  mockCard,
  mockCardTitle,
  useQr,
} from "@/components/landing/landing-mocks";
import { GAMES, QrQuickLink } from "@/components/landing/landing-practice-mocks";
import {
  BLANK_TURNS,
  KEY_TURN,
  SAMPLE_CODE,
  SAMPLE_ITEMS,
  SAMPLE_TITLE,
  SAMPLE_TOPIC,
} from "@/components/landing/landing-sample";

/**
 * Mockups of a session itself: the thinking that starts it, the transcript,
 * its levels, and the page a QR code opens. Wording follows the components in
 * `src/components/discuss`, `history/session-tabs.tsx` and `app/listen`.
 */

const rise: Variants = {
  hidden: { opacity: 0, y: 22 },
  visible: { opacity: 1, y: 0, transition: { duration: 0.6, ease: [0.22, 1, 0.36, 1] } },
};

/* ------------------------------------------------------------------ */
/* Guided mode                                                         */
/* ------------------------------------------------------------------ */

const MODES = [
  {
    icon: Sprout,
    title: "Guided mode",
    desc: "Share your own ideas first, then AI helps you grow them",
    active: true,
  },
  {
    icon: Zap,
    title: "Quick mode",
    desc: "AI writes it all for you right away",
    active: false,
  },
];

/** Mirrors the in-app "How would you like to work?" toggle, Guided first. */
export function ModeToggleMock({ className }: { className?: string }) {
  return (
    <div className={cn(mockCard, "@container", mockApp, className)}>
      <p className="mb-3 px-4 text-sm font-medium">How would you like to work?</p>
      <div className="grid gap-3 px-4 @lg:grid-cols-2">
        {MODES.map((mode) => (
          <div
            key={mode.title}
            className={cn(
              "rounded-xl border p-3",
              mode.active ? "border-neutral-900 bg-neutral-900/5 ring-2 ring-neutral-900/25" : "bg-white"
            )}
          >
            <div className="flex items-center gap-1.5 font-medium">
              <mode.icon className="h-4 w-4 shrink-0" />
              {mode.title}
            </div>
            <div className="mt-0.5 text-xs text-neutral-500">{mode.desc}</div>
          </div>
        ))}
      </div>
    </div>
  );
}

/** The topic, how far in the student is, and the question in front of them. */
function GuidedPrompt() {
  return (
    <>
      <div className="space-y-1">
        <p className="text-xs font-medium uppercase tracking-wide text-neutral-500">Today&apos;s topic</p>
        <p className="font-medium leading-snug">{SAMPLE_TOPIC}</p>
      </div>
      <div className="mt-3 space-y-1.5">
        <div className="h-2 w-full overflow-hidden rounded-full bg-neutral-900/10">
          <div className="h-full w-1/2 rounded-full bg-neutral-900" />
        </div>
        <p className="text-xs text-neutral-500">Question 2 of 4</p>
      </div>
      <div className="mt-4 rounded-xl border-l-4 border-neutral-900 bg-neutral-900/5 p-4">
        <p className="mb-1 text-sm text-neutral-500">Great job so far! Let&apos;s keep going.</p>
        <p className="text-lg leading-snug font-semibold">What problems could the policy cause?</p>
      </div>
    </>
  );
}

/** What the student typed, in whatever words came to mind. */
function YourIdea({ compact = false }: { compact?: boolean }) {
  return (
    <div className={cn("rounded-xl border border-emerald-300/60 bg-emerald-50", compact ? "mt-3 p-3" : "mt-4 p-4")}>
      <p className="mb-1 text-xs font-semibold uppercase tracking-wide text-emerald-700">Your idea 你的想法</p>
      {/* Short where the note is small, as in the hero. */}
      <p className="leading-relaxed">
        {compact ? "好難 contact 屋企人，有急事點算？" : "好難 contact 屋企人，有急事點算？有學生會偷偷帶電話返學"}
      </p>
    </div>
  );
}

/** The first screen of Guided mode; compact, it is small enough to sit in the hero. */
export function IdeaNote({ compact = false, className }: { compact?: boolean; className?: string }) {
  return (
    <div className={cn(mockCard, "px-4", mockApp, className)}>
      {compact ? (
        <>
          <div className="flex items-center gap-2 text-xs text-neutral-500">
            <span className="flex shrink-0 items-center gap-1 font-semibold text-emerald-700">
              <Sprout className="size-3.5" />
              Guided
            </span>
            <span className="h-1.5 flex-1 overflow-hidden rounded-full bg-neutral-900/10">
              <span className="block h-full w-1/2 rounded-full bg-neutral-900" />
            </span>
            Question 2 of 4
          </div>
          <div className="mt-3 rounded-xl border-l-4 border-neutral-900 bg-neutral-900/5 p-3">
            <p className="text-base leading-snug font-semibold">What problems could the policy cause?</p>
          </div>
          <YourIdea compact />
        </>      ) : (
        <>
          <GuidedPrompt />
          <YourIdea />
        </>
      )}
    </div>
  );
}

const UPGRADES: [string, string][] = [
  ["contact 屋企人", "reach their parents in an emergency"],
  ["偷偷帶電話返學", "sneak a phone in"],
];

/** The heart of Guided mode: a rough student idea growing into exam English. */
export function IdeaGrowthCard({ className }: { className?: string }) {
  return (
    <div className={cn(mockCard, "px-4", mockApp, className)}>
      <GuidedPrompt />
      <YourIdea />

      <div className="my-4 flex items-center gap-3 text-emerald-600">
        <span className="h-px flex-1 bg-gradient-to-r from-transparent via-emerald-400/60 to-transparent" />
        <span className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide">
          <Sparkles className="h-3.5 w-3.5" />
          AI grows it
        </span>
        <span className="h-px flex-1 bg-gradient-to-r from-transparent via-emerald-400/60 to-transparent" />
      </div>

      <div className="rounded-xl border border-neutral-200 bg-neutral-50 p-4">
        <p className="mb-1 text-xs font-semibold uppercase tracking-wide text-neutral-500">
          How it was developed 如何發展
        </p>
        <p className="mb-1.5 text-xs font-semibold text-emerald-600">Candidate C</p>
        <p className="text-sm leading-relaxed">
          That&apos;s a fair point, although a total ban could backfire. If students can&apos;t reach their parents in an
          emergency, many will simply sneak a phone in instead.
        </p>
      </div>

      <div className="mt-3 space-y-1.5 text-xs">
        {UPGRADES.map(([rough, polished]) => (
          <div key={rough} className="flex flex-wrap items-center gap-1.5">
            <span className="rounded-md bg-neutral-100 px-2 py-1 text-neutral-500 line-through decoration-rose-400/70">
              {rough}
            </span>
            <ArrowRight className="h-3.5 w-3.5 text-neutral-500" />
            <span className="rounded-md border border-b-2 border-violet-200 bg-violet-50 px-2 py-1 font-medium text-violet-800">
              {polished}
            </span>
          </div>
        ))}
      </div>

      <div className="mt-4 rounded-lg border border-amber-300/60 bg-amber-50 p-3">
        <p className="mb-1 flex items-center gap-1.5 text-xs font-medium text-amber-900">
          <Lightbulb className="h-3.5 w-3.5" />
          Questions to help you think
        </p>
        <ul className="list-disc space-y-0.5 pl-5 text-xs text-amber-900/90">
          <li>Who else would be affected by the ban?</li>
          <li>What could go wrong if phones are not allowed?</li>
        </ul>
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Transcript                                                          */
/* ------------------------------------------------------------------ */

/** The transcript of the sample discussion, the blanks of the worksheet marked in the key turn. */
export function TranscriptCard({
  turns,
  className,
}: {
  /** Indexes of the turns to show. */
  turns: number[];
  className?: string;
}) {
  return (
    <div className={cn(mockCard, "overflow-hidden", mockApp, className)}>
      <div className="px-4">
        <p className={mockCardTitle}>
          <FileText className="h-5 w-5" />
          Transcript 逐字稿
        </p>
      </div>
      <div className="mt-4 space-y-3 px-4">
        {turns.map((index) => {
          const item = SAMPLE_ITEMS[index];
          const blanked = BLANK_TURNS.find((turn) => turn.turn === index);
          return (
            <div key={index} className={cn("rounded-lg border-l-4 p-3", SPEAKER_ROW[item.speaker])}>
              <p className="text-sm font-semibold">{item.speaker}:</p>
              <p className="mt-1 text-sm">
                {blanked?.parts.map((part, i) =>
                  part.blank ? (
                    <span key={i} className={cn(index === KEY_TURN && "rounded-[3px] bg-gold/50 px-0.5")}>
                      {part.text}
                    </span>
                  ) : (
                    <span key={i}>{part.text}</span>
                  )
                ) ?? item.text}
              </p>
            </div>
          );
        })}
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Adjust Level                                                        */
/* ------------------------------------------------------------------ */

const LEVELS = [
  {
    key: "simpler",
    label: "Simpler 簡單",
    hint: "Tap to generate",
    cefr: "CEFR A2–B1",
    sample:
      "I don't think the school should ban phones, because students may need to call their parents if something urgent happens.",
    accent: "border-teal-500 text-teal-700",
  },
  {
    key: "original",
    label: "Original 原版",
    hint: "As first generated",
    cefr: "As generated for you",
    sample:
      "I'd argue against a complete ban, since students may well need to contact their parents if something urgent comes up.",
    accent: "border-neutral-400 text-neutral-500",
  },
  {
    key: "advanced",
    label: "Advanced 進階",
    hint: "Tap to generate",
    cefr: "CEFR B2–C1",
    sample:
      "Were the school to impose an outright ban, it would arguably overlook the fact that students may need to reach their parents at short notice.",
    accent: "border-violet-500 text-violet-700",
  },
];

/** The same idea at three levels, with the labels of the in-app Adjust Level card and each level's own worksheet. */
export function LevelLadder({ className }: { className?: string }) {
  return (
    // On a phone the levels sit in a row to swipe through; the next one peeks in at the edge.
    <div
      className={cn(
        "-mx-5 flex snap-x snap-mandatory gap-4 overflow-x-auto px-5 pb-4 [scrollbar-width:none] sm:mx-0 sm:px-0 md:grid md:grid-cols-3 md:overflow-visible md:pb-0 [&::-webkit-scrollbar]:hidden",
        className
      )}
    >
      {LEVELS.map((level) => {
        const isActive = level.key === "original";
        return (
          <motion.div
            key={level.key}
            variants={rise}
            className="flex min-w-[82%] shrink-0 snap-start flex-col rounded-2xl bg-sheet p-4 ring-1 ring-ink/10 sm:min-w-[46%] md:min-w-0"
          >
            <div
              className={cn(
                "flex flex-col items-center gap-0.5 rounded-xl border px-3 py-2 text-center",
                isActive ? "border-neutral-900 bg-neutral-900 text-white" : "border-neutral-200 bg-white"
              )}
            >
              <span className="font-semibold">{level.label}</span>
              <span className="text-xs font-normal opacity-80">{level.hint}</span>
            </div>
            <div className={cn("mt-4 flex-1 border-l-2 pl-3", level.accent)}>
              <p className="text-[11px] font-semibold uppercase tracking-wide">{level.cefr}</p>
              <p className="mt-1 text-sm leading-relaxed text-foreground">{level.sample}</p>
            </div>
            <div className={cn("mt-4 rounded-xl border border-neutral-200 bg-white p-3", mockApp)}>
              <p className="flex items-center gap-1.5 text-xs font-semibold">
                <ClipboardList className="size-4" />
                Worksheet 工作紙
              </p>
              <ul className="mt-2 flex flex-wrap gap-1.5">
                {GAMES.map((game) => (
                  <li
                    key={game}
                    className={cn(
                      "inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-semibold",
                      ACCENTS[game].soft,
                      ACCENTS[game].text
                    )}
                  >
                    {EXERCISE_LABELS[game]}
                  </li>
                ))}
              </ul>
            </div>
          </motion.div>
        );
      })}
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Listen anywhere                                                     */
/* ------------------------------------------------------------------ */

function MockAudioBar() {
  return (
    <div className="flex items-center gap-3 rounded-lg border border-neutral-200 bg-white px-3 py-2.5">
      <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-neutral-900 text-white">
        <Play className="ml-0.5 h-4 w-4 fill-current" />
      </span>
      <div className="relative h-1.5 flex-1 rounded-full bg-neutral-200">
        <div className="h-full w-[42%] rounded-full bg-emerald-500" />
        <span className="absolute -top-[5px] left-[42%] h-3 w-3 -translate-x-1/2 rounded-full bg-emerald-500 ring-2 ring-white" />
      </div>
      <span className="shrink-0 font-mono text-xs text-neutral-500">1:32</span>
    </div>
  );
}

/** The Audio card of a session, with the access code and its QR code. */
export function AudioCardMock({ className }: { className?: string }) {
  const qr = useQr(listenUrl(SAMPLE_CODE));
  return (
    <div className={cn(mockCard, "gap-0", mockApp, className)}>
      <div className="flex items-center justify-between gap-2 border-b border-neutral-200 px-4 py-3">
        <p className={mockCardTitle}>
          <Headphones className="h-4 w-4" />
          Audio 錄音
        </p>
        <MockButton look="outline" size="sm">
          <Download />
          Download
        </MockButton>
      </div>
      <div className="space-y-3 p-4">
        <MockAudioBar />
        <div className="flex items-center justify-between gap-3 rounded-md bg-neutral-100 px-3 py-2">
          <div className="flex min-w-0 items-center gap-2">
            <KeyRound className="size-4 shrink-0 text-neutral-500" />
            <span className="shrink-0 text-sm text-neutral-500">Access Code:</span>
            <span className="text-sm font-mono font-bold tracking-widest">{SAMPLE_CODE}</span>
          </div>
          <span className="shrink-0 rounded bg-white p-0.5">
            {qr && (
              // eslint-disable-next-line @next/next/no-img-element
              <img src={qr} alt="QR code linking to the public listening page" width={48} height={48} className="size-12" />
            )}
          </span>
        </div>
      </div>
    </div>
  );
}

const PHONE_LEVELS: [string, string][] = [
  ["Simpler", "簡單"],
  ["Original", "原版"],
  ["Advanced", "進階"],
];

/** The public /listen page as seen on a phone after scanning the QR code. */
export function ListenPhone({ className }: { className?: string }) {
  return (
    <div
      className={cn(
        "mx-auto w-full max-w-[270px] rounded-[2.2rem] border-[6px] border-neutral-900 bg-white shadow-[0_30px_60px_-20px_rgb(8_16_32/0.65)]",
        mockApp,
        className
      )}
    >
      <div aria-hidden className="mx-auto mt-2 h-1.5 w-16 rounded-full bg-neutral-900" />
      <div className="space-y-3 p-4 pt-3">
        <p className="flex items-center justify-center gap-1.5 text-center text-sm font-bold">
          <Headphones className="h-4 w-4 shrink-0" />
          Listen &amp; Study
        </p>
        <div className="flex gap-2">
          <span className="flex-1 rounded-md border border-neutral-300 bg-white px-2 py-1.5 text-center font-mono text-xs font-bold tracking-widest">
            {SAMPLE_CODE}
          </span>
          <span className="rounded-md bg-neutral-900 px-2.5 py-1.5 text-xs font-medium text-white">Listen</span>
        </div>
        <div className="rounded-lg border border-neutral-200 bg-neutral-50 p-3">
          <p className="mb-2 text-xs font-semibold">{SAMPLE_TITLE}</p>
          <div className="flex items-center gap-2">
            <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-neutral-900 text-white">
              <Play className="ml-px h-3 w-3 fill-current" />
            </span>
            <div className="h-1 flex-1 rounded-full bg-neutral-200">
              <div className="h-full w-1/3 rounded-full bg-neutral-900" />
            </div>
          </div>
          <div className="mt-3 grid grid-cols-3 gap-1">
            {PHONE_LEVELS.map(([en, zh], i) => (
              <span
                key={en}
                className={cn(
                  "rounded-md border px-1 py-1 text-center text-[9px] leading-tight font-medium",
                  i === 1 ? "border-transparent bg-neutral-900 text-white" : "border-neutral-300 text-neutral-700"
                )}
              >
                <span className="block">{en}</span>
                <span className="block">{zh}</span>
              </span>
            ))}
          </div>
        </div>
        <span className="block rounded-md bg-neutral-900 px-3 py-1.5 text-center text-xs font-medium text-white">
          Keep as mine
        </span>
        <div className="rounded-lg border border-neutral-200 bg-neutral-50 p-3 text-xs">
          <p className="mb-1 font-semibold text-blue-700">Candidate A</p>
          <p className="leading-relaxed text-neutral-700">
            Good morning, everyone. Today we&apos;re discussing whether the school should ban phones…
          </p>
        </div>
        <div className="flex items-center justify-center gap-1.5 rounded-lg bg-gradient-to-br from-indigo-500 to-purple-600 p-3 text-center text-xs font-bold text-white">
          <BookOpen className="h-3.5 w-3.5 shrink-0" />
          Study Notes 學習筆記
        </div>
      </div>
      <div aria-hidden className="mx-auto mb-2 mt-1 h-1 w-24 rounded-full bg-neutral-900" />
    </div>
  );
}

/** The corner of a printed worksheet: its QR code opens the audio on any phone. */
export function WorksheetQrCard({ className }: { className?: string }) {
  return (
    <div
      className={cn(
        "landing-sheet-font rounded-sm bg-white p-4 shadow-[0_18px_40px_-18px_rgb(8_16_32/0.6)] ring-1 ring-neutral-900/10",
        className
      )}
    >
      <p className="mb-2 text-[10px] font-bold tracking-wide text-[#2563EB]">WORKSHEET</p>
      <p className="mb-3 text-[15px] leading-tight font-bold text-[#1F2937]">{SAMPLE_TITLE}</p>
      <div className="border-t-2 border-[#1F2937] pt-3">
        <QrQuickLink code={SAMPLE_CODE} size={13} />
      </div>
    </div>
  );
}

export function ListenShowcase({ className }: { className?: string }) {
  return (
    <div className={cn("grid items-center gap-6 sm:grid-cols-[1.15fr_0.85fr]", className)}>
      <AudioCardMock />
      <ListenPhone />
    </div>
  );
}
