"use client";

import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import Link from "next/link";
import { motion } from "motion/react";
import { ArrowLeft, Flame, Lightbulb, Loader2, RotateCcw, Sparkles, Star, Zap } from "lucide-react";
import { Button } from "@/components/ui/button";
import { useCredits } from "@/hooks/use-credits";
import { cn, formatCredits } from "@/lib/utils";
import { MAX_HINTS, percentOf, starsFor } from "@/lib/worksheet/practice";
import type { ContentLevel, WorksheetExercise } from "@/types";

export const ACCENTS: Record<
  WorksheetExercise,
  { bg: string; soft: string; text: string; ring: string; solid: string }
> = {
  blanks: {
    bg: "bg-sky-500",
    soft: "bg-sky-50 dark:bg-sky-950/60",
    text: "text-sky-700 dark:text-sky-300",
    ring: "ring-sky-300 dark:ring-sky-700",
    solid: "bg-sky-600 text-white hover:bg-sky-600/90",
  },
  scramble: {
    bg: "bg-violet-500",
    soft: "bg-violet-50 dark:bg-violet-950/60",
    text: "text-violet-700 dark:text-violet-300",
    ring: "ring-violet-300 dark:ring-violet-700",
    solid: "bg-violet-600 text-white hover:bg-violet-600/90",
  },
  matching: {
    bg: "bg-pink-500",
    soft: "bg-pink-50 dark:bg-pink-950/60",
    text: "text-pink-700 dark:text-pink-300",
    ring: "ring-pink-300 dark:ring-pink-700",
    solid: "bg-pink-600 text-white hover:bg-pink-600/90",
  },
};

export interface Coaching {
  message: string;
  chinese: string;
}

export interface CoachQuestion {
  mode: "hint" | "feedback";
  kind: "blank" | "scramble" | "translate" | "match";
  ref: { turn?: number; prompt?: number; idea?: number; sentence?: number; pair?: number };
  answer: string[];
  /** translate: blanks accepted as right although they differ from the worksheet's word. */
  alternatives?: number[];
  correct?: boolean;
  final?: boolean;
  hintLevel?: number;
}

/** Calls the AI tutor for hints and feedback; null when it could not answer. */
export function useCoach(sessionId: string, level: ContentLevel) {
  const { refreshBalance } = useCredits();
  const [cost, setCost] = useState<number | null>(null);

  useEffect(() => {
    let cancelled = false;
    fetch("/api/worksheet/coach")
      .then((res) => (res.ok ? res.json() : null))
      .then((data: { cost?: number } | null) => {
        if (!cancelled && data && typeof data.cost === "number") setCost(data.cost);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, []);

  const ask = useCallback(
    async (question: CoachQuestion): Promise<Coaching | { error: string }> => {
      try {
        const res = await fetch("/api/worksheet/coach", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ sessionId, level, ...question }),
        });
        const data = await res.json().catch(() => ({}));
        refreshBalance();
        if (!res.ok) {
          return {
            error:
              res.status === 402
                ? "Not enough credits for the AI tutor. You can keep playing without it."
                : data.error || "The AI tutor could not answer just now.",
          };
        }
        return { message: data.message, chinese: data.chinese };
      } catch {
        return { error: "The AI tutor could not be reached." };
      }
    },
    [sessionId, level, refreshBalance]
  );

  /** Which typed words the AI accepts for a translation's blanks; null when it could not tell. */
  const judge = useCallback(
    async (ref: CoachQuestion["ref"], answer: string[]): Promise<boolean[] | null> => {
      try {
        const res = await fetch("/api/worksheet/judge", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ sessionId, level, ref, answer }),
        });
        const data = await res.json().catch(() => ({}));
        refreshBalance();
        if (!res.ok || !Array.isArray(data.accepted)) return null;
        return data.accepted.map((value: unknown) => value === true);
      } catch {
        return null;
      }
    },
    [sessionId, level, refreshBalance]
  );

  return { ask, judge, cost };
}

export type CoachState =
  | { status: "idle" }
  | { status: "loading" }
  | { status: "ready"; coaching: Coaching }
  | { status: "failed"; error: string };

/** One tutor message at a time; an answer to a question that was replaced is dropped. */
export function useCoachMessage(ask: ReturnType<typeof useCoach>["ask"]) {
  const [state, setState] = useState<CoachState>({ status: "idle" });
  const latest = useRef(0);

  const request = useCallback(
    async (question: CoachQuestion) => {
      const id = ++latest.current;
      setState({ status: "loading" });
      const result = await ask(question);
      if (id !== latest.current) return;
      setState("error" in result ? { status: "failed", error: result.error } : { status: "ready", coaching: result });
    },
    [ask]
  );

  const clear = useCallback(() => {
    latest.current++;
    setState({ status: "idle" });
  }, []);

  return { state, request, clear };
}

export type Tone = "good" | "bad" | "hint" | "info";

const TONES: Record<Tone, string> = {
  good: "border-emerald-300 bg-emerald-50 text-emerald-950 dark:border-emerald-800 dark:bg-emerald-950/50 dark:text-emerald-50",
  bad: "border-rose-300 bg-rose-50 text-rose-950 dark:border-rose-800 dark:bg-rose-950/50 dark:text-rose-50",
  hint: "border-amber-300 bg-amber-50 text-amber-950 dark:border-amber-800 dark:bg-amber-950/50 dark:text-amber-50",
  info: "border-border bg-muted text-foreground",
};

/** The verdict line, the tutor's explanation and what to do next. */
export function FeedbackCard({
  tone,
  title,
  coach,
  detail,
  children,
}: {
  tone: Tone;
  title: string;
  coach: CoachState;
  /** Shown while the tutor is loading or when it fails: the answer or clue worked out locally. */
  detail?: string;
  children?: ReactNode;
}) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 12, scale: 0.98 }}
      animate={{ opacity: 1, y: 0, scale: 1 }}
      transition={{ type: "spring", stiffness: 380, damping: 26 }}
      role="status"
      aria-live="polite"
      className={cn("space-y-2 rounded-2xl border-2 p-4 text-sm", TONES[tone])}
    >
      <p className="text-base font-bold">{title}</p>
      {detail && <p className="font-medium">{detail}</p>}
      {coach.status === "loading" && (
        <p className="flex items-center gap-2 opacity-80">
          <Loader2 className="size-4 animate-spin" />
          Your AI tutor is thinking…
        </p>
      )}
      {coach.status === "ready" && (
        <div className="space-y-1">
          <p className="leading-relaxed">{coach.coaching.message}</p>
          {coach.coaching.chinese && <p className="opacity-80">{coach.coaching.chinese}</p>}
        </div>
      )}
      {coach.status === "failed" && <p className="opacity-80">{coach.error}</p>}
      {children}
    </motion.div>
  );
}

export function HintButton({
  used,
  disabled,
  cost,
  penalty,
  onClick,
}: {
  used: number;
  disabled?: boolean;
  cost: number | null;
  penalty: number;
  onClick: () => void;
}) {
  const left = MAX_HINTS - used;
  return (
    <Button
      type="button"
      variant="outline"
      onClick={onClick}
      disabled={disabled || left <= 0}
      className="h-10 gap-1.5 border-2 border-amber-300 bg-amber-50 px-3 text-amber-900 hover:bg-amber-100 dark:border-amber-700 dark:bg-amber-950/40 dark:text-amber-100"
      title={`A hint costs ${penalty} points${cost ? ` and ${formatCredits(cost)} credits` : ""}`}
    >
      <Lightbulb className="size-4" />
      {left <= 0 ? "No hints left" : `Hint (${left} left)`}
    </Button>
  );
}

export function ExerciseHeader({
  exercise,
  title,
  index,
  total,
  xp,
  streak,
  backHref,
  onExit,
  onRestart,
}: {
  exercise: WorksheetExercise;
  title: string;
  /** Items finished so far. */
  index: number;
  total: number;
  xp: number;
  streak: number;
  backHref?: string;
  onExit?: () => void;
  /** Offered when the run was resumed: throws the paused run away and starts fresh. */
  onRestart?: () => void;
}) {
  const accent = ACCENTS[exercise];
  const percent = total > 0 ? Math.round((index / total) * 100) : 0;
  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between gap-2">
        {backHref ? (
          <Link href={backHref}>
            <Button variant="ghost" size="sm" className="gap-1">
              <ArrowLeft className="size-4" />
              Back
            </Button>
          </Link>
        ) : (
          <Button variant="ghost" size="sm" className="gap-1" onClick={onExit}>
            <ArrowLeft className="size-4" />
            Games
          </Button>
        )}
        <h2 className={cn("truncate text-base font-bold", accent.text)}>{title}</h2>
        <ScoreChips xp={xp} streak={streak} />
      </div>
      <div
        className="h-3 overflow-hidden rounded-full bg-muted"
        role="progressbar"
        aria-valuemin={0}
        aria-valuemax={total}
        aria-valuenow={index}
        aria-label="Progress"
      >
        <motion.div
          className={cn("h-full rounded-full", accent.bg)}
          initial={false}
          animate={{ width: `${percent}%` }}
          transition={{ type: "spring", stiffness: 160, damping: 22 }}
        />
      </div>
      <div className="flex items-center justify-between gap-2">
        <p className="text-xs text-muted-foreground">
          {Math.min(index + 1, total)} / {total}
        </p>
        {onRestart && (
          <Button variant="ghost" size="xs" onClick={onRestart} className="text-muted-foreground">
            <RotateCcw className="size-3" />
            Start over
          </Button>
        )}
      </div>
    </div>
  );
}

export function ScoreChips({ xp, streak }: { xp: number; streak: number }) {
  return (
    <div className="flex shrink-0 items-center gap-1.5 text-sm font-bold">
      <span className="flex items-center gap-1 rounded-full bg-amber-100 px-2.5 py-1 text-amber-800 dark:bg-amber-950 dark:text-amber-200">
        <Zap className="size-4" />
        {xp}
      </span>
      <span
        className={cn(
          "flex items-center gap-1 rounded-full px-2.5 py-1",
          streak >= 3
            ? "bg-orange-100 text-orange-700 dark:bg-orange-950 dark:text-orange-300"
            : "bg-muted text-muted-foreground"
        )}
        title="Answers right the first time, in a row"
      >
        <Flame className="size-4" />
        {streak}
      </span>
    </div>
  );
}

export function Stars({ count, size = "size-5" }: { count: number; size?: string }) {
  return (
    <span className="inline-flex" aria-label={`${count} of 3 stars`}>
      {[1, 2, 3].map((n) => (
        <Star
          key={n}
          className={cn(
            size,
            n <= count ? "fill-amber-400 text-amber-400" : "fill-transparent text-muted-foreground/40"
          )}
        />
      ))}
    </span>
  );
}

const CONFETTI_COLORS = ["#f59e0b", "#10b981", "#0ea5e9", "#8b5cf6", "#ec4899", "#ef4444"];

export function Confetti() {
  const pieces = useMemo(
    () =>
      Array.from({ length: 36 }, (_, i) => ({
        id: i,
        left: (i * 97) % 100,
        delay: ((i * 37) % 60) / 100,
        duration: 1.8 + ((i * 53) % 100) / 100,
        drift: ((i * 29) % 80) - 40,
        rotate: ((i * 71) % 720) - 360,
        color: CONFETTI_COLORS[i % CONFETTI_COLORS.length],
      })),
    []
  );
  return (
    <div aria-hidden className="pointer-events-none fixed inset-0 z-50 overflow-hidden">
      {pieces.map((piece) => (
        <motion.span
          key={piece.id}
          className="absolute top-0 block h-3 w-2 rounded-sm"
          style={{ left: `${piece.left}%`, backgroundColor: piece.color }}
          initial={{ y: -20, opacity: 1, rotate: 0 }}
          animate={{ y: "105vh", x: piece.drift, rotate: piece.rotate, opacity: [1, 1, 0] }}
          transition={{ duration: piece.duration, delay: piece.delay, ease: "easeIn" }}
        />
      ))}
    </div>
  );
}

export interface FinishedRun {
  points: number;
  max: number;
}

export function ResultScreen({
  exercise,
  title,
  result,
  bonusXp,
  best,
  onReplay,
  onExit,
}: {
  exercise: WorksheetExercise;
  title: string;
  result: FinishedRun;
  bonusXp: number;
  best: { percent: number } | null;
  onReplay: () => void;
  onExit: () => void;
}) {
  const percent = percentOf(result.points, result.max);
  const stars = starsFor(percent);
  const accent = ACCENTS[exercise];
  const headline =
    stars === 3
      ? "Perfect performance!"
      : stars === 2
        ? "Great job!"
        : stars === 1
          ? "Nice effort!"
          : "Good start, try again!";
  const isBest = !best || percent >= best.percent;

  return (
    <div className="mx-auto max-w-md space-y-5 py-6 text-center">
      {stars >= 2 && <Confetti />}
      <motion.div
        initial={{ scale: 0.6, opacity: 0 }}
        animate={{ scale: 1, opacity: 1 }}
        transition={{ type: "spring", stiffness: 260, damping: 16 }}
        className={cn("rounded-3xl p-6 ring-2", accent.soft, accent.ring)}
      >
        <p className={cn("text-sm font-semibold uppercase tracking-wide", accent.text)}>{title}</p>
        <h2 className="mt-1 text-2xl font-extrabold">{headline}</h2>
        <div className="my-4 flex justify-center gap-1">
          {[1, 2, 3].map((n) => (
            <motion.span
              key={n}
              initial={{ scale: 0, rotate: -40 }}
              animate={{ scale: 1, rotate: 0 }}
              transition={{ delay: 0.25 + n * 0.2, type: "spring", stiffness: 300, damping: 12 }}
            >
              <Star
                className={cn(
                  "size-12",
                  n <= stars ? "fill-amber-400 text-amber-400" : "fill-transparent text-muted-foreground/40"
                )}
              />
            </motion.span>
          ))}
        </div>
        <p className="text-4xl font-black tabular-nums">{percent}%</p>
        <p className="text-sm text-muted-foreground">
          {result.points} of {result.max} points
          {bonusXp > 0 ? ` · +${bonusXp} streak bonus XP` : ""}
        </p>
        {best && (
          <p className="mt-2 text-xs font-medium text-muted-foreground">
            {isBest && percent > best.percent
              ? "New personal best!"
              : `Your best: ${Math.max(best.percent, percent)}%`}
          </p>
        )}
        {!best && <p className="mt-2 text-xs font-medium text-muted-foreground">Your first score is saved as your best.</p>}
      </motion.div>
      <div className="flex flex-wrap justify-center gap-2">
        <Button onClick={onReplay} className={cn("h-11 gap-1.5 px-5 text-base", accent.solid)}>
          <Sparkles className="size-4" />
          Play again
        </Button>
        <Button variant="outline" onClick={onExit} className="h-11 px-5 text-base">
          All games
        </Button>
      </div>
    </div>
  );
}
