"use client";

import { useCallback, useMemo, useState } from "react";
import Link from "next/link";
import { motion } from "motion/react";
import { ArrowLeft, Ear, Play, Puzzle, Shuffle, Trophy } from "lucide-react";
import { Button } from "@/components/ui/button";
import { AudioProvider } from "@/components/practice/practice-audio";
import { ListenAndFill, SentenceBuilder, StrategyMatch } from "@/components/practice/exercises";
import { ACCENTS, ScoreChips, Stars, useCoach } from "@/components/practice/practice-ui";
import { useRunSaver } from "@/components/practice/use-run-saver";
import { useProgress } from "@/components/practice/use-run";
import { runHasProgress, savedRunsStreak, savedRunsXp } from "@/lib/worksheet/run";
import { cn, formatCredits } from "@/lib/utils";
import {
  EXERCISE_LABELS,
  POINTS_PER_ITEM,
  buildBlankTurns,
  buildMatching,
  buildSentences,
  rankFor,
  starsFor,
} from "@/lib/worksheet/practice";
import type { PracticeData } from "@/lib/worksheet/practice-data";
import type {
  ContentLevel,
  PracticeRun,
  PracticeRuns,
  PracticeScores,
  WorksheetExercise,
} from "@/types";

const LEVEL_NAMES: Record<ContentLevel, string> = {
  simpler: "Simpler 簡單",
  original: "Original 原版",
  advanced: "Advanced 進階",
};

const GAMES: {
  id: WorksheetExercise;
  icon: typeof Ear;
  blurb: string;
}[] = [
  { id: "blanks", icon: Ear, blurb: "Listen to the discussion and catch the missing words" },
  { id: "scramble", icon: Shuffle, blurb: "Build sentences from tiles and translate from Chinese" },
  { id: "matching", icon: Puzzle, blurb: "Match each strategy with what the speaker really said" },
];

export function PracticeGame({ data }: { data: PracticeData }) {
  const { worksheet, items, sessionId, level } = data;
  const coach = useCoach(sessionId, level);
  // XP from paused runs is banked here too: it joins the worksheet total when the run finishes.
  const controls = useProgress(
    (worksheet.xp ?? 0) + savedRunsXp(worksheet.runs),
    savedRunsStreak(worksheet.runs)
  );
  const [playing, setPlaying] = useState<WorksheetExercise | null>(null);
  const [scores, setScores] = useState<PracticeScores>(worksheet.scores ?? {});
  const [runs, setRuns] = useState<PracticeRuns>(worksheet.runs ?? {});
  const saver = useRunSaver(sessionId, level);

  const handleSave = useCallback(
    (exercise: WorksheetExercise, run: PracticeRun | null) => {
      const stamped = run ? { ...run, savedAt: new Date().toISOString() } : null;
      setRuns((prev) => {
        const next = { ...prev };
        if (stamped && runHasProgress(stamped)) next[exercise] = stamped;
        else delete next[exercise];
        return next;
      });
      saver.queue(exercise, stamped);
    },
    [saver]
  );

  const sizes = useMemo<Record<WorksheetExercise, number>>(
    () => ({
      blanks: buildBlankTurns(items, worksheet).length,
      scramble: buildSentences(worksheet).length,
      matching: buildMatching(worksheet).strategies.length,
    }),
    [items, worksheet]
  );

  const finish = useCallback(
    async (exercise: WorksheetExercise, points: number, max: number, xp: number) => {
      try {
        const res = await fetch("/api/worksheet/score", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ sessionId, level, exercise, points, max, xp }),
        });
        if (!res.ok) return;
        const body = (await res.json()) as {
          worksheets: Partial<Record<ContentLevel, { scores?: PracticeScores }>>;
        };
        const saved = body.worksheets[level]?.scores;
        if (saved) setScores(saved);
        // The score route clears the finished run server-side; mirror that here.
        setRuns((prev) => {
          const next = { ...prev };
          delete next[exercise];
          return next;
        });
      } catch {
        // the score is still shown on the result screen; only the saved best is lost
      }
    },
    [sessionId, level]
  );

  const backHref = `/history/${sessionId}`;
  const rank = rankFor(controls.progress.xp);
  const rankSpan = rank.next === null ? 1 : rank.next - rank.from;
  const rankPercent =
    rank.next === null ? 100 : Math.round(((controls.progress.xp - rank.from) / rankSpan) * 100);

  const common = {
    worksheet,
    items,
    coach,
    controls,
    onFinish: finish,
    onExit: () => setPlaying(null),
  };
  // Stable per exercise: a new identity would re-fire the games' save effects.
  const save = useMemo(
    () => ({
      blanks: (run: PracticeRun | null) => handleSave("blanks", run),
      scramble: (run: PracticeRun | null) => handleSave("scramble", run),
      matching: (run: PracticeRun | null) => handleSave("matching", run),
    }),
    [handleSave]
  );

  let body;
  if (playing === "blanks") {
    body = (
      <ListenAndFill {...common} initial={runs.blanks ?? null} onSave={save.blanks} best={scores.blanks ?? null} />
    );
  } else if (playing === "scramble") {
    body = (
      <SentenceBuilder
        {...common}
        initial={runs.scramble ?? null}
        onSave={save.scramble}
        best={scores.scramble ?? null}
      />
    );
  } else if (playing === "matching") {
    body = (
      <StrategyMatch
        {...common}
        initial={runs.matching ?? null}
        onSave={save.matching}
        best={scores.matching ?? null}
      />
    );
  } else {
    body = (
      <div className="space-y-6">
        <div className="space-y-2 text-center">
          <h1 className="text-2xl font-extrabold sm:text-3xl">{data.title}</h1>
          <p className="text-sm text-muted-foreground">
            Practice time! · {LEVEL_NAMES[level]}
          </p>
        </div>

        <div className="rounded-2xl bg-gradient-to-r from-amber-100 to-orange-100 p-4 dark:from-amber-950/60 dark:to-orange-950/60">
          <div className="flex items-center justify-between gap-3">
            <div className="flex items-center gap-2 font-bold">
              <Trophy className="size-5 text-amber-600 dark:text-amber-300" />
              {rank.title}
            </div>
            <ScoreChips xp={controls.progress.xp} streak={controls.progress.streak} />
          </div>
          <div className="mt-3 h-2.5 overflow-hidden rounded-full bg-white/70 dark:bg-black/30">
            <motion.div
              className="h-full rounded-full bg-amber-500"
              initial={false}
              animate={{ width: `${rankPercent}%` }}
              transition={{ type: "spring", stiffness: 140, damping: 20 }}
            />
          </div>
          <p className="mt-1 text-xs text-muted-foreground">
            {rank.next === null
              ? "Top rank reached!"
              : `${rank.next - controls.progress.xp} XP to the next rank`}
          </p>
        </div>

        <ul className="grid gap-4 sm:grid-cols-3">
          {GAMES.map((game, i) => {
            const accent = ACCENTS[game.id];
            const score = scores[game.id];
            const Icon = game.icon;
            const count = sizes[game.id];
            // Listen & Fill needs the recording: without it the exercise is off.
            const off = game.id === "blanks" && !data.audioUrl;
            const unit = game.id === "blanks" ? "turns" : game.id === "scramble" ? "sentences" : "pairs";
            return (
              <motion.li
                key={game.id}
                initial={{ opacity: 0, y: 16 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ delay: i * 0.08, type: "spring", stiffness: 260, damping: 22 }}
              >
                <button
                  type="button"
                  disabled={off}
                  onClick={() => setPlaying(game.id)}
                  className={cn(
                    "group flex h-full w-full flex-col items-start gap-3 rounded-3xl p-5 text-left ring-2 transition-transform outline-none hover:-translate-y-1 focus-visible:ring-4",
                    off && "cursor-not-allowed opacity-60 hover:translate-y-0",
                    accent.soft,
                    accent.ring
                  )}
                >
                  <span
                    className={cn(
                      "flex size-14 items-center justify-center rounded-2xl text-white shadow-md transition-transform group-hover:rotate-6",
                      accent.bg
                    )}
                  >
                    <Icon className="size-7" />
                  </span>
                  <span>
                    <span className={cn("block text-lg font-extrabold", accent.text)}>
                      {EXERCISE_LABELS[game.id]}
                    </span>
                    <span className="mt-1 block text-sm text-muted-foreground">
                      {off ? "Not available: the audio of this version is no longer stored" : game.blurb}
                    </span>
                  </span>
                  <span className="mt-auto flex w-full flex-col gap-1 pt-2 text-xs font-semibold">
                    <span className="flex items-center justify-between">
                      <span className="text-muted-foreground">
                        {count} {unit} · {count * POINTS_PER_ITEM} pts
                      </span>
                      {off ? (
                        <span className="text-muted-foreground">Unavailable</span>
                      ) : score && !runHasProgress(runs[game.id]) ? (
                        <span className="flex items-center gap-1">
                          <Stars count={score.stars ?? starsFor(score.percent)} size="size-4" />
                          {score.percent}%
                        </span>
                      ) : (
                        <span className={accent.text}>Play →</span>
                      )}
                    </span>
                    {!off && runHasProgress(runs[game.id]) && (
                      <span className={cn("flex items-center gap-1", accent.text)}>
                        <Play className="size-3.5" />
                        Resume at {Math.min((runs[game.id]?.index ?? 0) + 1, count)} / {count}
                      </span>
                    )}
                  </span>
                </button>
              </motion.li>
            );
          })}
        </ul>

        <p className="text-center text-xs text-muted-foreground">
          Your best scores are saved. 
          An AI tutor gives hints and explains every answer
          {coach.cost === null
            ? "."
            : coach.cost === 0
              ? " for free."
              : ` for ${formatCredits(coach.cost)} credits each.`}
        </p>
      </div>
    );
  }

  return (
    <div className="container mx-auto max-w-3xl px-4 py-4 sm:py-6">
      {!playing && (
        <Link href={backHref}>
          <Button variant="ghost" size="sm" className="mb-2 gap-1">
            <ArrowLeft className="size-4" />
            Back to the session
          </Button>
        </Link>
      )}
      <AudioProvider src={data.audioUrl} items={items}>
        <div className="mt-2">{body}</div>
      </AudioProvider>
    </div>
  );
}
