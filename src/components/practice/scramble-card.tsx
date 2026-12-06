"use client";

import { useEffect, useRef, useState } from "react";
import { motion } from "motion/react";
import { CheckCircle2, ChevronRight, Undo2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import {
  FeedbackCard,
  HintButton,
  useCoachMessage,
  type CoachQuestion,
  type useCoach,
} from "@/components/practice/practice-ui";
import {
  HINT_PENALTY,
  MAX_ATTEMPTS,
  MAX_HINTS,
  gradeOrder,
  itemPoints,
  orderHint,
} from "@/lib/worksheet/practice";
import type { PracticeItemState } from "@/types";

interface ScrambleCardProps {
  tiles: string[];
  words: string[];
  english: string;
  chinese: string;
  ref_: CoachQuestion["ref"];
  coach: ReturnType<typeof useCoach>;
  onDone: (points: number, firstTry: boolean) => void;
  isLast: boolean;
  onNext: () => void;
  /** Where this item was left, when the run is being resumed. */
  initial?: PracticeItemState | null;
  /** Reports the item's state so the run can be saved and resumed later. */
  onItemState?: (state: PracticeItemState) => void;
}

type Drag = { from: "pool" | "answer"; tile: number };

export function ScrambleCard({
  tiles,
  words,
  english,
  chinese,
  ref_,
  coach,
  onDone,
  isLast,
  onNext,
  initial,
  onItemState,
}: ScrambleCardProps) {
  /** Tile indexes in the order the student placed them. */
  const [order, setOrder] = useState<number[]>(() =>
    (initial?.order ?? []).filter((i) => Number.isInteger(i) && i >= 0 && i < tiles.length)
  );
  const [placedOk, setPlacedOk] = useState<boolean[] | null>(initial?.placedOk ?? null);
  const [attempt, setAttempt] = useState(initial?.attempt ?? 0);
  const [hints, setHints] = useState(initial?.hints ?? 0);
  const [hintLine, setHintLine] = useState<string | null>(null);
  const [outcome, setOutcome] = useState<{ points: number; solved: boolean } | null>(
    initial?.outcome ?? null
  );
  const [shake, setShake] = useState(0);
  const drag = useRef<Drag | null>(null);
  const feedback = useCoachMessage(coach.ask);
  const hint = useCoachMessage(coach.ask);

  const done = outcome !== null;
  const pool = tiles.map((_, i) => i).filter((i) => !order.includes(i));
  const full = order.length === tiles.length;

  // The run's snapshot of this item, kept current for the next save.
  useEffect(() => {
    onItemState?.({ order, placedOk: placedOk ?? undefined, attempt, hints, outcome });
  }, [onItemState, order, placedOk, attempt, hints, outcome]);

  function edit(next: number[]) {
    setOrder(next);
    setPlacedOk(null);
  }

  const place = (tile: number, before?: number) => {
    if (done) return;
    const rest = order.filter((t) => t !== tile);
    const at = before === undefined ? rest.length : rest.indexOf(before);
    edit([...rest.slice(0, at < 0 ? rest.length : at), tile, ...rest.slice(at < 0 ? rest.length : at)]);
  };

  function check() {
    if (done || !full) return;
    const answer = order.map((i) => tiles[i]);
    const grade = gradeOrder(answer, words);
    const turn = attempt + 1;
    const final = grade.correct || turn >= MAX_ATTEMPTS;
    setAttempt(turn);
    setPlacedOk(grade.placed);
    hint.clear();
    setHintLine(null);
    if (!grade.correct) setShake((n) => n + 1);
    feedback.request({
      mode: "feedback",
      kind: "scramble",
      ref: ref_,
      answer,
      correct: grade.correct,
      final,
    });
    if (final) {
      const points = grade.correct ? itemPoints(turn, hints) : 0;
      setOutcome({ points, solved: grade.correct });
      onDone(points, grade.correct && turn === 1 && hints === 0);
    }
  }

  function askHint() {
    if (done || hints >= MAX_HINTS) return;
    const level = hints + 1;
    setHints(level);
    setHintLine(orderHint(words, level));
    hint.request({ mode: "hint", kind: "scramble", ref: ref_, answer: order.map((i) => tiles[i]), hintLevel: level });
  }

  const tileClass = (state?: "ok" | "bad") =>
    cn(
      "cursor-pointer select-none rounded-xl border-2 border-b-4 bg-card px-3 py-1.5 text-base font-semibold shadow-sm transition-transform hover:-translate-y-0.5 active:translate-y-0 focus-visible:ring-3 focus-visible:ring-violet-400 outline-none",
      state === "ok" && "border-emerald-500 bg-emerald-50 text-emerald-800 dark:bg-emerald-950 dark:text-emerald-200",
      state === "bad" && "border-rose-500 bg-rose-50 text-rose-800 dark:bg-rose-950 dark:text-rose-200",
      !state && "border-violet-300 hover:bg-violet-50 dark:border-violet-700 dark:hover:bg-violet-950"
    );

  return (
    <div className="space-y-4">
      <div className="rounded-2xl bg-violet-50 p-4 dark:bg-violet-950/60">
        <p className="text-xs font-semibold uppercase tracking-wide text-violet-700 dark:text-violet-300">
          Put the words in order 重組句子
        </p>
        <p className="mt-1 text-lg font-bold">{chinese}</p>
      </div>

      <motion.div
        key={shake}
        onDragOver={(e) => e.preventDefault()}
        onDrop={() => {
          const d = drag.current;
          drag.current = null;
          if (d) place(d.tile);
        }}
        className={cn(
          "flex min-h-24 flex-wrap content-start gap-2 rounded-2xl border-2 border-dashed bg-background p-3",
          placedOk && !placedOk.every(Boolean) && !done && "practice-shake",
          done && outcome?.solved && "border-emerald-400 bg-emerald-50/60 dark:bg-emerald-950/30"
        )}
        aria-label="Your sentence"
      >
        {order.length === 0 && (
          <p className="m-auto text-sm text-muted-foreground">Tap the words below to build the sentence</p>
        )}
        {order.map((tile, position) => (
          <motion.button
            layout
            key={tile}
            type="button"
            draggable={!done}
            disabled={done}
            onDragStart={() => {
              drag.current = { from: "answer", tile };
            }}
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.stopPropagation();
              const d = drag.current;
              drag.current = null;
              if (d && d.tile !== tile) place(d.tile, tile);
            }}
            onClick={() => edit(order.filter((t) => t !== tile))}
            className={tileClass(placedOk ? (placedOk[position] ? "ok" : "bad") : undefined)}
            title="Tap to take it back"
          >
            {tiles[tile]}
          </motion.button>
        ))}
      </motion.div>

      <div className="flex min-h-14 flex-wrap gap-2" aria-label="Word bank">
        {pool.map((tile) => (
          <motion.button
            layout
            key={tile}
            type="button"
            draggable={!done}
            disabled={done}
            onDragStart={() => {
              drag.current = { from: "pool", tile };
            }}
            onClick={() => place(tile)}
            className={tileClass()}
          >
            {tiles[tile]}
          </motion.button>
        ))}
      </div>

      {hintLine && !done && <FeedbackCard tone="hint" title="Hint" detail={hintLine} coach={hint.state} />}

      {attempt > 0 && (
        <FeedbackCard
          tone={outcome?.solved ? "good" : "bad"}
          title={
            outcome?.solved
              ? `Correct! +${outcome.points} points`
              : outcome
                ? "Not this time"
                : "Not quite. Green words are in the right place, red ones are not."
          }
          detail={outcome && !outcome.solved ? `The sentence: ${english}` : outcome ? english : undefined}
          coach={feedback.state}
        />
      )}

      <div className="flex flex-wrap items-center gap-2">
        {!done ? (
          <>
            <Button
              onClick={check}
              disabled={!full}
              className="h-11 gap-1.5 bg-emerald-600 px-6 text-base font-bold text-white hover:bg-emerald-600/90"
            >
              <CheckCircle2 className="size-5" />
              {attempt === 0 ? "Check" : "Check again"}
            </Button>
            <Button
              variant="outline"
              className="h-10 gap-1.5 px-3"
              onClick={() => edit([])}
              disabled={order.length === 0}
            >
              <Undo2 className="size-4" />
              Clear
            </Button>
            <HintButton used={hints} cost={coach.cost} penalty={HINT_PENALTY} onClick={askHint} />
          </>
        ) : (
          <Button onClick={onNext} className="h-11 gap-1.5 bg-primary px-6 text-base font-bold">
            {isLast ? "See my score" : "Next"}
            <ChevronRight className="size-5" />
          </Button>
        )}
      </div>
    </div>
  );
}
