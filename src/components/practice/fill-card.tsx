"use client";

import { useEffect, useRef, useState, type ReactNode } from "react";
import { motion } from "motion/react";
import { CheckCircle2, ChevronRight, Loader2 } from "lucide-react";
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
  attemptPoints,
  blankHint,
  fillPoints,
  gradeBlank,
  type BlankPart,
  type BlankVerdict,
} from "@/lib/worksheet/practice";
import type { PracticeItemState } from "@/types";

const UNSOLVED = 99;

interface FillCardProps {
  parts: BlankPart[];
  answers: string[];
  kind: "blank" | "translate";
  ref_: CoachQuestion["ref"];
  coach: ReturnType<typeof useCoach>;
  /** What the student is shown above the sentence: who is speaking, or the Chinese to translate. */
  top: ReactNode;
  onDone: (points: number, firstTry: boolean) => void;
  isLast: boolean;
  onNext: () => void;
  /** Where this item was left, when the run is being resumed. */
  initial?: PracticeItemState | null;
  /** Reports the item's state so the run can be saved and resumed later. */
  onItemState?: (state: PracticeItemState) => void;
}

const restoredVerdict = (value: string | null | undefined): BlankVerdict | null =>
  value === "correct" || value === "almost" || value === "wrong" || value === "empty" ? value : null;

const withSize = <T,>(source: T[] | undefined, size: number, fill: (i: number) => T): T[] =>
  Array.from({ length: size }, (_, i) => (i < (source?.length ?? 0) ? (source as T[])[i] : fill(i)));

export function FillCard({
  parts,
  answers,
  kind,
  ref_,
  coach,
  top,
  onDone,
  isLast,
  onNext,
  initial,
  onItemState,
}: FillCardProps) {
  const [values, setValues] = useState<string[]>(() =>
    withSize(initial?.values, answers.length, () => "")
  );
  const [locked, setLocked] = useState<boolean[]>(() =>
    withSize(initial?.locked, answers.length, () => false)
  );
  const [verdicts, setVerdicts] = useState<(BlankVerdict | null)[]>(() =>
    withSize(initial?.verdicts, answers.length, () => null).map(restoredVerdict)
  );
  const [solvedAt, setSolvedAt] = useState<number[]>(() =>
    withSize(initial?.solvedAt, answers.length, () => UNSOLVED)
  );
  const [attempt, setAttempt] = useState(initial?.attempt ?? 0);
  const [hints, setHints] = useState(initial?.hints ?? 0);
  const [hintLine, setHintLine] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [outcome, setOutcome] = useState<{ points: number; solved: boolean; firstTry: boolean } | null>(
    () => (initial?.outcome ? { ...initial.outcome, firstTry: false } : null)
  );
  const [shake, setShake] = useState(0);
  const [judging, setJudging] = useState(false);
  const inputs = useRef<(HTMLInputElement | null)[]>([]);
  const feedback = useCoachMessage(coach.ask);
  const hint = useCoachMessage(coach.ask);

  const done = outcome !== null;

  // The run's snapshot of this item, kept current for the next save.
  useEffect(() => {
    onItemState?.({
      values,
      locked,
      verdicts,
      solvedAt,
      attempt,
      hints,
      outcome: outcome ? { points: outcome.points, solved: outcome.solved } : null,
    });
  }, [onItemState, values, locked, verdicts, solvedAt, attempt, hints, outcome]);

  function focusNext(from: number) {
    const next = answers.findIndex((_, i) => i > from && !locked[i]);
    if (next >= 0) inputs.current[next]?.focus();
  }

  async function check() {
    if (done || judging) return;
    const open = answers.map((_, i) => i).filter((i) => !locked[i]);
    if (open.some((i) => !values[i].trim())) {
      setNotice("Fill in every blank first. A guess is better than nothing!");
      return;
    }
    setNotice(null);
    hint.clear();
    setHintLine(null);

    const turn = attempt + 1;
    const nextVerdicts = [...verdicts];
    const nextSolved = [...solvedAt];
    const nextLocked = [...locked];
    for (const i of open) {
      const verdict = gradeBlank(values[i], answers[i]);
      nextVerdicts[i] = verdict;
      if (verdict === "correct") {
        nextSolved[i] = turn;
        nextLocked[i] = true;
      }
    }

    // A translation has more than one right wording: the AI also accepts words that fit the sentence.
    const doubtful = open.filter((i) => !nextLocked[i]);
    if (kind === "translate" && doubtful.length > 0 && coach.judge) {
      setJudging(true);
      const accepted = await coach.judge(ref_, values);
      setJudging(false);
      if (accepted) {
        for (const i of doubtful) {
          if (accepted[i]) {
            nextVerdicts[i] = "correct";
            nextSolved[i] = turn;
            nextLocked[i] = true;
          }
        }
      }
    }
    const allRight = nextLocked.every(Boolean);
    const final = allRight || turn >= MAX_ATTEMPTS;

    setAttempt(turn);
    setVerdicts(nextVerdicts);
    setSolvedAt(nextSolved);
    setLocked(nextLocked);
    if (!allRight) setShake((n) => n + 1);

    feedback.request({
      mode: "feedback",
      kind,
      ref: ref_,
      answer: values,
      ...(kind === "translate"
        ? {
            alternatives: answers
              .map((_, i) => i)
              .filter((i) => nextLocked[i] && gradeBlank(values[i], answers[i]) !== "correct"),
          }
        : {}),
      correct: allRight,
      final,
    });

    if (final) {
      if (!allRight) setValues(answers);
      const points = fillPoints(nextSolved, hints);
      const firstTry = allRight && turn === 1 && hints === 0;
      setOutcome({ points, solved: allRight, firstTry });
      onDone(points, firstTry);
    }
  }

  function askHint() {
    if (done || hints >= MAX_HINTS) return;
    const level = hints + 1;
    const target = answers.findIndex((_, i) => !locked[i]);
    setHints(level);
    setNotice(null);
    setHintLine(
      `${answers.length > 1 ? `Blank ${target + 1}: ` : ""}${blankHint(answers[target])}`
    );
    hint.request({
      mode: "hint",
      kind,
      ref: ref_,
      answer: values,
      ...(kind === "translate"
        ? {
            alternatives: answers
              .map((_, i) => i)
              .filter((i) => locked[i] && gradeBlank(values[i], answers[i]) !== "correct"),
          }
        : {}),
      hintLevel: level,
    });
  }

  const wrongNow = verdicts.some((v, i) => v && v !== "correct" && !locked[i]);
  const almost = verdicts.filter((v, i) => v === "almost" && !locked[i]).length;
  const blankIndexes = parts.map((_, pi) => parts.slice(0, pi).filter((part) => part.blank).length);

  return (
    <div className="space-y-4">
      {top}

      <motion.div
        key={shake}
        className={cn(
          "rounded-2xl border-2 bg-card p-4 text-lg leading-[2.6rem] sm:p-5",
          wrongNow && !done && "practice-shake border-rose-300 dark:border-rose-800"
        )}
      >
        {parts.map((part, pi) => {
          if (!part.blank) return <span key={pi}>{part.text}</span>;
          const i = blankIndexes[pi];
          const verdict = verdicts[i];
          const right = locked[i];
          const revealed = done && !outcome?.solved && !right;
          return (
            <input
              key={pi}
              ref={(el) => {
                inputs.current[i] = el;
              }}
              value={values[i]}
              readOnly={right || done}
              onChange={(e) => {
                const next = [...values];
                next[i] = e.target.value;
                setValues(next);
                setNotice(null);
                if (verdicts[i]) {
                  const cleared = [...verdicts];
                  cleared[i] = null;
                  setVerdicts(cleared);
                }
              }}
              onKeyDown={(e) => {
                if (e.key !== "Enter") return;
                e.preventDefault();
                const next = answers.findIndex((_, j) => j > i && !locked[j]);
                if (next >= 0) focusNext(i);
                else check();
              }}
              aria-label={`Blank ${i + 1}`}
              autoCapitalize="off"
              autoCorrect="off"
              autoComplete="off"
              spellCheck={false}
              style={{ width: `${Math.max(answers[i].length, 4) + 2}ch` }}
              className={cn(
                "mx-1 rounded-lg border-2 border-b-4 bg-background px-2 py-0.5 text-center font-bold outline-none transition-colors focus:border-sky-500",
                right && "border-emerald-500 bg-emerald-50 text-emerald-800 dark:bg-emerald-950 dark:text-emerald-200",
                verdict === "almost" && "border-amber-400 bg-amber-50 dark:bg-amber-950",
                verdict === "wrong" && "border-rose-400 bg-rose-50 dark:bg-rose-950",
                revealed && "border-sky-400 bg-sky-50 text-sky-800 dark:bg-sky-950 dark:text-sky-200"
              )}
            />
          );
        })}
      </motion.div>

      {notice && (
        <p role="alert" className="text-sm font-medium text-amber-700 dark:text-amber-300">
          {notice}
        </p>
      )}

      {hintLine && !done && (
        <FeedbackCard tone="hint" title="Hint" detail={hintLine} coach={hint.state} />
      )}

      {attempt > 0 && (feedback.state.status !== "idle" || done) && (
        <FeedbackCard
          tone={outcome ? (outcome.solved ? "good" : "bad") : "bad"}
          title={
            outcome?.solved
              ? `Correct! +${outcome.points} points`
              : outcome
                ? `Not this time. +${outcome.points} points`
                : almost > 0 && almost === verdicts.filter((v, i) => v && v !== "correct" && !locked[i]).length
                  ? "So close! Check your spelling"
                  : "Not quite. Try again!"
          }
          detail={
            outcome && !outcome.solved
              ? `The answer: ${answers.join(", ")}`
              : outcome
                ? undefined
                : `${answers.length - locked.filter(Boolean).length} blank${
                    answers.length - locked.filter(Boolean).length === 1 ? "" : "s"
                  } still to fix. Right ones are locked in.`
          }
          coach={feedback.state}
        />
      )}

      <div className="flex flex-wrap items-center gap-2">
        {!done ? (
          <>
            <Button
              onClick={check}
              disabled={judging}
              className="h-11 gap-1.5 bg-emerald-600 px-6 text-base font-bold text-white hover:bg-emerald-600/90"
            >
              {judging ? <Loader2 className="size-5 animate-spin" /> : <CheckCircle2 className="size-5" />}
              {judging ? "Checking…" : attempt === 0 ? "Check" : "Check again"}
            </Button>
            <HintButton
              used={hints}
              cost={coach.cost}
              penalty={HINT_PENALTY}
              onClick={askHint}
            />
            <span className="text-xs text-muted-foreground">
              {attempt === 0
                ? `${MAX_ATTEMPTS} tries`
                : `${MAX_ATTEMPTS - attempt} ${MAX_ATTEMPTS - attempt === 1 ? "try" : "tries"} left · worth ${attemptPoints(attempt + 1)} points`}
            </span>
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
