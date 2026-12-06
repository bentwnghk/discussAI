"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { motion } from "motion/react";
import { Loader2, Pause, Play, Volume2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { FillCard } from "@/components/practice/fill-card";
import { ScrambleCard } from "@/components/practice/scramble-card";
import { useTurnAudio } from "@/components/practice/practice-audio";
import {
  ExerciseHeader,
  FeedbackCard,
  HintButton,
  ResultScreen,
  useCoachMessage,
  type useCoach,
} from "@/components/practice/practice-ui";
import { useRun, type RunControls } from "@/components/practice/use-run";
import { runHasProgress, sanitizeRun } from "@/lib/worksheet/run";
import {
  EXERCISE_LABELS,
  HINT_PENALTY,
  MAX_ATTEMPTS,
  MAX_HINTS,
  POINTS_PER_ITEM,
  buildBlankTurns,
  buildMatching,
  buildSentences,
  itemPoints,
  type BlankTurn,
} from "@/lib/worksheet/practice";
import type {
  DialogueItem,
  PracticeItemState,
  PracticeRun,
  PracticeScore,
  Worksheet,
  WorksheetExercise,
} from "@/types";

export interface ExerciseProps {
  worksheet: Worksheet;
  items: DialogueItem[];
  coach: ReturnType<typeof useCoach>;
  controls: RunControls;
  best: PracticeScore | null;
  /** Where this exercise was left, when the page was closed mid-run. */
  initial: PracticeRun | null;
  /** Stores or clears (null) the paused run; the caller debounces the writes. */
  onSave: (run: PracticeRun | null) => void;
  /** `xp` is what the finished run earned, added to the worksheet's saved total. */
  onFinish: (exercise: WorksheetExercise, points: number, max: number, xp: number) => void;
  onExit: () => void;
}

const SPEAKER_STYLE: Record<string, string> = {
  "Candidate A": "bg-blue-100 text-blue-800 dark:bg-blue-950 dark:text-blue-200",
  "Candidate B": "bg-yellow-100 text-yellow-800 dark:bg-yellow-950 dark:text-yellow-200",
  "Candidate C": "bg-green-100 text-green-800 dark:bg-green-950 dark:text-green-200",
  "Candidate D": "bg-pink-100 text-pink-800 dark:bg-pink-950 dark:text-pink-200",
  Speaker: "bg-indigo-100 text-indigo-800 dark:bg-indigo-950 dark:text-indigo-200",
};

function useFinishOnce(finished: boolean, report: () => void) {
  const reported = useRef(false);
  useEffect(() => {
    if (finished && !reported.current) {
      reported.current = true;
      report();
    }
  });
}

export function ListenAndFill({ worksheet, items, coach, controls, best, initial, onSave, onFinish, onExit }: ExerciseProps) {
  const turns = useMemo(() => buildBlankTurns(items, worksheet), [items, worksheet]);
  const title = EXERCISE_LABELS.blanks;
  const max = turns.length * POINTS_PER_ITEM;
  // Captured once: the saved copy is not adopted again while the run is live.
  const [resumed] = useState<PracticeRun | null>(() => sanitizeRun(initial, turns.length));
  const run = useRun(turns.length, resumed);
  const audio = useTurnAudio();

  // The card reports its state; the effect below wraps it into a run snapshot.
  const itemRef = useRef<PracticeItemState | null>(null);
  const [tick, setTick] = useState(0);
  const onItemState = useCallback((state: PracticeItemState) => {
    itemRef.current = state;
    setTick((t) => t + 1);
  }, []);

  // Saved after every answer, hint and step; the saver debounces the writes.
  useEffect(() => {
    if (run.finished) return;
    onSave({
      index: run.index,
      points: run.points,
      bonusXp: run.bonusXp,
      streak: controls.progress.streak,
      bestStreak: controls.progress.bestStreak,
      item: itemRef.current,
      savedAt: "",
    });
  }, [tick, run.finished, run.index, run.points, run.bonusXp, controls.progress, onSave]);

  useFinishOnce(run.finished, () => {
    onSave(null);
    onFinish("blanks", run.points, max, run.points + run.bonusXp);
  });

  const startOver =
    resumed && runHasProgress(resumed)
      ? () => {
          onSave(null);
          run.restart();
        }
      : undefined;

  if (run.finished) {
    return (
      <ResultScreen
        exercise="blanks"
        title={title}
        result={{ points: run.points, max }}
        bonusXp={run.bonusXp}
        best={best}
        onReplay={() => {
          onSave(null);
          run.restart();
        }}
        onExit={onExit}
      />
    );
  }

  const turn: BlankTurn = turns[run.index];
  const playing = audio.playingTurn === turn.turn;
  return (
    <div className="space-y-5" key={`${run.round}:${run.index}`}>
      <ExerciseHeader
        exercise="blanks"
        title={title}
        index={run.index}
        total={turns.length}
        xp={controls.progress.xp}
        streak={controls.progress.streak}
        onExit={onExit}
        onRestart={startOver}
      />
      <FillCard
        parts={turn.parts}
        answers={turn.answers}
        kind="blank"
        ref_={{ turn: turn.turn }}
        coach={coach}
        initial={run.index === resumed?.index ? resumed?.item ?? null : null}
        onItemState={onItemState}
        isLast={run.index + 1 >= turns.length}
        onNext={run.next}
        onDone={(points, firstTry) => run.add(points, controls.award(points, firstTry))}
        top={
          <div className="flex items-center gap-3">
            <Button
              type="button"
              size="icon-lg"
              disabled={!audio.available}
              onClick={() => (playing ? audio.stop() : audio.playTurn(turn.turn))}
              className="size-12 shrink-0 rounded-full bg-sky-600 text-white hover:bg-sky-600/90"
              aria-label={playing ? "Stop" : "Listen to this turn"}
              title={audio.available ? "Listen to this turn" : "Audio is not available"}
            >
              {playing ? <Pause className="size-5" /> : <Play className="size-5" />}
            </Button>
            <div>
              <span
                className={cn(
                  "rounded-full px-3 py-1 text-sm font-bold",
                  SPEAKER_STYLE[turn.speaker] ?? SPEAKER_STYLE.Speaker
                )}
              >
                {turn.speaker}
              </span>
              <p className="mt-1 flex items-center gap-1 text-xs text-muted-foreground">
                <Volume2 className="size-3.5" />
                {audio.available
                  ? "Listen, then type the missing words."
                  : "No audio here. Use the sentence to guess the words."}
              </p>
            </div>
          </div>
        }
      />
    </div>
  );
}

export function SentenceBuilder({ worksheet, coach, controls, best, initial, onSave, onFinish, onExit }: ExerciseProps) {
  const sentences = useMemo(() => buildSentences(worksheet), [worksheet]);
  const title = EXERCISE_LABELS.scramble;
  const max = sentences.length * POINTS_PER_ITEM;
  const [resumed] = useState<PracticeRun | null>(() => sanitizeRun(initial, sentences.length));
  const run = useRun(sentences.length, resumed);

  const itemRef = useRef<PracticeItemState | null>(null);
  const [tick, setTick] = useState(0);
  const onItemState = useCallback((state: PracticeItemState) => {
    itemRef.current = state;
    setTick((t) => t + 1);
  }, []);

  useEffect(() => {
    if (run.finished) return;
    onSave({
      index: run.index,
      points: run.points,
      bonusXp: run.bonusXp,
      streak: controls.progress.streak,
      bestStreak: controls.progress.bestStreak,
      item: itemRef.current,
      savedAt: "",
    });
  }, [tick, run.finished, run.index, run.points, run.bonusXp, controls.progress, onSave]);

  useFinishOnce(run.finished, () => {
    onSave(null);
    onFinish("scramble", run.points, max, run.points + run.bonusXp);
  });

  const startOver =
    resumed && runHasProgress(resumed)
      ? () => {
          onSave(null);
          run.restart();
        }
      : undefined;

  if (run.finished) {
    return (
      <ResultScreen
        exercise="scramble"
        title={title}
        result={{ points: run.points, max }}
        bonusXp={run.bonusXp}
        best={best}
        onReplay={() => {
          onSave(null);
          run.restart();
        }}
        onExit={onExit}
      />
    );
  }

  const sentence = sentences[run.index];
  const ref_ = {
    prompt: sentence.promptIndex,
    idea: sentence.ideaIndex,
    sentence: sentence.sentenceIndex,
  };
  const common = {
    coach,
    ref_,
    initial: run.index === resumed?.index ? resumed?.item ?? null : null,
    onItemState,
    isLast: run.index + 1 >= sentences.length,
    onNext: run.next,
    onDone: (points: number, firstTry: boolean) => run.add(points, controls.award(points, firstTry)),
  };

  return (
    <div className="space-y-5" key={`${run.round}:${run.index}`}>
      <ExerciseHeader
        exercise="scramble"
        title={title}
        index={run.index}
        total={sentences.length}
        xp={controls.progress.xp}
        streak={controls.progress.streak}
        onExit={onExit}
        onRestart={startOver}
      />
      <p className="rounded-xl bg-muted px-3 py-2 text-sm">
        <span className="font-semibold">Question: </span>
        {sentence.prompt}
      </p>
      {sentence.kind === "scramble" ? (
        <ScrambleCard {...common} tiles={sentence.tiles} words={sentence.words} english={sentence.english} chinese={sentence.chinese} />
      ) : (
        <FillCard
          {...common}
          kind="translate"
          parts={sentence.parts}
          answers={sentence.answers}
          top={
            <div className="rounded-2xl bg-violet-50 p-4 dark:bg-violet-950/60">
              <p className="text-xs font-semibold uppercase tracking-wide text-violet-700 dark:text-violet-300">
                Translate it 翻譯
              </p>
              <p className="mt-1 text-lg font-bold">{sentence.chinese}</p>
            </div>
          }
        />
      )}
    </div>
  );
}

interface PairState {
  /** Tries used on this strategy. */
  attempts: number;
  hints: number;
  /** "right": matched; "revealed": out of tries and shown. */
  status: "open" | "right" | "revealed";
  points: number;
}

export function StrategyMatch({ worksheet, coach, controls, best, initial, onSave, onFinish, onExit }: ExerciseProps) {
  const { strategies, examples } = useMemo(() => buildMatching(worksheet), [worksheet]);
  const [round, setRound] = useState(0);
  const title = EXERCISE_LABELS.matching;
  const max = strategies.length * POINTS_PER_ITEM;
  const [resumed] = useState<PracticeRun | null>(() => sanitizeRun(initial, strategies.length));
  const fresh = () => strategies.map((): PairState => ({ attempts: 0, hints: 0, status: "open", points: 0 }));
  const [pairs, setPairs] = useState<PairState[]>(() => {
    const saved = resumed?.item?.pairs;
    return saved && saved.length === strategies.length
      ? saved.map(({ attempts, hints, status, points }) => ({ attempts, hints, status, points }))
      : fresh();
  });
  const [picked, setPicked] = useState<number | null>(null);
  const [wrongExample, setWrongExample] = useState<number | null>(null);
  const [bonusXp, setBonusXp] = useState(resumed?.bonusXp ?? 0);
  const [hintLine, setHintLine] = useState<{ strategy: number; line: string } | null>(null);
  const [note, setNote] = useState<{ strategy: number; tone: "good" | "bad"; title: string; detail?: string } | null>(null);
  const feedback = useCoachMessage(coach.ask);
  const hint = useCoachMessage(coach.ask);

  const settled = pairs.filter((p) => p.status !== "open").length;
  const finished = settled === strategies.length;
  const points = pairs.reduce((sum, p) => sum + p.points, 0);

  // Saved after every guess and hint; the saver debounces the writes.
  useEffect(() => {
    if (finished) return;
    onSave({
      index: settled,
      points,
      bonusXp,
      streak: controls.progress.streak,
      bestStreak: controls.progress.bestStreak,
      item: { pairs, picked: picked ?? undefined },
      savedAt: "",
    });
  }, [pairs, picked, bonusXp, finished, settled, points, controls.progress, onSave]);

  useFinishOnce(finished, () => {
    onSave(null);
    onFinish("matching", points, max, points + bonusXp);
  });

  const taken = new Set(pairs.flatMap((p, i) => (p.status === "open" ? [] : [i])));

  function restart() {
    onSave(null);
    setPairs(fresh());
    setPicked(null);
    setWrongExample(null);
    setBonusXp(0);
    setHintLine(null);
    setNote(null);
    feedback.clear();
    hint.clear();
    setRound((r) => r + 1);
  }

  function choose(exampleId: number) {
    if (picked === null || taken.has(exampleId)) return;
    const strategy = picked;
    const state = pairs[strategy];
    const correct = exampleId === strategy;
    const attempt = state.attempts + 1;
    const final = correct || attempt >= MAX_ATTEMPTS;
    const earned = correct ? itemPoints(attempt, state.hints) : 0;
    const matched = examples.find((e) => e.id === exampleId);
    const wanted = strategies[strategy];

    setPairs((prev) =>
      prev.map((p, i) =>
        i !== strategy
          ? p
          : { ...p, attempts: attempt, status: correct ? "right" : final ? "revealed" : "open", points: earned }
      )
    );
    hint.clear();
    setHintLine(null);
    feedback.request({
      mode: "feedback",
      kind: "match",
      ref: { pair: strategy },
      answer: [String(exampleId)],
      correct,
      final,
    });

    if (correct) {
      setNote({ strategy, tone: "good", title: `Match! +${earned} points` });
      setBonusXp((b) => b + controls.award(earned, attempt === 1 && state.hints === 0));
      setPicked(null);
      setWrongExample(null);
    } else {
      controls.award(0, false);
      setWrongExample(exampleId);
      setNote({
        strategy,
        tone: "bad",
        title: final ? "Not this one" : `That example shows “${matched?.strategy ?? "another strategy"}”. Try again!`,
        detail: final ? `“${wanted.strategy}” goes with: “${wanted.example}”` : undefined,
      });
      if (final) {
        setPicked(null);
        setWrongExample(null);
      }
    }
  }

  function askHint() {
    if (picked === null) {
      setNote({ strategy: -1, tone: "bad", title: "Tap a strategy first, then ask for a hint." });
      return;
    }
    const state = pairs[picked];
    if (state.hints >= MAX_HINTS) return;
    const level = state.hints + 1;
    setPairs((prev) => prev.map((p, i) => (i === picked ? { ...p, hints: level } : p)));
    const speaker = strategies[picked].speaker;
    setHintLine({
      strategy: picked,
      line: speaker ? `Look for an example that ${speaker} says.` : "Think about what each speaker is trying to do.",
    });
    setNote(null);
    hint.request({ mode: "hint", kind: "match", ref: { pair: picked }, answer: [], hintLevel: level });
  }

  if (finished) {
    return (
      <ResultScreen
        exercise="matching"
        title={title}
        result={{ points, max }}
        bonusXp={bonusXp}
        best={best}
        onReplay={restart}
        onExit={onExit}
      />
    );
  }

  const activeNote = note && (note.strategy === picked || note.strategy === -1 || note.tone === "good" || note.detail) ? note : null;

  return (
    <div className="space-y-5" key={round}>
      <ExerciseHeader
        exercise="matching"
        title={title}
        index={settled}
        total={strategies.length}
        xp={controls.progress.xp}
        streak={controls.progress.streak}
        onExit={onExit}
        onRestart={resumed && runHasProgress(resumed) ? restart : undefined}
      />
      <p className="text-sm text-muted-foreground">
        Tap a strategy, then tap the example from the discussion that shows it.
      </p>

      <div className="grid gap-4 md:grid-cols-2">
        <ul className="space-y-2" aria-label="Strategies">
          {strategies.map((s, i) => {
            const state = pairs[i];
            const done = state.status !== "open";
            return (
              <li key={s.id}>
                <motion.button
                  layout
                  type="button"
                  disabled={done}
                  onClick={() => {
                    setPicked(picked === i ? null : i);
                    setWrongExample(null);
                    setHintLine(null);
                    hint.clear();
                  }}
                  aria-pressed={picked === i}
                  className={cn(
                    "w-full rounded-2xl border-2 border-b-4 px-4 py-3 text-left font-bold transition-colors outline-none focus-visible:ring-3 focus-visible:ring-pink-400",
                    picked === i
                      ? "border-pink-500 bg-pink-100 dark:bg-pink-950"
                      : "border-pink-200 bg-card hover:bg-pink-50 dark:border-pink-900 dark:hover:bg-pink-950/50",
                    state.status === "right" && "border-emerald-500 bg-emerald-50 text-emerald-900 dark:bg-emerald-950 dark:text-emerald-100",
                    state.status === "revealed" && "border-amber-400 bg-amber-50 text-amber-900 dark:bg-amber-950 dark:text-amber-100"
                  )}
                >
                  <span className="mr-2 inline-flex size-6 items-center justify-center rounded-full bg-pink-500 text-xs text-white">
                    {i + 1}
                  </span>
                  {s.strategy}
                  {state.status === "right" && <span className="ml-2">✓</span>}
                  {state.hints > 0 && state.status === "open" && (
                    <span className="ml-2 text-xs font-medium text-amber-700 dark:text-amber-300">
                      {state.hints} hint{state.hints > 1 ? "s" : ""} used
                    </span>
                  )}
                </motion.button>
                {done && (
                  <p className="mt-1 rounded-xl bg-muted px-3 py-2 text-sm italic">“{s.example}”</p>
                )}
              </li>
            );
          })}
        </ul>

        <ul className="space-y-2" aria-label="Examples">
          {examples.map((e) => {
            const used = taken.has(e.id);
            return (
              <li key={e.id}>
                <button
                  type="button"
                  disabled={used || picked === null}
                  onClick={() => choose(e.id)}
                  className={cn(
                    "w-full rounded-2xl border-2 border-b-4 px-4 py-3 text-left text-sm italic outline-none transition-all focus-visible:ring-3 focus-visible:ring-pink-400",
                    used
                      ? "border-transparent bg-muted/50 text-muted-foreground opacity-40"
                      : picked === null
                        ? "border-border bg-card opacity-80"
                        : "border-border bg-card hover:-translate-y-0.5 hover:border-pink-400 hover:bg-pink-50 dark:hover:bg-pink-950/50",
                    wrongExample === e.id && "practice-shake border-rose-500 bg-rose-50 dark:bg-rose-950"
                  )}
                >
                  “{e.example}”
                  {e.speaker && (
                    <span className="mt-1 block text-xs font-semibold not-italic text-muted-foreground">
                      {e.speaker}
                    </span>
                  )}
                </button>
              </li>
            );
          })}
        </ul>
      </div>

      {hintLine && picked === hintLine.strategy && (
        <FeedbackCard tone="hint" title="Hint" detail={hintLine.line} coach={hint.state} />
      )}

      {activeNote && (
        <FeedbackCard tone={activeNote.tone} title={activeNote.title} detail={activeNote.detail} coach={activeNote.strategy === -1 ? { status: "idle" } : feedback.state} />
      )}

      <div className="flex items-center gap-2">
        <HintButton
          used={picked === null ? 0 : pairs[picked].hints}
          cost={coach.cost}
          penalty={HINT_PENALTY}
          onClick={askHint}
        />
        {feedback.state.status === "loading" && <Loader2 className="size-4 animate-spin text-muted-foreground" />}
      </div>
    </div>
  );
}
