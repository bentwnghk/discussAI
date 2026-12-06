"use client";

import { useCallback, useRef, useState } from "react";
import { streakBonus } from "@/lib/worksheet/practice";

export interface Progress {
  xp: number;
  streak: number;
  bestStreak: number;
}

export interface RunControls {
  progress: Progress;
  /** Adds an answered item to the player's XP and streak; returns the bonus earned. */
  award: (points: number, firstTry: boolean) => number;
}

/**
 * XP and the first-try streak, kept across the three exercises of one visit.
 * `savedXp` seeds the XP with what earlier visits earned on this worksheet
 * (the worksheet total plus whatever is banked in paused runs); `savedStreak`
 * continues the streak of a run being resumed.
 */
export function useProgress(savedXp = 0, savedStreak = 0): RunControls {
  const [progress, setProgress] = useState<Progress>({
    xp: savedXp,
    streak: savedStreak,
    bestStreak: savedStreak,
  });
  // The state updater runs whenever React renders, but callers need the bonus
  // at once (it goes into the run snapshot), so the tally is kept here too.
  const tally = useRef(progress);
  const award = useCallback((points: number, firstTry: boolean) => {
    const streak = firstTry ? tally.current.streak + 1 : 0;
    const bonus = streakBonus(streak);
    const next: Progress = {
      xp: tally.current.xp + points + bonus,
      streak,
      bestStreak: Math.max(tally.current.bestStreak, streak),
    };
    tally.current = next;
    setProgress(next);
    return bonus;
  }, []);
  return { progress, award };
}

export interface RunPosition {
  index?: number;
  points?: number;
  bonusXp?: number;
}

/** Points and position within one exercise run. */
export function useRun(total: number, initial?: RunPosition | null) {
  const [index, setIndex] = useState(initial?.index ?? 0);
  const [points, setPoints] = useState(initial?.points ?? 0);
  const [bonusXp, setBonusXp] = useState(initial?.bonusXp ?? 0);
  const [finished, setFinished] = useState(false);
  const [round, setRound] = useState(0);

  const add = useCallback((earned: number, bonus: number) => {
    setPoints((p) => p + earned);
    setBonusXp((b) => b + bonus);
  }, []);
  const next = useCallback(() => {
    if (index + 1 >= total) setFinished(true);
    else setIndex(index + 1);
  }, [index, total]);
  const restart = useCallback(() => {
    setIndex(0);
    setPoints(0);
    setBonusXp(0);
    setFinished(false);
    setRound((r) => r + 1);
  }, []);

  return { index, points, bonusXp, finished, round, add, next, restart };
}
