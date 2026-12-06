"use client";

import { useCallback, useState } from "react";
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
 * `savedXp` seeds the XP with what earlier visits earned on this worksheet.
 */
export function useProgress(savedXp = 0): RunControls {
  const [progress, setProgress] = useState<Progress>({ xp: savedXp, streak: 0, bestStreak: 0 });
  const award = useCallback((points: number, firstTry: boolean) => {
    let bonus = 0;
    setProgress((prev) => {
      const streak = firstTry ? prev.streak + 1 : 0;
      bonus = streakBonus(streak);
      return {
        xp: prev.xp + points + bonus,
        streak,
        bestStreak: Math.max(prev.bestStreak, streak),
      };
    });
    return bonus;
  }, []);
  return { progress, award };
}

/** Points and position within one exercise run. */
export function useRun(total: number) {
  const [index, setIndex] = useState(0);
  const [points, setPoints] = useState(0);
  const [bonusXp, setBonusXp] = useState(0);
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
