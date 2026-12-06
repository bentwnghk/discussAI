"use client";

import { useCallback, useEffect, useMemo, useRef } from "react";
import type { ContentLevel, PracticeRun, WorksheetExercise } from "@/types";

/** A paused run is written this long after the last change, and on unmount. */
const SAVE_DELAY_MS = 600;

/**
 * Queues snapshots of the run in progress and writes the latest one to
 * `/api/worksheet/run`. Only the newest snapshot per pause is sent, and an
 * unmount (switching games, leaving the page, closing the tab) flushes it.
 */
export function useRunSaver(sessionId: string, level: ContentLevel) {
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const pending = useRef<{ exercise: WorksheetExercise; run: PracticeRun | null } | undefined>(
    undefined
  );

  const flush = useCallback(() => {
    if (timer.current) {
      clearTimeout(timer.current);
      timer.current = null;
    }
    const saved = pending.current;
    pending.current = undefined;
    if (saved === undefined) return;
    fetch("/api/worksheet/run", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sessionId, level, exercise: saved.exercise, run: saved.run }),
      // Keep the save alive when the tab closes right after the last answer.
      keepalive: true,
    }).catch(() => {
      // A lost save only costs the last few seconds of the run.
    });
  }, [sessionId, level]);

  const queue = useCallback(
    (exercise: WorksheetExercise, run: PracticeRun | null) => {
      pending.current = { exercise, run };
      if (timer.current) return;
      timer.current = setTimeout(flush, SAVE_DELAY_MS);
    },
    [flush]
  );

  useEffect(() => flush, [flush]);

  return useMemo(() => ({ queue, flush }), [queue, flush]);
}
