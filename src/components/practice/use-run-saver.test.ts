// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { cleanup, renderHook } from "@testing-library/react";
import { useRunSaver } from "@/components/practice/use-run-saver";
import type { PracticeRun } from "@/types";

const RUN: PracticeRun = {
  index: 7,
  points: 40,
  bonusXp: 2,
  streak: 3,
  bestStreak: 4,
  item: null,
  savedAt: "",
};

const fetches: { url: string; init?: RequestInit }[] = [];

beforeEach(() => {
  vi.useFakeTimers();
  fetches.length = 0;
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string | URL, init?: RequestInit) => {
      fetches.push({ url: String(url), init });
      return new Response(JSON.stringify({ saved: true }), { status: 200 });
    })
  );
});

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

/** The body the saver sent, or null when it sent nothing (yet). */
function sentBody(): Record<string, unknown> | null {
  const init = fetches[fetches.length - 1]?.init;
  return init?.body ? (JSON.parse(String(init.body)) as Record<string, unknown>) : null;
}

describe("useRunSaver", () => {
  test("writes the exercise, session, level and run after the debounce", () => {
    const { result } = renderHook(() => useRunSaver("8a1c6a37-8f0b-4a37-9a33-2f4e5a3b1c11", "original"));
    result.current.queue("blanks", RUN);
    expect(fetches).toHaveLength(0);

    vi.advanceTimersByTime(600);
    expect(fetches).toHaveLength(1);
    expect(fetches[0].url).toBe("/api/worksheet/run");
    expect(fetches[0].init?.method).toBe("PUT");
    expect(sentBody()).toEqual({
      sessionId: "8a1c6a37-8f0b-4a37-9a33-2f4e5a3b1c11",
      level: "original",
      exercise: "blanks",
      run: RUN,
    });
    expect((fetches[0].init as RequestInit).keepalive).toBe(true);
  });

  test("sends only the newest snapshot once, however often it changes", () => {
    const { result } = renderHook(() => useRunSaver("8a1c6a37-8f0b-4a37-9a33-2f4e5a3b1c11", "original"));
    result.current.queue("scramble", RUN);
    vi.advanceTimersByTime(300);
    result.current.queue("scramble", { ...RUN, points: 50 });
    vi.advanceTimersByTime(300);
    expect(fetches).toHaveLength(1);
    expect(sentBody()?.exercise).toBe("scramble");
    expect((sentBody()?.run as PracticeRun).points).toBe(50);
  });

  test("a queued clear (null) is sent as one", () => {
    const { result } = renderHook(() => useRunSaver("8a1c6a37-8f0b-4a37-9a33-2f4e5a3b1c11", "simpler"));
    result.current.queue("matching", RUN);
    vi.advanceTimersByTime(600);
    result.current.queue("matching", null);
    vi.advanceTimersByTime(600);
    expect(fetches).toHaveLength(2);
    expect(sentBody()).toMatchObject({ exercise: "matching", run: null });
  });

  test("flushes the pending snapshot on unmount, without waiting for the timer", () => {
    const { result, unmount } = renderHook(() =>
      useRunSaver("8a1c6a37-8f0b-4a37-9a33-2f4e5a3b1c11", "advanced")
    );
    result.current.queue("blanks", RUN);
    unmount();
    expect(fetches).toHaveLength(1);
    expect(sentBody()).toMatchObject({ exercise: "blanks", run: RUN });
    // The debounce timer must not fire a second save.
    vi.advanceTimersByTime(1200);
    expect(fetches).toHaveLength(1);
  });

  test("flushing with nothing pending sends nothing", () => {
    const { result, unmount } = renderHook(() =>
      useRunSaver("8a1c6a37-8f0b-4a37-9a33-2f4e5a3b1c11", "original")
    );
    result.current.queue("blanks", RUN);
    vi.advanceTimersByTime(600);
    expect(fetches).toHaveLength(1);
    unmount();
    expect(fetches).toHaveLength(1);
  });
});
