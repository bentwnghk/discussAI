// @vitest-environment jsdom
import { afterEach, describe, expect, test } from "vitest";
import { cleanup, renderHook } from "@testing-library/react";
import { act } from "react";
import { useProgress } from "@/components/practice/use-run";

afterEach(cleanup);

describe("useProgress", () => {
  test("award returns each answer's streak bonus at once, not after a render", () => {
    const { result } = renderHook(() => useProgress(0, 0));
    const returns: number[] = [];
    act(() => {
      for (let i = 0; i < 4; i++) {
        returns.push(result.current.award(10, true));
      }
    });
    // Streaks 1,2,3,4 → bonuses 0,0,1,2: the caller stores them in the run at once.
    expect(returns).toEqual([0, 0, 1, 2]);
    expect(result.current.progress).toEqual({ xp: 43, streak: 4, bestStreak: 4 });
  });

  test("a wrong answer resets the streak without paying XP", () => {
    const { result } = renderHook(() => useProgress(0, 0));
    act(() => {
      result.current.award(10, true);
      result.current.award(10, true);
      result.current.award(0, false);
    });
    expect(result.current.progress).toEqual({ xp: 20, streak: 0, bestStreak: 2 });
  });
});
