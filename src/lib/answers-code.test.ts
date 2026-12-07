import { describe, expect, test, vi } from "vitest";
import { answersCodeFor } from "@/lib/answers-code";

const ID = "8a1c6a37-8f0b-4a37-9a33-2f4e5a3b1c11";

describe("answersCodeFor", () => {
  test("is six characters from the access-code alphabet, stable per session", () => {
    const code = answersCodeFor(ID);
    expect(code).toMatch(/^[A-HJ-NP-Z2-9]{6}$/);
    expect(answersCodeFor(ID)).toBe(code);
    expect(answersCodeFor("8a1c6a37-8f0b-4a37-9a33-2f4e5a3b1c12")).not.toBe(code);
  });

  test("depends on the server secret", () => {
    vi.stubEnv("AUTH_SECRET", "one");
    const one = answersCodeFor(ID);
    vi.stubEnv("AUTH_SECRET", "two");
    expect(answersCodeFor(ID)).not.toBe(one);
    vi.unstubAllEnvs();
  });
});
