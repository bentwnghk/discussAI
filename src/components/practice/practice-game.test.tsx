// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { PracticeGame } from "@/components/practice/practice-game";
import { stubMatchMedia } from "@/test/client";
import type { DialogueItem, PracticeRun, Worksheet } from "@/types";

vi.mock("@/hooks/use-credits", () => ({ useCredits: () => ({ refreshBalance: vi.fn() }) }));

const ITEMS: DialogueItem[] = [
  { speaker: "Candidate A", text: "I believe a ban would help." },
  { speaker: "Candidate B", text: "I agree with you." },
  { speaker: "Candidate C", text: "It would reduce noise." },
  { speaker: "Candidate D", text: "Students could focus better." },
  { speaker: "Candidate A", text: "Teachers would agree too." },
];

const ANSWERS = ["ban", "with", "would", "better"];

function makeWorksheet(runs?: Record<string, PracticeRun | undefined>, xp?: number): Worksheet {
  return {
    level: "original",
    createdAt: "2026-01-01T00:00:00.000Z",
    blanks: [[3], [2], [1], [3], [0]],
    prompts: [],
    matching: { pairs: [], order: [] },
    xp,
    runs: runs as Worksheet["runs"],
  };
}

const DATA = (worksheet: Worksheet) => ({
  sessionId: "8a1c6a37-8f0b-4a37-9a33-2f4e5a3b1c11",
  title: "Test",
  sessionType: "discussion" as const,
  level: "original" as const,
  worksheet,
  items: ITEMS,
  audioUrl: "/api/audio/test.mp3" as string | null,
});

const runBodies: (PracticeRun | null)[] = [];

beforeEach(() => {
  stubMatchMedia();
  runBodies.length = 0;
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: string | URL, init?: RequestInit) => {
      const path = new URL(String(input), "http://localhost:3000").pathname;
      const json = (body: unknown) => ({ ok: true, status: 200, json: async () => body });
      if (path === "/api/worksheet/coach") return json({ cost: 0 });
      if (path === "/api/worksheet/run" && init?.method === "PUT") {
        const body = JSON.parse(String(init.body)) as { run: PracticeRun | null };
        runBodies.push(body.run);
        return json({ saved: true });
      }
      return json({});
    })
  );
});

afterEach(cleanup);

/** The XP number in the amber chip of the header/hub. */
function chipXp(): number {
  const chips = screen.getAllByText(/^\d+$/);
  const xp = chips.map((el) => Number(el.textContent)).find((n) => Number.isFinite(n));
  return xp ?? -1;
}

/** Answers `count` turns correctly, then stops on the next one. */
async function playTurns(count: number) {
  render(<PracticeGame data={DATA(makeWorksheet())} />);
  fireEvent.click(screen.getByRole("button", { name: /Listen & Fill/ }));

  for (let i = 0; i < count; i++) {
    await screen.findByText(`${i + 1} / ${ITEMS.length}`);
    fireEvent.change(screen.getByLabelText("Blank 1"), { target: { value: ANSWERS[i] } });
    fireEvent.click(screen.getByRole("button", { name: /^Check/ }));
    await waitFor(() => expect(screen.getByRole("button", { name: /Next/ })).toBeTruthy());
    fireEvent.click(screen.getByRole("button", { name: /Next/ }));
  }
  const xp = chipXp();
  cleanup(); // leave the page mid-run
  await waitFor(() => expect(runBodies.length).toBeGreaterThan(0));
  return xp;
}

const savedXp = () => {
  const last = runBodies[runBodies.length - 1];
  return last ? last.points + last.bonusXp : 0;
};

describe("leaving a game mid-way", () => {
  test("streak bonuses: the saved run matches the XP the game showed", async () => {
    // 4 correct answers: points 40, bonuses 0+0+1+2 = 3 → chip 43.
    const xpBeforeLeaving = await playTurns(4);
    expect(xpBeforeLeaving).toBe(43);
    expect(savedXp()).toBe(xpBeforeLeaving);
  });

  test("resuming and leaving again keeps the total", async () => {
    const firstVisit = await playTurns(4);
    const saved = runBodies[runBodies.length - 1]!;

    // Second visit: the hub seeds from the stored run, the user resumes and answers one more.
    runBodies.length = 0;
    render(<PracticeGame data={DATA(makeWorksheet({ blanks: saved }))} />);
    expect(chipXp()).toBe(firstVisit);
    fireEvent.click(screen.getByRole("button", { name: /Listen & Fill/ }));

    await screen.findByText("5 / 5");
    fireEvent.change(screen.getByLabelText("Blank 1"), { target: { value: "teachers" } });
    fireEvent.click(screen.getByRole("button", { name: /^Check/ }));
    const xpBeforeLeaving = chipXp(); // 43 + 10 + bonus(streak 5 = 3) = 56
    cleanup();

    expect(xpBeforeLeaving).toBe(56);
    expect(savedXp()).toBe(xpBeforeLeaving);
  });

  test("re-entering the game within the visit, then leaving", async () => {
    render(<PracticeGame data={DATA(makeWorksheet())} />);
    fireEvent.click(screen.getByRole("button", { name: /Listen & Fill/ }));

    // One answer.
    await screen.findByText("1 / 5");
    fireEvent.change(screen.getByLabelText("Blank 1"), { target: { value: ANSWERS[0] } });
    fireEvent.click(screen.getByRole("button", { name: /^Check/ }));
    await waitFor(() => expect(screen.getByRole("button", { name: /Next/ })).toBeTruthy());
    fireEvent.click(screen.getByRole("button", { name: /Next/ }));

    // Back to the hub ("Games"), then into the game again.
    fireEvent.click(screen.getByRole("button", { name: "Games" }));
    const hubXp = chipXp();
    fireEvent.click(screen.getByRole("button", { name: /Listen & Fill/ }));
    await screen.findByText("2 / 5");

    // One more answer, then leave the page.
    fireEvent.change(screen.getByLabelText("Blank 1"), { target: { value: ANSWERS[1] } });
    fireEvent.click(screen.getByRole("button", { name: /^Check/ }));
    const xpBeforeLeaving = chipXp();
    cleanup();

    await waitFor(() => expect(runBodies.length).toBeGreaterThan(0));
    expect(hubXp).toBe(10);
    expect(xpBeforeLeaving).toBe(20);
    expect(savedXp()).toBe(xpBeforeLeaving);
  });
});

describe("without audio", () => {
  test("Listen & Fill is off, the other games stay open", () => {
    render(<PracticeGame data={{ ...DATA(makeWorksheet()), audioUrl: null }} />);
    expect((screen.getByRole("button", { name: /Listen & Fill/ }) as HTMLButtonElement).disabled).toBe(true);
    expect((screen.getByRole("button", { name: /Sentence Builder/ }) as HTMLButtonElement).disabled).toBe(false);
  });
});
