// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import type { ComponentProps } from "react";
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import PracticeReportTab from "@/components/admin/practice-report";
import { DEFAULT_PRACTICE_OPTIONS, readPracticeOptions } from "@/components/admin/practice-options";
import { Toaster } from "@/components/ui/sonner";
import { starsFor } from "@/lib/worksheet/practice";
import { stubChartSize, stubDownloads, stubMatchMedia, stubPointerEvent, toasts } from "@/test/client";
import type { PracticeReport, PracticeReportWorksheet } from "@/types";

const sheet = (overrides: Partial<PracticeReportWorksheet> = {}): PracticeReportWorksheet => ({
  sessionId: "s-1",
  title: "School rules",
  sessionType: "discussion",
  userId: "u-chan",
  userName: "Chan Tai Man",
  email: "chan@example.com",
  level: "original",
  createdAt: "2026-11-20T02:00:00.000Z",
  xp: 120,
  scores: {},
  paused: [],
  practiceCreditsUsed: 0,
  ...overrides,
});

const best = (percent: number, playedAt: string) => ({
  percent,
  points: percent / 5,
  max: 20,
  stars: starsFor(percent),
  playedAt,
});

/** Two students: Chan has two worksheets on one session, Lee one on another. */
const REPORT: PracticeReport = {
  users: [
    {
      id: "u-chan",
      name: "Chan Tai Man",
      email: "chan@example.com",
      role: "student",
      schoolId: null,
      classes: [{ id: "class-4a", name: "4A" }],
    },
    {
      id: "u-lee",
      name: "Lee Siu Ling",
      email: "lee@example.com",
      role: "student",
      schoolId: null,
      classes: [{ id: "class-4a", name: "4A" }],
    },
  ],
  worksheets: [
    sheet({
      scores: {
        blanks: best(80, "2026-12-01T02:00:00.000Z"),
        scramble: best(60, "2026-12-03T02:00:00.000Z"),
      },
    }),
    sheet({
      level: "simpler",
      xp: 20,
      scores: { blanks: best(40, "2026-12-05T02:00:00.000Z") },
      paused: [{ exercise: "matching", savedAt: "2026-12-05T03:00:00.000Z" }],
    }),
    sheet({
      sessionId: "s-2",
      title: "Uniform debate",
      userId: "u-lee",
      userName: "Lee Siu Ming",
      email: "lee@school.edu.hk",
      xp: 260,
      practiceCreditsUsed: 2,
      scores: {
        blanks: best(95, "2026-12-05T15:30:00.000Z"),
        matching: best(100, "2026-12-05T16:30:00.000Z"),
        scramble: best(35, "2026-12-04T02:00:00.000Z"),
      },
    }),
  ],
};

// 20:00 on 6 Dec 2026 in Hong Kong.
const NOW = Date.parse("2026-12-06T12:00:00.000Z");
const STORAGE_KEY = "discussai:adminPracticeOptions";

let restoreChart: () => void;
let downloads: ReturnType<typeof stubDownloads>;

beforeEach(() => {
  localStorage.clear();
  stubMatchMedia();
  stubPointerEvent();
  restoreChart = stubChartSize();
  downloads = stubDownloads();
});

afterEach(() => {
  cleanup();
  downloads.restore();
  restoreChart();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  localStorage.clear();
});

function mount(
  report: PracticeReport | null = REPORT,
  extra: Partial<ComponentProps<typeof PracticeReportTab>> = {}
) {
  const onOpenSession = vi.fn();
  const onRetry = vi.fn();
  const view = render(
    <>
      <Toaster position="top-right" />
      <PracticeReportTab
        report={report}
        loading={false}
        error={null}
        updatedAt={NOW}
        onRetry={onRetry}
        onOpenSession={onOpenSession}
        {...extra}
      />
    </>
  );
  return { ...view, onOpenSession, onRetry };
}

/** The big number on the card with this label. */
function kpi(label: string): string {
  const card = screen.getByText(label, { selector: "p" }).closest<HTMLElement>("[data-slot='card']");
  if (!card) throw new Error(`No card around “${label}”`);
  return within(card).getByText(/^[\d,%—]+$/, { selector: "p" }).textContent ?? "";
}
const button = (name: string) => screen.getByRole("button", { name });
const chip = (name: string) => screen.getByRole("button", { name, pressed: false });
/** A chip group's "All". */
const allOf = (group: string) =>
  within(screen.getByRole("group", { name: group })).getByRole("button", { name: "All" });
const columnHeader = (name: RegExp) => screen.queryByRole("columnheader", { name });
/** The button in a table heading, which sorts by that column. */
const sortButton = (name: RegExp) =>
  within(screen.getByRole("columnheader", { name })).getByRole("button");
/** The table's rows after its header. */
const bodyRows = () => screen.getAllByRole("row").slice(1);
/** The number under a label on a card or a tile. */
const valueUnder = (scope: HTMLElement, label: string) =>
  within(scope).getByText(label, { selector: "p" }).nextElementSibling?.textContent;

const savedOptions = () => readPracticeOptions(localStorage.getItem(STORAGE_KEY));

describe("the Overview", () => {
  test("shows the headline numbers of every stored score", () => {
    mount();

    expect(kpi("Students")).toBe("2");
    expect(kpi("Best scores")).toBe("6");
    expect(kpi("Average score")).toBe("68%");
    expect(kpi("Excellent rate")).toBe("33%");
    expect(kpi("XP earned")).toBe("400");
    expect(kpi("In progress")).toBe("1");
  });

  test("draws a chart for each picture of the scores", () => {
    mount();

    const cards = screen.getAllByText(/Average score by exercise|How students are doing|Score distribution|^Activity$/);
    expect(cards).toHaveLength(4);
    // Each chart is an SVG of its own.
    expect(document.querySelectorAll("svg.recharts-surface")).toHaveLength(4);
  });

  test("says when the numbers were last fetched", () => {
    mount();

    expect(screen.getByText(/Updated 08:00 pm/)).toBeTruthy();
  });

  test("leads with the best students, the highest average first", () => {
    mount();

    const top = screen.getByText("Top students").closest("[data-slot='card']");
    const names = within(top as HTMLElement).getAllByRole("listitem").map((item) => item.textContent);
    expect(names[0]).toContain("Lee Siu Ming");
    expect(names[1]).toContain("Chan Tai Man");
  });
});

describe("the filters", () => {
  test("a search narrows the numbers and the top students to who it finds", () => {
    mount();

    fireEvent.change(screen.getByRole("searchbox"), { target: { value: "lee" } });

    expect(kpi("Students")).toBe("1");
    expect(kpi("Best scores")).toBe("3");
    expect(screen.queryByText("Chan Tai Man")).toBeNull();
    expect(button("Clear filters")).toBeTruthy();
  });

  test("an exercise chip keeps that exercise's scores; All takes the chip off", () => {
    mount();

    fireEvent.click(chip("Listen & Fill"));
    expect(kpi("Best scores")).toBe("3");
    expect(screen.getByRole("button", { name: "Listen & Fill", pressed: true })).toBeTruthy();

    fireEvent.click(allOf("Exercise"));
    expect(kpi("Best scores")).toBe("6");
  });

  test("a version chip keeps that version's worksheets", () => {
    mount();

    fireEvent.click(chip("Simpler"));

    expect(kpi("Best scores")).toBe("1");
    expect(kpi("XP earned")).toBe("20");
  });

  test("Clear filters puts everything back", () => {
    mount();

    fireEvent.change(screen.getByRole("searchbox"), { target: { value: "nobody" } });
    expect(kpi("Best scores")).toBe("0");

    fireEvent.click(button("Clear filters"));

    expect(screen.getByRole("searchbox")).toHaveProperty("value", "");
    expect(kpi("Best scores")).toBe("6");
  });
});

describe("the Students view", () => {
  const openStudents = () => fireEvent.click(button("Students"));

  test("one row per student, their best average of each exercise, ranked from the top", () => {
    mount();
    openStudents();

    const [lee, chan] = bodyRows();
    expect(bodyRows()).toHaveLength(2);
    expect(lee?.textContent).toContain("Lee Siu Ming");
    expect(lee?.textContent).toContain("77%");
    expect(chan?.textContent).toContain("Chan Tai Man");
    expect(chan?.textContent).toContain("60%");
    expect(chan?.textContent).toContain("Not played"); // Strategy Match
    // First and second are ranked; the numbers say so.
    expect(lee?.querySelector("[aria-label='Rank 1']")).toBeTruthy();
    expect(chan?.querySelector("[aria-label='Rank 2']")).toBeTruthy();
  });

  test("a student's row opens their results, session by session", async () => {
    mount();
    openStudents();

    fireEvent.click(screen.getByText("Lee Siu Ming"));

    const drawer = await screen.findByRole("dialog");
    expect(valueUnder(drawer, "XP")).toBe("260");
    expect(valueUnder(drawer, "Best scores")).toBe("3");
    expect(within(drawer).getByText("Uniform debate")).toBeTruthy();
    expect(within(drawer).queryByText("School rules")).toBeNull();
  });

  test("ranking by XP or by scores reorders the table", () => {
    mount();
    openStudents();

    // As many scores each, so they go by name.
    fireEvent.click(button("By scores"));
    expect(bodyRows()[0]?.textContent).toContain("Chan Tai Man");

    fireEvent.click(button("By XP"));
    expect(bodyRows()[0]?.textContent).toContain("Lee Siu Ming");
  });

  test("clicking a column sorts by it, from the top, and again from the bottom", () => {
    mount();
    openStudents();

    // The heading sorts, not the filter chip of the same name.
    fireEvent.click(sortButton(/^Sentence Builder$/));
    // Chan has 60; Lee has 35.
    expect(bodyRows()[0]?.textContent).toContain("Chan Tai Man");

    fireEvent.click(sortButton(/^Sentence Builder$/));
    expect(bodyRows()[0]?.textContent).toContain("Lee Siu Ming");
  });

  test("columns can be switched off, and the choice is remembered", async () => {
    const first = mount();
    openStudents();
    expect(columnHeader(/^Listen & Fill/)).toBeTruthy();

    fireEvent.click(button("Customise"));
    const panel = screen.getByRole("dialog");
    fireEvent.click(
      within(panel).getByRole("switch", { name: "Listen & Fill in the Students table" })
    );
    fireEvent.click(within(panel).getByText("Close"));

    // Once the panel has gone, the table is back without the column.
    await waitFor(() => expect(columnHeader(/^Sentence Builder/)).toBeTruthy());
    expect(columnHeader(/^Listen & Fill/)).toBeNull();
    expect(savedOptions().studentColumns).not.toContain("blanks");

    first.unmount();
    mount();
    openStudents();
    expect(columnHeader(/^Listen & Fill/)).toBeNull();
  });

  test("no student matching the filters says so, and offers to clear them", () => {
    mount();
    openStudents();

    fireEvent.change(screen.getByRole("searchbox"), { target: { value: "nobody" } });

    expect(screen.getByText("No scores match these filters")).toBeTruthy();
    expect(screen.queryAllByRole("row")).toHaveLength(0);
  });
});

describe("the Scores view", () => {
  const openScores = () => fireEvent.click(button("Scores"));

  test("one row per best score, the most recent first", () => {
    mount();
    openScores();

    expect(bodyRows()).toHaveLength(6);
    const first = bodyRows()[0];
    expect(first?.textContent).toContain("Lee Siu Ming");
    expect(first?.textContent).toContain("100%");
    expect(first?.textContent).toContain("Original");
    expect(first?.textContent).toContain("Strategy Match");
  });

  test("a session's title opens what was practised on it, and the discussion behind it", async () => {
    const { onOpenSession } = mount();
    openScores();

    fireEvent.click(screen.getAllByText("Uniform debate")[0]!);

    const drawer = await screen.findByRole("dialog");
    expect(within(drawer).getByText("Uniform debate")).toBeTruthy();
    expect(within(drawer).getByText(/Practised by/)).toBeTruthy();
    expect(within(drawer).getByText(/260 XP/)).toBeTruthy();

    fireEvent.click(within(drawer).getByText("Open the discussion"));
    expect(onOpenSession).toHaveBeenCalledWith("s-2");
  });

  test("a run left part-way is marked on its session", async () => {
    mount();
    openScores();

    fireEvent.click(screen.getAllByText("School rules")[0]!);

    const drawer = await screen.findByRole("dialog");
    expect(within(drawer).getByText("In progress")).toBeTruthy();
  });

  test("Export CSV saves the scores as they are filtered and sorted", async () => {
    mount();
    openScores();
    fireEvent.click(chip("Strategy Match"));

    fireEvent.click(button("Export CSV"));

    const files = await downloads.read();
    expect(files).toHaveLength(1);
    expect(files[0]?.name).toMatch(/^practice-scores-\d{4}-\d{2}-\d{2}\.csv$/);
    const lines = files[0]?.text.split("\r\n") ?? [];
    expect(lines[0]).toBe("Name,Email,Session,Version,Exercise,Score,Played");
    expect(lines.slice(1, 3)).toEqual([
      "Lee Siu Ming,lee@school.edu.hk,Uniform debate,Original,Strategy Match,100,2026-12-06 00:30",
      "",
    ]);
    await waitFor(() => expect(toasts()).toEqual([expect.stringMatching(/^Exported 1 score to practice-scores-/)]));
  });

  test("a student's table exports with a column per exercise", async () => {
    mount();
    fireEvent.click(button("Students"));

    fireEvent.click(button("Export CSV"));

    const files = await downloads.read();
    const lines = files[0]?.text.split("\r\n") ?? [];
    expect(lines[0]).toBe(
      "#,Name,Email,Listen & Fill,Sentence Builder,Strategy Match,Average,XP,Last practised"
    );
    expect(lines[1]).toBe(
      "1,Lee Siu Ming,lee@school.edu.hk,95,35,100,77,260,2026-12-06 00:30"
    );
    expect(lines[2]).toBe("2,Chan Tai Man,chan@example.com,60,60,,60,140,2026-12-05 10:00");
  });
});

describe("the chart options", () => {
  test("each chart swaps how it is drawn, and remembers it", () => {
    mount();

    fireEvent.click(button("By version"));
    fireEvent.click(button("Overall"));
    fireEvent.click(button("Average score"));
    fireEvent.click(button("Star ratings"));

    expect(document.querySelectorAll("svg.recharts-surface")).toHaveLength(4);
    expect(savedOptions()).toMatchObject({
      exerciseChart: "bars",
      bandChart: "donut",
      activityChart: "average",
      distribution: "stars",
    });
  });

  test("Reset to defaults puts the tables back", () => {
    mount();
    localStorage.setItem(STORAGE_KEY, JSON.stringify({ density: "compact", studentColumns: ["rank", "student"] }));

    fireEvent.click(button("Scores"));
    fireEvent.click(button("Customise"));
    const panel = screen.getByRole("dialog");
    fireEvent.click(within(panel).getByText("Reset to defaults"));

    expect(savedOptions()).toEqual(DEFAULT_PRACTICE_OPTIONS);
  });
});

describe("before there is anything to show", () => {
  test("the shape of the report while it loads", () => {
    mount(null);
    const busy = document.querySelector("[aria-busy='true']");
    expect(busy).toBeTruthy();
    expect(within(busy as HTMLElement).getByText(/Loading the practice report/)).toBeTruthy();
  });

  test("what went wrong, and a way to try again", () => {
    const { onRetry } = mount(null, { error: "Couldn't load the practice report." });

    fireEvent.click(button("Try again"));

    expect(onRetry).toHaveBeenCalledTimes(1);
  });

  test("nothing has been practised yet", () => {
    mount({ users: [], worksheets: [] });

    expect(screen.getByText("No online practice yet")).toBeTruthy();
    expect(screen.queryByRole("searchbox")).toBeNull();
  });

  test("a failed refresh keeps the report on screen and says so", () => {
    mount(REPORT, { error: "Couldn't load the practice report." });

    expect(kpi("Best scores")).toBe("6");
    expect(screen.getByText(/Couldn’t refresh/)).toBeTruthy();
    expect(screen.getByText(/Updated 08:00 pm/)).toBeTruthy();
  });
});
