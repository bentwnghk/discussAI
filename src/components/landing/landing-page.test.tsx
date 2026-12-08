// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { signIn } from "next-auth/react";
import { LandingPage } from "@/components/landing/landing-page";
import { creditsLine } from "@/components/landing/landing-hero";
import { SAMPLE_STUDENTS } from "@/components/landing/landing-sample";
import { stubMatchMedia } from "@/test/client";

vi.mock("next-auth/react", () => ({ signIn: vi.fn() }));
// jsdom has no canvas for the QR code library to draw on.
vi.mock("qrcode", () => ({
  default: { toDataURL: vi.fn(() => Promise.resolve("data:image/png;base64,bW9jaw")) },
}));

const QR_SRC = "data:image/png;base64,bW9jaw";

const PROPS = {
  welcomeCredits: 20,
  generationCost: 10,
  responseCost: 2,
  adjustCost: 10,
  adjustResponseCost: 2,
  worksheetCost: 5,
  practiceCoachCost: 0.1,
};

/** What motion needs to consider something on screen. */
function stubIntersectionObserver() {
  vi.stubGlobal(
    "IntersectionObserver",
    class {
      callback: (entries: unknown[], observer: unknown) => void;
      constructor(callback: (entries: unknown[], observer: unknown) => void) {
        this.callback = callback;
      }
      observe(target: Element) {
        this.callback([{ isIntersecting: true, target, intersectionRatio: 1 }], this);
      }
      unobserve() {}
      disconnect() {}
      takeRecords() {
        return [];
      }
    }
  );
}

const renderPage = () => render(<LandingPage {...PROPS} />);

const gameTablist = () => screen.getByRole("tablist", { name: "Online practice games" });
const selected = (element: Element) => element.getAttribute("aria-selected");

beforeEach(() => {
  stubMatchMedia();
  stubIntersectionObserver();
  vi.mocked(signIn).mockClear();
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

describe("LandingPage", () => {
  test("has a band, with its heading, for every part of the story", () => {
    renderPage();

    expect(screen.getByRole("heading", { level: 1, name: "Think it. Hear it. Practise it." })).toBeDefined();
    for (const name of [
      "Your Paper 4 journey, start to finish",
      "Don't just listen. Practise.",
      "Prefer paper? Print the worksheet.",
      "Print it for class. See who practised.",
      "Your ideas first. AI helps you grow them.",
      "Too hard or too easy? Change the level.",
      "Scan once. Listen anywhere.",
      // The grade is set apart in its own span, which adds a space before the question mark.
      /Ready to speak like a 5\*\*\s*\?/,
    ]) {
      expect(screen.getByRole("heading", { level: 2, name }), String(name)).toBeDefined();
    }
  });

  test("counts worksheets among what the welcome credits cover", () => {
    renderPage();

    // Once in the hero and once at the end.
    expect(screen.getAllByText(/20 free credits — 2 discussions, 10 responses or 4 worksheets/)).toHaveLength(2);
    // A cost of zero cannot be divided into, so nothing is promised.
    expect(creditsLine(20, { discussion: 10, response: 2, worksheet: 0 })).toBe("20 free credits to get you started");
  });

  test("the three games are tabs, and picking one stops them moving on by themselves", async () => {
    vi.useFakeTimers({ toFake: ["setInterval", "clearInterval"] });
    renderPage();

    const tabs = within(gameTablist()).getAllByRole("tab");
    expect(tabs.map((tab) => tab.getAttribute("aria-label"))).toEqual([
      "Listen & Fill",
      "Sentence Builder",
      "Strategy Match",
    ]);
    expect(selected(tabs[0])).toBe("true");
    expect(await screen.findByRole("tabpanel", { name: "Listen & Fill" })).toBeDefined();

    // Left alone, the showcase moves to the next game.
    await act(async () => {
      vi.advanceTimersByTime(6000);
    });
    expect(selected(tabs[1])).toBe("true");

    fireEvent.click(tabs[0]);
    expect(selected(tabs[0])).toBe("true");
    await act(async () => {
      vi.advanceTimersByTime(30000);
    });
    expect(selected(tabs[0])).toBe("true");
    expect(await screen.findByRole("tabpanel", { name: "Listen & Fill" })).toBeDefined();
  });

  test("the arrow keys move between the games", async () => {
    renderPage();
    const tabs = within(gameTablist()).getAllByRole("tab");

    fireEvent.keyDown(gameTablist(), { key: "End" });
    expect(selected(tabs[2])).toBe("true");
    fireEvent.keyDown(gameTablist(), { key: "ArrowRight" });
    // Round the end, back to the first.
    expect(selected(tabs[0])).toBe("true");
    fireEvent.keyDown(gameTablist(), { key: "ArrowLeft" });
    expect(selected(tabs[2])).toBe("true");
    // Each change lets the last screen finish leaving before the next one comes in.
    expect(
      await screen.findByRole("tabpanel", { name: "Strategy Match" }, { timeout: 4000 })
    ).toBeDefined();
  });

  test("the printed worksheet has its pages and its two copies", async () => {
    renderPage();

    const pages = within(screen.getByRole("tablist", { name: "Pages of the worksheet" })).getAllByRole("tab");
    expect(pages.map((tab) => tab.textContent)).toEqual([
      "1. Fill in the Blanks 填充題",
      "2. Word Scramble & Translation 重組句子及翻譯",
      "3. Matching 配對題",
    ]);

    const panel = () => screen.getByRole("tabpanel", { name: /Fill in the Blanks|Word Scramble|Matching/ });
    const student = screen.getByRole("button", { name: "Student worksheet 學生版" });
    const teacher = screen.getByRole("button", { name: "Teacher copy with answers 教師版" });
    expect(student.getAttribute("aria-pressed")).toBe("true");
    expect(teacher.getAttribute("aria-pressed")).toBe("false");
    expect(panel().getAttribute("aria-label")).toBe("Fill in the Blanks: the student worksheet");

    fireEvent.click(pages[2]);
    expect(selected(pages[2])).toBe("true");
    expect(panel().getAttribute("aria-label")).toBe("Matching: the student worksheet");

    fireEvent.click(teacher);
    expect(teacher.getAttribute("aria-pressed")).toBe("true");
    expect(student.getAttribute("aria-pressed")).toBe("false");
    await waitFor(() =>
      expect(panel().getAttribute("aria-label")).toBe("Matching: the teacher copy with every answer in red")
    );
  });

  test("every mockup is cut from the one sample session, with real QR codes", async () => {
    const { container } = renderPage();

    // The session's title and speakers reach the worksheet, the transcript and the report alike.
    const sheet = container.querySelector(".landing-sheet-font");
    expect(sheet?.textContent).toContain("Should mobile phones be banned on campus?");
    expect(sheet?.textContent).toContain("Candidate C");
    // The hero's transcript, and Guided mode's card.
    expect(screen.getAllByText("Candidate C:").length).toBeGreaterThan(0);
    expect(screen.getByText("How it was developed 如何發展")).toBeDefined();

    // The QR codes are drawn in the browser, so they arrive a moment later.
    await waitFor(() => expect(container.querySelectorAll(`img[src="${QR_SRC}"]`).length).toBeGreaterThan(2));
  });

  test("the teacher's report switches between its views", () => {
    renderPage();

    const views = within(screen.getByRole("group", { name: "Practice report view" }));
    const overview = views.getByRole("button", { name: "Overview" });
    expect(overview.getAttribute("aria-pressed")).toBe("true");

    fireEvent.click(views.getByRole("button", { name: "Students" }));
    expect(views.getByRole("button", { name: "Students" }).getAttribute("aria-pressed")).toBe("true");
    expect(overview.getAttribute("aria-pressed")).toBe("false");
    expect(screen.getByRole("cell", { name: new RegExp(SAMPLE_STUDENTS[0].name) })).toBeDefined();

    fireEvent.click(views.getByRole("button", { name: "Scores" }));
    expect(screen.getByRole("columnheader", { name: "Session" })).toBeDefined();
  });

  test("the buttons that start sign-in do so with Google, on the way to a discussion", () => {
    renderPage();

    const [hero, end] = screen.getAllByRole("button", { name: /Get started free|Sign in with Google/ });
    fireEvent.click(hero);
    fireEvent.click(end);

    expect(vi.mocked(signIn)).toHaveBeenCalledTimes(2);
    expect(vi.mocked(signIn)).toHaveBeenCalledWith("google", { callbackUrl: "/discuss" });
  });
});
