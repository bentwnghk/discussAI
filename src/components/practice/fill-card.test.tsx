// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { FillCard } from "@/components/practice/fill-card";
import { ScrambleCard } from "@/components/practice/scramble-card";
import { stubMatchMedia } from "@/test/client";
import type { PracticeItemState } from "@/types";

vi.mock("@/hooks/use-credits", () => ({ useCredits: () => ({ refreshBalance: vi.fn() }) }));

const PARTS = [
  { text: "I believe a ", blank: false },
  { text: "ban", blank: true },
  { text: " would ", blank: false },
  { text: "improve", blank: true },
  { text: " focus.", blank: false },
];

const ask = vi.fn();
const judge = vi.fn();
const coach = { ask, judge, cost: 0.1 };

function renderFill(onDone = vi.fn(), onNext = vi.fn()) {
  render(
    <FillCard
      parts={PARTS}
      answers={["ban", "improve"]}
      kind="blank"
      ref_={{ turn: 0 }}
      coach={coach}
      top={<p>top</p>}
      onDone={onDone}
      isLast={false}
      onNext={onNext}
    />
  );
  return { onDone, onNext };
}

const type = (label: string, value: string) =>
  fireEvent.change(screen.getByLabelText(label), { target: { value } });

beforeEach(() => {
  stubMatchMedia();
  ask.mockReset();
  judge.mockReset();
  judge.mockResolvedValue(null);
  ask.mockResolvedValue({ message: "Because it fits.", chinese: "因為合適。" });
});
afterEach(cleanup);

describe("FillCard", () => {
  test("a perfect first try scores full points and shows the tutor's reason", async () => {
    const { onDone } = renderFill();
    type("Blank 1", "ban");
    type("Blank 2", "Improve");
    fireEvent.click(screen.getByRole("button", { name: /^Check/ }));

    await screen.findByText("Because it fits.");
    expect(onDone).toHaveBeenCalledWith(10, true);
    expect(screen.getByText(/Correct! \+10 points/)).toBeTruthy();
    expect(ask).toHaveBeenCalledWith(expect.objectContaining({ mode: "feedback", correct: true, final: true }));
  });

  test("asks for every blank before checking, without using a try", () => {
    renderFill();
    type("Blank 1", "ban");
    fireEvent.click(screen.getByRole("button", { name: /^Check/ }));
    expect(screen.getByRole("alert").textContent).toMatch(/every blank/);
    expect(ask).not.toHaveBeenCalled();
  });

  test("a wrong try keeps the right blank, withholds the answer and allows a second try for half points", async () => {
    const { onDone } = renderFill();
    type("Blank 1", "ban");
    type("Blank 2", "reduce");
    fireEvent.click(screen.getByRole("button", { name: /^Check/ }));

    await screen.findByText("Because it fits.");
    expect(onDone).not.toHaveBeenCalled();
    expect(ask).toHaveBeenCalledWith(expect.objectContaining({ correct: false, final: false }));
    expect((screen.getByLabelText("Blank 1") as HTMLInputElement).readOnly).toBe(true);
    expect(screen.queryByText(/The answer:/)).toBeNull();

    type("Blank 2", "improve");
    fireEvent.click(screen.getByRole("button", { name: /Check again/ }));
    await waitFor(() => expect(onDone).toHaveBeenCalledWith(8, false));
  });

  test("after the last try it shows the answers and still lets the student move on", async () => {
    const { onDone, onNext } = renderFill();
    for (let i = 0; i < 2; i++) {
      type("Blank 1", "ban");
      type("Blank 2", "reduce");
      fireEvent.click(screen.getByRole("button", { name: /Check/ }));
      await screen.findByText("Because it fits.");
    }
    expect(onDone).toHaveBeenCalledWith(5, false);
    expect(screen.getByText(/The answer: ban, improve/)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: /Next/ }));
    expect(onNext).toHaveBeenCalled();
  });

  test("a hint shows the first letter at once, the tutor's clue follows, and it costs points", async () => {
    const { onDone } = renderFill();
    fireEvent.click(screen.getByRole("button", { name: /Hint \(3 left\)/ }));
    expect(screen.getByText(/Blank 1: Starts with “b” and has 3 letters/)).toBeTruthy();
    await screen.findByText("Because it fits.");
    expect(ask).toHaveBeenCalledWith(expect.objectContaining({ mode: "hint", hintLevel: 1 }));

    type("Blank 1", "ban");
    type("Blank 2", "improve");
    fireEvent.click(screen.getByRole("button", { name: /^Check/ }));
    await waitFor(() => expect(onDone).toHaveBeenCalledWith(8, false));
  });

  test("keeps going when the tutor cannot answer", async () => {
    ask.mockResolvedValue({ error: "The tutor could not answer just now." });
    renderFill();
    type("Blank 1", "ban");
    type("Blank 2", "improve");
    fireEvent.click(screen.getByRole("button", { name: /^Check/ }));
    await screen.findByText("The tutor could not answer just now.");
    expect(screen.getByRole("button", { name: /Next/ })).toBeTruthy();
  });
});

describe("ScrambleCard", () => {
  const tiles = ["students.", "phones", "many", "distract"];
  const words = ["phones", "distract", "many", "students."];

  function renderScramble() {
    const onDone = vi.fn();
    render(
      <ScrambleCard
        tiles={tiles}
        words={words}
        english="Phones distract many students."
        chinese="手機令學生分心。"
        ref_={{ prompt: 0, idea: 0, sentence: 0 }}
        coach={coach}
        onDone={onDone}
        isLast
        onNext={vi.fn()}
      />
    );
    return onDone;
  }

  const tap = (word: string) => fireEvent.click(screen.getByRole("button", { name: word }));

  test("cannot be checked until every word is placed", () => {
    renderScramble();
    tap("phones");
    expect((screen.getByRole("button", { name: /Check/ }) as HTMLButtonElement).disabled).toBe(true);
  });

  test("the right order scores and explains", async () => {
    const onDone = renderScramble();
    for (const word of words) tap(word);
    fireEvent.click(screen.getByRole("button", { name: /Check/ }));
    await screen.findByText("Because it fits.");
    expect(onDone).toHaveBeenCalledWith(10, true);
    expect(screen.getByRole("button", { name: /See my score/ })).toBeTruthy();
  });

  test("a wrong order sends the order to the tutor and allows a retry", async () => {
    const onDone = renderScramble();
    for (const word of ["phones", "many", "distract", "students."]) tap(word);
    fireEvent.click(screen.getByRole("button", { name: /Check/ }));
    await screen.findByText("Because it fits.");
    expect(onDone).not.toHaveBeenCalled();
    expect(ask).toHaveBeenCalledWith(
      expect.objectContaining({ kind: "scramble", answer: ["phones", "many", "distract", "students."], final: false })
    );
    expect(screen.getByText(/Green words are in the right place/)).toBeTruthy();
  });

  test("tapping a placed word takes it back", () => {
    renderScramble();
    tap("phones");
    tap("phones");
    expect(screen.getByText(/Tap the words below/)).toBeTruthy();
  });
});

describe("FillCard resume", () => {
  const snapshot: PracticeItemState = {
    values: ["ban", "reduce"],
    locked: [true, false],
    verdicts: ["correct", "wrong"],
    solvedAt: [1, 99],
    attempt: 1,
    hints: 1,
    outcome: null,
  };

  function renderResumed(onDone = vi.fn(), onItemState = vi.fn()) {
    render(
      <FillCard
        parts={PARTS}
        answers={["ban", "improve"]}
        kind="blank"
        ref_={{ turn: 0 }}
        coach={coach}
        top={null}
        onDone={onDone}
        isLast={false}
        onNext={vi.fn()}
        initial={snapshot}
        onItemState={onItemState}
      />
    );
    return { onDone, onItemState };
  }

  test("restores the typed words, the locked blank and the try count", () => {
    renderResumed();
    expect((screen.getByLabelText("Blank 1") as HTMLInputElement).value).toBe("ban");
    expect((screen.getByLabelText("Blank 1") as HTMLInputElement).readOnly).toBe(true);
    expect((screen.getByLabelText("Blank 2") as HTMLInputElement).value).toBe("reduce");
    // One try was already used, so the button offers the second one.
    expect(screen.getByRole("button", { name: /Check again/ })).toBeTruthy();
  });

  test("finishing the resumed item scores the whole item, not just the rest", async () => {
    const { onDone } = renderResumed();
    type("Blank 2", "improve");
    fireEvent.click(screen.getByRole("button", { name: /Check again/ }));
    // First blank solved on try 1, second on try 2, one hint: (10 + 5) / 2 - 2 = 5.5 -> 6
    await waitFor(() => expect(onDone).toHaveBeenCalledWith(6, false));
  });

  test("reports its state upward as it changes", () => {
    const { onItemState } = renderResumed();
    expect(onItemState).toHaveBeenCalledWith(
      expect.objectContaining({ attempt: 1, hints: 1, values: ["ban", "reduce"] })
    );
  });

  test("an item that was finished before the save keeps its Next step", () => {
    const onNext = vi.fn();
    render(
      <FillCard
        parts={PARTS}
        answers={["ban", "improve"]}
        kind="blank"
        ref_={{ turn: 0 }}
        coach={coach}
        top={null}
        onDone={vi.fn()}
        isLast
        onNext={onNext}
        initial={{ ...snapshot, attempt: 2, outcome: { points: 5, solved: false } }}
      />
    );
    expect(screen.getByText(/The answer: ban, improve/)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: /See my score/ }));
    expect(onNext).toHaveBeenCalled();
  });
});

describe("ScrambleCard resume", () => {
  const tiles = ["students.", "phones", "many", "distract"];
  const words = ["phones", "distract", "many", "students."];

  test("restores the tiles placed so far", () => {
    const onItemState = vi.fn();
    render(
      <ScrambleCard
        tiles={tiles}
        words={words}
        english="Phones distract many students."
        chinese="手機令學生分心。"
        ref_={{ prompt: 0, idea: 0, sentence: 0 }}
        coach={coach}
        onDone={vi.fn()}
        isLast
        onNext={vi.fn()}
        initial={{ order: [1, 3], attempt: 0, hints: 1 }}
        onItemState={onItemState}
      />
    );
    // Placed tiles appear in the answer area; the rest stay in the bank.
    const placed = screen.getByRole("button", { name: "phones" }).closest("[aria-label='Your sentence']");
    expect(placed).toBeTruthy();
    expect(placed?.textContent).toContain("distract");
    // One hint was already used on this item.
    expect(screen.getByRole("button", { name: /Hint \(2 left\)/ })).toBeTruthy();
    expect(onItemState).toHaveBeenCalledWith(expect.objectContaining({ order: [1, 3], hints: 1 }));
  });

  test("finishing a resumed attempt scores on top of the saved run", async () => {
    const onDone = vi.fn();
    render(
      <ScrambleCard
        tiles={tiles}
        words={words}
        english="Phones distract many students."
        chinese="手機令學生分心。"
        ref_={{ prompt: 0, idea: 0, sentence: 0 }}
        coach={coach}
        onDone={onDone}
        isLast
        onNext={vi.fn()}
        initial={{ order: [1, 3], attempt: 1, hints: 0 }}
      />
    );
    // The first two tiles are placed; add the rest in the right order.
    fireEvent.click(screen.getByRole("button", { name: "many" }));
    fireEvent.click(screen.getByRole("button", { name: "students." }));
    fireEvent.click(screen.getByRole("button", { name: /Check again/ }));
    await waitFor(() => expect(onDone).toHaveBeenCalledWith(5, false));
  });

  test("a translation accepts a word the AI judges to fit, but a blank sentence does not ask the AI", async () => {
    judge.mockResolvedValue([true]);
    const onDone = vi.fn();
    render(
      <FillCard
        parts={[
          { text: "", blank: true },
          { text: " people may feel lonely.", blank: false },
        ]}
        answers={["Older"]}
        kind="translate"
        ref_={{ prompt: 0, idea: 0, sentence: 0 }}
        coach={coach}
        top={<p>top</p>}
        onDone={onDone}
        isLast={false}
        onNext={vi.fn()}
      />
    );
    type("Blank 1", "Elderly");
    fireEvent.click(screen.getByRole("button", { name: /^Check/ }));
    await waitFor(() => expect(onDone).toHaveBeenCalledWith(10, true));
    expect(judge).toHaveBeenCalledWith({ prompt: 0, idea: 0, sentence: 0 }, ["Elderly"]);

    cleanup();
    judge.mockClear();
    renderFill();
    type("Blank 1", "ban");
    type("Blank 2", "wrong");
    fireEvent.click(screen.getByRole("button", { name: /^Check/ }));
    await screen.findByText(/Not quite/);
    expect(judge).not.toHaveBeenCalled();
  });
});
