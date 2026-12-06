// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { FillCard } from "@/components/practice/fill-card";
import { ScrambleCard } from "@/components/practice/scramble-card";
import { stubMatchMedia } from "@/test/client";

vi.mock("@/hooks/use-credits", () => ({ useCredits: () => ({ refreshBalance: vi.fn() }) }));

const PARTS = [
  { text: "I believe a ", blank: false },
  { text: "ban", blank: true },
  { text: " would ", blank: false },
  { text: "improve", blank: true },
  { text: " focus.", blank: false },
];

const ask = vi.fn();
const coach = { ask, cost: 0.1 };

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
