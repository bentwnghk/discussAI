// @vitest-environment jsdom
import { beforeEach, afterEach, describe, expect, test, vi } from "vitest";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { WorksheetCard } from "@/components/history/worksheet-card";
import type { WorksheetSummaries } from "@/types";

vi.mock("@/hooks/use-credits", () => ({ useCredits: () => ({ refreshBalance: vi.fn() }) }));

const worksheets: WorksheetSummaries = {
  original: { createdAt: new Date().toISOString() },
};

type CardProps = Parameters<typeof WorksheetCard>[0];

const renderCard = (props: Partial<CardProps> = {}) =>
  render(
    <WorksheetCard
      sessionId="8a1c6a37-8f0b-4a37-9a33-2f4e5a3b1c11"
      sessionType="discussion"
      level="original"
      worksheets={worksheets}
      downloadBase="ws"
      onGenerated={() => {}}
      {...props}
    />
  );

const openWordMode = () => fireEvent.click(screen.getByRole("radio", { name: /Print it/ }));

beforeEach(() => {
  vi.stubGlobal(
    "fetch",
    vi.fn(async () => new Response(JSON.stringify({}), { status: 200 }))
  );
});
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("WorksheetCard", () => {
  test("the owner sees the answers code to hand out", () => {
    renderCard({ answersCode: "X7K2QP" });
    openWordMode();
    expect(screen.getByText("X7K2QP")).toBeDefined();
  });

  test("a kept copy unlocks the teacher copy only with the answers code", async () => {
    // The rest parameter keeps the call records two elements long, so the
    // assertions can read the request body.
    const fetchMock = vi.fn(async (...[url]: [string, RequestInit?]) =>
      url.startsWith("/api/worksheet/docx")
        ? new Response(
            JSON.stringify({
              error: "That answers code is not right. Ask the teacher who shared this session.",
            }),
            { status: 403 }
          )
        : new Response(JSON.stringify({}), { status: 200 })
    );
    vi.stubGlobal("fetch", fetchMock);
    renderCard({ needsAnswersCode: true });
    openWordMode();

    const teacherButton = () =>
      screen.getByRole("button", { name: /Teacher copy/ }) as HTMLButtonElement;
    expect(teacherButton().disabled).toBe(true);

    const input = screen.getByLabelText("Answers code from your teacher") as HTMLInputElement;
    fireEvent.change(input, { target: { value: "x7k2qp" } });
    expect(teacherButton().disabled).toBe(false);
    fireEvent.click(teacherButton());

    await screen.findByText(/not right/i);
    const call = fetchMock.mock.calls.find(([url]) => String(url).startsWith("/api/worksheet/docx"));
    const body = JSON.parse(String(call?.[1]?.body));
    expect(body.answersCode).toBe("X7K2QP");
    expect(body.exercises).toEqual(["blanks", "scramble", "matching"]);
  });
});
