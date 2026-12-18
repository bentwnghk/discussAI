// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { Dashboard } from "@/components/admin/dashboard";
import type { StaffContext } from "@/lib/db/staff";
import { stubMatchMedia } from "@/test/client";

const viewer: StaffContext = {
  userId: "admin-1",
  role: "admin",
  schoolId: "school-1",
  schoolName: "Test School",
  email: "admin@test.school",
};

const KLASS = {
  id: "class-9",
  schoolId: "school-1",
  schoolName: "Test School",
  name: "4A",
  form: "Form 4",
  teacherId: null,
  teacherName: null,
  studentCount: 12,
  joinCode: "abc123",
  createdAt: "2026-09-01T00:00:00Z",
};

const ROW = {
  id: "session-1",
  userName: "Ada",
  email: "ada@test.school",
  title: "School uniform debate",
  sessionType: "discussion",
  dialogueMode: "Normal",
  createdAt: "2026-12-01T10:00:00Z",
  lastAdjustedAt: null,
  classList: "4A",
};

let discussionQueries: string[];

/** The admin APIs the dashboard's tabs talk to; the Usage tab's queries are kept. */
function stubAdminApis() {
  discussionQueries = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: string | URL) => {
      const url = new URL(String(input), "http://localhost:3000");
      const json = (body: unknown) => ({ ok: true, status: 200, json: async () => body });
      if (url.pathname === "/api/admin/practice") return json({ worksheets: [] });
      if (url.pathname === "/api/admin/users") return json({ users: [] });
      if (url.pathname === "/api/admin/classes") return json({ classes: [KLASS] });
      if (url.pathname === "/api/admin/discussions") {
        discussionQueries.push(url.search);
        return json({ discussions: [ROW], showCosts: true, generationCost: 10, responseCost: 2 });
      }
      return json({});
    })
  );
}

beforeEach(() => {
  stubMatchMedia();
  stubAdminApis();
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

/** Effects have run and the awaited fetches have landed. */
const settle = () =>
  act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 50));
  });

/** The admin opens the Classes tab and waits for its rows. */
const openClasses = async () => {
  fireEvent.click(screen.getByRole("tab", { name: "Classes" }));
  await waitFor(() => screen.getByRole("button", { name: "View data" }));
};

describe("Dashboard click-throughs", () => {
  test("View data on a class lands on Usage filtered to that class only", async () => {
    render(<Dashboard viewer={viewer} />);
    await settle();
    expect(discussionQueries.length).toBe(1); // the Usage tab's plain first mount
    expect(new URLSearchParams(discussionQueries[0]).get("classId")).toBeNull();

    await openClasses();
    fireEvent.click(screen.getByRole("button", { name: "View data" }));
    await waitFor(() => expect(discussionQueries.length).toBeGreaterThan(1));

    const params = new URLSearchParams(discussionQueries.at(-1));
    expect(params.get("classId")).toBe("class-9");
    expect(params.get("audience")).toBe("students");
  });

  test("a later manual return to Usage shows everyone again", async () => {
    render(<Dashboard viewer={viewer} />);
    await settle();

    await openClasses();
    fireEvent.click(screen.getByRole("button", { name: "View data" }));
    await waitFor(() => expect(discussionQueries.length).toBeGreaterThan(1));
    expect(new URLSearchParams(discussionQueries.at(-1)).get("classId")).toBe("class-9");

    fireEvent.click(screen.getByRole("tab", { name: "Classes" }));
    await settle();
    fireEvent.click(screen.getByRole("tab", { name: "Usage" }));
    await waitFor(() => expect(discussionQueries.length).toBeGreaterThan(2));

    expect(new URLSearchParams(discussionQueries.at(-1)).get("classId")).toBeNull();
  });
});
