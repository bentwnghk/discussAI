import { randomUUID } from "node:crypto";
import { sql } from "drizzle-orm";
import { afterAll, beforeAll, beforeEach, describe, expect, test, vi } from "vitest";
import { readSql, resetTestDatabase } from "@/test/database";
import * as schema from "@/lib/db/schema";

// The code under test gets a private PostgreSQL instead of the app's
// connection, and whoever the test says is signed in.
const pg = await vi.hoisted(async () => {
  const { createTestDatabase } = await import("@/test/database");
  return createTestDatabase();
});
const signedIn = vi.hoisted(() => ({ session: null as object | null }));
vi.mock("@/lib/db", () => ({ db: pg.db }));
vi.mock("@/lib/auth", () => ({ auth: async () => signedIn.session }));

import { GET } from "@/app/api/admin/practice/route";

const ADMIN_EMAIL = "admin@example.com";
const PLAYED = "2026-12-01T08:00:00.000Z";

/** A worksheet as the generation route stores it: exercises, answers and all. */
function storedWorksheet(level: string) {
  return {
    level,
    createdAt: "2026-11-20T02:00:00.000Z",
    blanks: [[3]],
    prompts: [{ prompt: "Secret prompt", ideas: [{ sentences: [] }] }],
    matching: { pairs: [{ strategy: "Secret strategy", example: "Secret example", speaker: null }], order: [0] },
    scores: { blanks: { percent: 80, points: 16, max: 20, stars: 2, playedAt: PLAYED } },
    xp: 120,
    runs: {
      scramble: {
        index: 2,
        points: 10,
        bonusXp: 1,
        streak: 0,
        bestStreak: 2,
        item: null,
        savedAt: "2026-12-02T09:00:00.000Z",
      },
    },
  };
}

let adminId: string;
let studentId: string;
let practised: string;
let bare: string;
let empty: string;

beforeAll(async () => {
  await resetTestDatabase(pg.client);
  vi.stubEnv("ADMIN_EMAIL", ADMIN_EMAIL);
});

afterAll(async () => {
  await pg.client.close();
  vi.unstubAllEnvs();
});

beforeEach(async () => {
  // Sessions go with their users, so new users mean no sessions.
  await pg.db.delete(schema.users).where(sql`true`);
  adminId = randomUUID();
  studentId = randomUUID();
  await pg.db.insert(schema.users).values([
    { id: adminId, email: ADMIN_EMAIL, name: "Admin" },
    { id: studentId, email: "student@example.com", name: "Chan Tai Man" },
  ]);

  const base = {
    userId: studentId,
    dialogueMode: "Normal",
    inputMethod: "Enter Topic",
    transcript: [],
    learningNotes: { ideas: "", language: "", communication_strategies: "" },
  };
  practised = randomUUID();
  bare = randomUUID();
  empty = randomUUID();
  await pg.db.insert(schema.discussionSessions).values([
    {
      ...base,
      id: practised,
      title: "School rules",
      practiceCreditsUsed: 1.5,
      worksheets: {
        advanced: storedWorksheet("advanced"),
        original: storedWorksheet("original"),
        simpler: storedWorksheet("simpler"),
      },
    },
    { ...base, id: bare, title: "No worksheet yet" },
    { ...base, id: empty, title: "An empty column", worksheets: {} },
  ]);
});

describe("GET /api/admin/practice", () => {
  test("refuses anyone who is not signed in as staff", async () => {
    signedIn.session = null;
    expect((await GET()).status).toBe(401);

    signedIn.session = { user: { id: studentId, email: "student@example.com" } };
    expect((await GET()).status).toBe(403);
  });

  test("reports every stored worksheet, hardest version last, without its answers", async () => {
    signedIn.session = { user: { id: adminId, email: ADMIN_EMAIL } };

    const response = await GET();
    expect(response.status).toBe(200);
    const report = await response.json();

    expect(report.worksheets).toHaveLength(3);
    expect(report.worksheets.map((worksheet: { level: string }) => worksheet.level)).toEqual([
      "simpler",
      "original",
      "advanced",
    ]);
    expect(report.worksheets[1]).toEqual({
      sessionId: practised,
      title: "School rules",
      sessionType: "discussion",
      userId: studentId,
      userName: "Chan Tai Man",
      email: "student@example.com",
      level: "original",
      createdAt: "2026-11-20T02:00:00.000Z",
      // 120 banked by finished runs, plus the paused scramble run's 10 + 1.
      xp: 131,
      scores: { blanks: { percent: 80, points: 16, max: 20, stars: 2, playedAt: PLAYED } },
      paused: [{ exercise: "scramble", savedAt: "2026-12-02T09:00:00.000Z" }],
      practiceCreditsUsed: 1.5,
    });
    // The users in scope travel with the report, for the browser's filters.
    expect(report.users).toEqual([
      {
        id: adminId,
        name: "Admin",
        email: ADMIN_EMAIL,
        role: "super-admin",
        schoolId: null,
        classes: [],
      },
      {
        id: studentId,
        name: "Chan Tai Man",
        email: "student@example.com",
        role: "student",
        schoolId: null,
        classes: [],
      },
    ]);

    // The admin sees how students did, not what the answers were.
    expect(JSON.stringify(report)).not.toContain("Secret");
    expect(JSON.stringify(report)).not.toContain(bare);
    expect(JSON.stringify(report)).not.toContain(empty);
  });

  test("says so, and logs why, when the database fails", async () => {
    signedIn.session = { user: { id: adminId, email: ADMIN_EMAIL } };
    const error = vi.spyOn(console, "error").mockImplementation(() => {});
    await pg.client.exec(`DROP TABLE "discussion_sessions"`);

    try {
      const response = await GET();
      expect(response.status).toBe(500);
      expect(await response.json()).toEqual({ error: "Failed to fetch the practice report." });
      expect(error).toHaveBeenCalledTimes(1);
      expect(error.mock.calls[0][0]).toBe("Admin practice GET error:");
    } finally {
      error.mockRestore();
      // And the fresh-install script brings it back.
      await pg.client.exec(readSql("scripts/init-db.sql"));
    }

    signedIn.session = { user: { id: adminId, email: ADMIN_EMAIL } };
    expect((await GET()).status).toBe(200);
  });
});
