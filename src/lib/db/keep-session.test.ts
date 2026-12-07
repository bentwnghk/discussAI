import { randomUUID } from "node:crypto";
import { existsSync } from "node:fs";
import { mkdir, writeFile, rm } from "node:fs/promises";
import path from "node:path";
import { eq } from "drizzle-orm";
import { afterAll, beforeAll, beforeEach, describe, expect, test, vi } from "vitest";
import { resetTestDatabase } from "@/test/database";
import * as schema from "@/lib/db/schema";
import { keepSession } from "@/lib/db/keep-session";

const pg = await vi.hoisted(async () => {
  const { createTestDatabase } = await import("@/test/database");
  return createTestDatabase();
});
vi.mock("@/lib/db", () => ({ db: pg.db }));

const AUDIO_DIR = path.join(process.cwd(), "tmp", "audio");
const written: string[] = [];

async function addUser(email: string) {
  const [user] = await pg.db.insert(schema.users).values({ email }).returning();
  return user.id;
}

async function addSource(ownerId: string, audio = true) {
  const name = `${randomUUID()}.mp3`;
  if (audio) {
    await mkdir(AUDIO_DIR, { recursive: true });
    await writeFile(path.join(AUDIO_DIR, name), "mp3");
    written.push(name);
  }
  const [row] = await pg.db
    .insert(schema.discussionSessions)
    .values({
      userId: ownerId,
      title: "Teacher's task",
      dialogueMode: "Normal",
      inputMethod: "Enter Topic",
      transcript: [{ speaker: "Candidate A", text: "Hello" }],
      learningNotes: {},
      audioUrl: audio ? `/api/audio/${name}` : null,
      accessCode: "ABC234",
      creditsUsed: 10,
      adjustmentsCreditsUsed: 5,
      worksheets: {
        original: {
          level: "original",
          createdAt: new Date().toISOString(),
          blanks: [[1]],
          prompts: [],
          matching: { pairs: [], order: [] },
          scores: { blanks: { points: 10 } },
          xp: 40,
          runs: { blanks: {} },
        },
      },
    })
    .returning();
  return row;
}

beforeAll(() => resetTestDatabase(pg.client));
beforeEach(() => resetTestDatabase(pg.client));
afterAll(async () => {
  await Promise.all(written.map((name) => rm(path.join(AUDIO_DIR, name), { force: true })));
  await pg.client.close();
});

describe("keepSession", () => {
  test("copies the session for the student, with no access code, own audio and clean worksheets", async () => {
    const teacher = await addUser("t@example.com");
    const student = await addUser("s@example.com");
    const source = await addSource(teacher);

    const result = await keepSession(student, "abc234");
    expect(result.status).toBe("kept");
    if (result.status !== "kept") return;

    const [copy] = await pg.db
      .select()
      .from(schema.discussionSessions)
      .where(eq(schema.discussionSessions.id, result.id));
    expect(copy.userId).toBe(student);
    expect(copy.title).toBe("Teacher's task");
    expect(copy.sourceSessionId).toBe(source.id);
    // No access code: the copy cannot be re-shared on /listen.
    expect(copy.accessCode).toBeNull();
    expect(copy.creditsUsed).toBe(0);
    expect(copy.adjustmentsCreditsUsed).toBe(0);
    expect(copy.audioUrl).not.toBe(source.audioUrl);
    written.push(copy.audioUrl!.split("/").pop()!);
    expect(existsSync(path.join(AUDIO_DIR, copy.audioUrl!.split("/").pop()!))).toBe(true);

    const original = (copy.worksheets as Record<string, Record<string, unknown>>).original;
    expect(original.blanks).toEqual([[1]]);
    expect(original.scores).toBeUndefined();
    expect(original.xp).toBeUndefined();
    expect(original.runs).toBeUndefined();
  });

  test("keeping twice returns the first copy; keeping your own changes nothing", async () => {
    const teacher = await addUser("t@example.com");
    const student = await addUser("s@example.com");
    const source = await addSource(teacher);

    const first = await keepSession(student, "ABC234");
    const second = await keepSession(student, "ABC234");
    expect(second).toEqual({ status: "already-kept", id: (first as { id: string }).id });
    expect(await keepSession(teacher, "ABC234")).toEqual({ status: "own", id: source.id });
    expect(await pg.db.select().from(schema.discussionSessions)).toHaveLength(2);
  });

  test("a session whose audio file is gone is refused, and nothing is copied", async () => {
    const teacher = await addUser("t@example.com");
    const student = await addUser("s@example.com");
    const gone = await addSource(teacher, false);
    expect(await keepSession(student, "ABC234")).toEqual({ status: "no-audio" });

    const [row] = await pg.db.select().from(schema.discussionSessions);
    await pg.db
      .update(schema.discussionSessions)
      .set({ audioUrl: `/api/audio/${randomUUID()}.mp3` })
      .where(eq(schema.discussionSessions.id, gone.id));
    expect(row.id).toBe(gone.id);
    expect(await keepSession(student, "ABC234")).toEqual({ status: "no-audio" });
    expect(await pg.db.select().from(schema.discussionSessions)).toHaveLength(1);
  });

  test("an unknown code is not found", async () => {
    const student = await addUser("s@example.com");
    expect(await keepSession(student, "NOPE22")).toEqual({ status: "not-found" });
  });
});
