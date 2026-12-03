import { randomUUID } from "node:crypto";
import { asc, eq, sql } from "drizzle-orm";
import { afterAll, beforeAll, beforeEach, describe, expect, test, vi } from "vitest";
import { readSql, resetTestDatabase } from "@/test/database";
import * as schema from "@/lib/db/schema";
import {
  deleteExpiredUserSessions,
  deleteUserSession,
  isUserSessionActive,
  registerUserSession,
} from "@/lib/db/user-sessions";

// The code under test gets a private PostgreSQL instead of the app's connection.
const pg = await vi.hoisted(async () => {
  const { createTestDatabase } = await import("@/test/database");
  return createTestDatabase();
});
vi.mock("@/lib/db", () => ({ db: pg.db }));

const HOUR = 3_600_000;

const register = (
  userId: string,
  startedAt = Date.now(),
  maxSessions = 2,
  ttlMs = HOUR
) =>
  registerUserSession({
    userId,
    startedAt: new Date(startedAt),
    expiresAt: new Date(startedAt + ttlMs),
    maxSessions,
  });

/** The user's sessions, oldest first. */
const sessionIds = async (userId: string) =>
  (
    await pg.db
      .select({ id: schema.userSessions.id })
      .from(schema.userSessions)
      .where(eq(schema.userSessions.userId, userId))
      .orderBy(asc(schema.userSessions.createdAt))
  ).map((row) => row.id);

let userA: string;
let userB: string;
let admin: string;

beforeAll(async () => {
  await resetTestDatabase(pg.client);
});

afterAll(async () => {
  await pg.client.close();
});

beforeEach(async () => {
  // Sessions go with their users, so new users mean no sessions.
  await pg.db.delete(schema.users).where(sql`true`);
  userA = randomUUID();
  userB = randomUUID();
  admin = randomUUID();
  await pg.db
    .insert(schema.users)
    .values([
      { id: userA, email: "a@example.com", name: "A" },
      { id: userB, email: "b@example.com", name: "B" },
      { id: admin, email: "admin@example.com", name: "Admin" },
    ]);
});

describe("registerUserSession", () => {
  test("keeps the newest sessions and ends the older ones", async () => {
    const now = Date.now();
    const oldest = await register(userA, now - 3000);
    const middle = await register(userA, now - 2000);
    const newest = await register(userA, now - 1000);

    expect(await sessionIds(userA)).toEqual([middle, newest]);
    expect(await isUserSessionActive(oldest!, userA)).toBe(false);
    expect(await isUserSessionActive(middle!, userA)).toBe(true);
    expect(await isUserSessionActive(newest!, userA)).toBe(true);
  });

  test("leaves another user's sessions alone", async () => {
    const other = await register(userB);
    await register(userA);
    await register(userA);

    expect(await sessionIds(userB)).toEqual([other]);
  });

  test("with a limit of 1, ends every other session", async () => {
    await register(userA, Date.now() - 2000);
    await register(userA, Date.now() - 1000);
    const only = await register(userA, Date.now(), 1);

    expect(await sessionIds(userA)).toEqual([only]);
  });

  test("an expired session counts for nothing and goes at the next registration", async () => {
    const live = await register(userA);
    const expired = await register(userA, Date.now() - 2 * HOUR); // ended an hour ago
    expect(await sessionIds(userA)).toEqual([expired, live]);

    const newcomer = await register(userA);
    expect(await sessionIds(userA)).toEqual([live, newcomer]);
    expect(await isUserSessionActive(expired!, userA)).toBe(false);
  });

  test("records the session from its start to the end of its lifetime", async () => {
    const startedAt = Date.now() - 5 * 60_000;
    const id = await register(userA, startedAt, 2, HOUR);
    const [row] = await pg.db
      .select()
      .from(schema.userSessions)
      .where(eq(schema.userSessions.id, id!));

    expect(row.createdAt.getTime()).toBe(startedAt);
    expect(row.expiresAt.getTime()).toBe(startedAt + HOUR);
  });
});

describe("isUserSessionActive", () => {
  test("a session belongs to one user only", async () => {
    const id = await register(userA);

    expect(await isUserSessionActive(id!, userA)).toBe(true);
    expect(await isUserSessionActive(id!, userB)).toBe(false);
    expect(await isUserSessionActive(id!, undefined)).toBe(false);
  });

  test("an unknown or malformed session id is not active", async () => {
    expect(await isUserSessionActive(randomUUID(), userA)).toBe(false);
    expect(await isUserSessionActive("not-a-uuid", userA)).toBe(false);
  });
});

describe("deleting sessions", () => {
  test("deleteUserSession ends that one session", async () => {
    const kept = await register(userA, Date.now() - 1000);
    const ended = await register(userA);

    await deleteUserSession(ended!);

    expect(await sessionIds(userA)).toEqual([kept]);
    expect(await isUserSessionActive(ended!, userA)).toBe(false);
  });

  test("deleteExpiredUserSessions removes only what is past its lifetime", async () => {
    const old = randomUUID();
    const current = randomUUID();
    await pg.db.insert(schema.userSessions).values([
      { id: old, userId: admin, expiresAt: new Date(Date.now() - 1000) },
      { id: current, userId: admin, expiresAt: new Date(Date.now() + HOUR) },
    ]);

    expect(await deleteExpiredUserSessions()).toBe(1);
    expect(await sessionIds(admin)).toEqual([current]);
  });
});

describe("when the session table is missing", () => {
  test("each function reports it instead of throwing, and the log is not flooded", async () => {
    const error = vi.spyOn(console, "error").mockImplementation(() => {});
    await pg.client.exec(`DROP TABLE "user_sessions"`);

    try {
      expect(await register(userA)).toBeNull();
      expect(await isUserSessionActive(randomUUID(), userA)).toBeNull();
      expect(await deleteExpiredUserSessions()).toBe(0);
      await expect(deleteUserSession(randomUUID())).resolves.toBeUndefined();

      expect(error).toHaveBeenCalledTimes(1);
      expect(error.mock.calls[0][0]).toBe("Session store error:");
      expect(String(error.mock.calls[0][1].cause)).toMatch(/does not exist/);
    } finally {
      error.mockRestore();
      // And the SQL migration brings it back.
      await pg.client.exec(readSql("scripts/migrate-add-user-sessions.sql"));
    }

    expect(await sessionIds(userA)).toEqual([]);
    expect(await register(userA)).toBeTypeOf("string");
  });
});
