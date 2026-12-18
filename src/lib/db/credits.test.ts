import { randomUUID } from "node:crypto";
import { eq, sql } from "drizzle-orm";
import { afterAll, beforeAll, beforeEach, describe, expect, test, vi } from "vitest";
import { resetTestDatabase } from "@/test/database";
import * as schema from "@/lib/db/schema";

// The code under test gets a private PostgreSQL instead of the app's connection.
const pg = await vi.hoisted(async () => {
  const { createTestDatabase } = await import("@/test/database");
  return createTestDatabase();
});
vi.mock("@/lib/db", () => ({ db: pg.db }));

import { ensureCreditsRecord, getCreditSummary, syncMonthlyCredits, refreshMonthlyGrant, applySchoolGrantChange, deductCredits } from "@/lib/db/credits";
import { assignUserSchool } from "@/lib/db/staff";

const SCHOOL_EMAIL = "member@school.edu.hk";

let schoolId: string;
let userId: string;

beforeAll(async () => {
  await resetTestDatabase(pg.client);
});

beforeEach(async () => {
  vi.stubEnv("SPECIAL_ACCESS_EMAILS", "");
  vi.stubEnv("SPECIAL_MONTHLY_CREDITS", "0");
  await pg.db.delete(schema.users).where(sql`true`);
  schoolId = randomUUID();
  userId = randomUUID();
  await pg.db.insert(schema.schools).values({
    id: schoolId,
    name: "St. Mary's College",
    domains: ["school.edu.hk"],
    monthlyCredits: 0,
  });
  await pg.db
    .insert(schema.users)
    .values({ id: userId, email: SCHOOL_EMAIL, name: "Member", schoolId });
  await ensureCreditsRecord(userId);
});

afterAll(async () => {
  await pg.client.close();
  vi.unstubAllEnvs();
});

async function creditsRow() {
  const [row] = await pg.db.select().from(schema.credits).where(eq(schema.credits.userId, userId));
  return row;
}

async function grants() {
  return pg.db
    .select()
    .from(schema.creditTransactions)
    .where(eq(schema.creditTransactions.userId, userId));
}

describe("the monthly grant", () => {
  test("a school without a grant grants nothing", async () => {
    await syncMonthlyCredits(userId);
    expect((await creditsRow()).monthlyBalance).toBe(0);
    expect((await creditsRow()).monthlyGrant).toBe(0);
  });

  test("the special-access env grant still applies on its own", async () => {
    vi.stubEnv("SPECIAL_ACCESS_EMAILS", "school.edu.hk");
    vi.stubEnv("SPECIAL_MONTHLY_CREDITS", "50");
    await syncMonthlyCredits(userId);
    expect((await creditsRow()).monthlyBalance).toBe(50);
    expect((await creditsRow()).monthlyGrant).toBe(50);
  });

  test("a school grant larger than the env one wins, and the ledger names the school", async () => {
    vi.stubEnv("SPECIAL_ACCESS_EMAILS", "school.edu.hk");
    vi.stubEnv("SPECIAL_MONTHLY_CREDITS", "50");
    await pg.db.update(schema.schools).set({ monthlyCredits: 100 }).where(eq(schema.schools.id, schoolId));

    await syncMonthlyCredits(userId);

    const row = await creditsRow();
    expect(row.monthlyBalance).toBe(100);
    expect(row.monthlyGrant).toBe(100);
    const ledger = await grants();
    expect(
      ledger.some((t) => (t.description ?? "").includes("St. Mary's College"))
    ).toBe(true);
  });

  test("the env grant wins when it is larger", async () => {
    vi.stubEnv("SPECIAL_ACCESS_EMAILS", "school.edu.hk");
    vi.stubEnv("SPECIAL_MONTHLY_CREDITS", "80");
    await pg.db.update(schema.schools).set({ monthlyCredits: 30 }).where(eq(schema.schools.id, schoolId));

    await syncMonthlyCredits(userId);
    expect((await creditsRow()).monthlyBalance).toBe(80);
  });

  test("raising the school's grant tops members up at once", async () => {
    await pg.db.update(schema.schools).set({ monthlyCredits: 100 }).where(eq(schema.schools.id, schoolId));
    await syncMonthlyCredits(userId);
    expect((await creditsRow()).monthlyBalance).toBe(100);

    // The Schools tab's save: a raise lands immediately.
    await pg.db.update(schema.schools).set({ monthlyCredits: 120 }).where(eq(schema.schools.id, schoolId));
    await applySchoolGrantChange(schoolId);

    const row = await creditsRow();
    expect(row.monthlyBalance).toBe(120);
    expect(row.monthlyGrant).toBe(120);
    const descriptions = (await grants()).map((t) => t.description);
    expect(descriptions.some((d) => (d ?? "").includes("topped up"))).toBe(true);
  });

  test("lowering the grant does not claw anything back this month", async () => {
    await pg.db.update(schema.schools).set({ monthlyCredits: 100 }).where(eq(schema.schools.id, schoolId));
    await syncMonthlyCredits(userId);

    await pg.db.update(schema.schools).set({ monthlyCredits: 10 }).where(eq(schema.schools.id, schoolId));
    await refreshMonthlyGrant(userId);

    expect((await creditsRow()).monthlyBalance).toBe(100);
    expect((await creditsRow()).monthlyGrant).toBe(100);
  });

  test("a mid-month join brings the grant with it; leaving stops the renewal", async () => {
    await pg.db.update(schema.schools).set({ monthlyCredits: 100 }).where(eq(schema.schools.id, schoolId));
    // The member has no school yet in this scenario.
    await pg.db.update(schema.users).set({ schoolId: null }).where(eq(schema.users.id, userId));
    await syncMonthlyCredits(userId);
    expect((await creditsRow()).monthlyBalance).toBe(0);

    await assignUserSchool(userId, schoolId);
    expect((await creditsRow()).monthlyBalance).toBe(100);

    await assignUserSchool(userId, null);
    // Nothing is clawed back; the grant is simply not renewed next month.
    expect((await creditsRow()).monthlyBalance).toBe(100);
  });

  test("monthly credits are spent before purchased ones", async () => {
    vi.stubEnv("SPECIAL_ACCESS_EMAILS", "school.edu.hk");
    vi.stubEnv("SPECIAL_MONTHLY_CREDITS", "50");
    await syncMonthlyCredits(userId);

    const result = await deductCredits(userId, 10, "A discussion", "generation");
    expect(result.success).toBe(true);
    const summary = await getCreditSummary(userId);
    // 50 monthly + 20 welcome - 10 spent.
    expect(summary.balance).toBe(60);
    expect(summary.monthlyBalance).toBe(40);
    const row = await creditsRow();
    expect(row.balance).toBe(20);
    expect(row.monthlyBalance).toBe(40);
  });
});
