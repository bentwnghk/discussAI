import { db } from "@/lib/db";
import { classes, schools, users } from "@/lib/db/schema";
import { count, eq, sql } from "drizzle-orm";

export interface SchoolInfo {
  id: string;
  name: string;
  domains: string[];
  monthlyCredits: number;
  userCount: number;
  classCount: number;
  createdAt: string;
}

/**
 * Normalises an email-domain entry: lower-case, no leading "@", and it has to
 * look like a hostname (letters, digits, hyphens and dots, no dots at either
 * end). Returns null for anything else, so a typo cannot silently match mailboxes.
 */
export function normalizeDomain(raw: string): string | null {
  const domain = raw.trim().toLowerCase().replace(/^@+/, "");
  if (!domain || domain.length > 253) return null;
  if (!/^[a-z0-9.-]+$/.test(domain)) return null;
  if (domain.startsWith(".") || domain.endsWith(".")) return null;
  if (!domain.includes(".")) return null;
  if (domain.includes("..")) return null;
  return domain;
}

export function normalizeDomains(entries: string[]): {
  domains: string[];
  invalid: string[];
} {
  const domains: string[] = [];
  const invalid: string[] = [];
  for (const entry of entries) {
    const domain = normalizeDomain(entry);
    if (!domain) {
      if (entry.trim()) invalid.push(entry.trim());
      continue;
    }
    if (!domains.includes(domain)) domains.push(domain);
  }
  return { domains, invalid };
}

/** All schools with how many users and classes each has. */
export async function listSchools(): Promise<SchoolInfo[]> {
  const rows = await db
    .select({
      id: schools.id,
      name: schools.name,
      domains: schools.domains,
      monthlyCredits: schools.monthlyCredits,
      createdAt: schools.createdAt,
      userCount: count(users.id),
    })
    .from(schools)
    .leftJoin(users, eq(users.schoolId, schools.id))
    .groupBy(schools.id)
    .orderBy(schools.createdAt);

  const classCounts = await db
    .select({ schoolId: classes.schoolId, classCount: count(classes.id) })
    .from(classes)
    .groupBy(classes.schoolId);
  const classCountBySchool = new Map(
    classCounts.map((row) => [row.schoolId, Number(row.classCount)])
  );

  return rows.map((row) => ({
    id: row.id,
    name: row.name,
    domains: row.domains ?? [],
    monthlyCredits: row.monthlyCredits,
    userCount: Number(row.userCount),
    classCount: classCountBySchool.get(row.id) ?? 0,
    createdAt: row.createdAt.toISOString(),
  }));
}

export async function getSchool(schoolId: string): Promise<SchoolInfo | null> {
  const [row] = await db
    .select()
    .from(schools)
    .where(eq(schools.id, schoolId))
    .limit(1);
  if (!row) return null;
  return {
    id: row.id,
    name: row.name,
    domains: row.domains ?? [],
    monthlyCredits: row.monthlyCredits,
    userCount: 0,
    classCount: 0,
    createdAt: row.createdAt.toISOString(),
  };
}

/**
 * Whether any other school already lists one of `domains`. A domain belongs to
 * exactly one school: two schools claiming it would both auto-assign its users.
 */
export async function findDomainClash(
  domains: string[],
  excludeSchoolId?: string
): Promise<string | null> {
  if (domains.length === 0) return null;
  const rows = await db
    .select({ id: schools.id, name: schools.name, domains: schools.domains })
    .from(schools);
  for (const row of rows) {
    if (row.id === excludeSchoolId) continue;
    for (const domain of row.domains ?? []) {
      if (domains.includes(domain)) return `${row.name} (${domain})`;
    }
  }
  return null;
}

export async function createSchool(input: {
  name: string;
  domains: string[];
  monthlyCredits: number;
}): Promise<string> {
  const [row] = await db
    .insert(schools)
    .values({
      name: input.name,
      domains: input.domains,
      monthlyCredits: input.monthlyCredits,
    })
    .returning({ id: schools.id });
  return row.id;
}

export async function updateSchool(
  schoolId: string,
  input: { name?: string; domains?: string[]; monthlyCredits?: number }
): Promise<boolean> {
  const updated = await db
    .update(schools)
    .set({
      ...(input.name !== undefined ? { name: input.name } : {}),
      ...(input.domains !== undefined ? { domains: input.domains } : {}),
      ...(input.monthlyCredits !== undefined
        ? { monthlyCredits: input.monthlyCredits }
        : {}),
      updatedAt: new Date(),
    })
    .where(eq(schools.id, schoolId))
    .returning({ id: schools.id });
  return updated.length > 0;
}

/**
 * Deletes a school. Its classes and memberships go with it (the foreign keys
 * cascade); its users stay, but leave the school and keep their accounts.
 */
export async function deleteSchool(schoolId: string): Promise<boolean> {
  const deleted = await db
    .delete(schools)
    .where(eq(schools.id, schoolId))
    .returning({ id: schools.id });
  return deleted.length > 0;
}

/** The school listing `domain`, if any. */
export async function findSchoolForDomain(domain: string) {
  const [row] = await db
    .select({ id: schools.id, name: schools.name })
    .from(schools)
    .where(sql`${domain} = ANY(${schools.domains})`)
    .limit(1);
  return row ?? null;
}
