import { db } from "@/lib/db";
import {
  classMembers,
  classes,
  schools,
  signInLogs,
  userSessions,
  users,
} from "@/lib/db/schema";
import {
  and,
  asc,
  desc,
  eq,
  ilike,
  inArray,
  isNull,
  ne,
  notInArray,
  or,
  sql,
  type SQL,
} from "drizzle-orm";
import { getAdminEmails, isAdminEmail } from "@/lib/admin";
import { isSpecialAccessEmail } from "@/lib/special-access";
import type { UserRole } from "@/lib/roles";
import { isStaffRole } from "@/lib/roles";
import { refreshMonthlyGrant } from "@/lib/db/credits";
import { getViewerClasses } from "@/lib/db/classes";
import { getClassSchoolId } from "@/lib/db/scope";

/** A timestamp that may arrive as a Date (postgres-js) or an ISO string. */
function toIso(value: Date | string | null): string | null {
  if (value === null) return null;
  return value instanceof Date ? value.toISOString() : new Date(value).toISOString();
}

/**
 * Who the caller is, as every staff-facing check starts from it. The role is
 * resolved from the database on every request — never from the session cookie
 * — so a role change or a ban takes effect at once, and `ADMIN_EMAIL` users
 * are super-admins whatever their row says (there is always a way in).
 */
export interface StaffContext {
  userId: string;
  role: UserRole;
  schoolId: string | null;
  schoolName: string | null;
  email: string | null;
}

export async function getStaffContext(userId: string): Promise<StaffContext> {
  const [row] = await db
    .select({
      role: users.role,
      schoolId: users.schoolId,
      schoolName: schools.name,
      email: users.email,
    })
    .from(users)
    .leftJoin(schools, eq(users.schoolId, schools.id))
    .where(eq(users.id, userId))
    .limit(1);

  const role: UserRole =
    isAdminEmail(row?.email) || row?.role === "super-admin"
      ? "super-admin"
      : isStaffRole(row?.role)
        ? (row!.role as UserRole)
        : "student";

  return {
    userId,
    role,
    schoolId: row?.schoolId ?? null,
    schoolName: row?.schoolName ?? null,
    email: row?.email ?? null,
  };
}

/** Just the role, for guards that need nothing else. */
export async function getUserRole(userId: string): Promise<UserRole> {
  return (await getStaffContext(userId)).role;
}

/**
 * Sign-in provisioning: ADMIN_EMAIL users are written through as super-admins
 * (a no-write UPDATE when the row already agrees), and a user with no school
 * joins the school that lists their email domain. Runs on every sign-in,
 * coalesced per user, and never fails the sign-in: callers catch.
 */
const inflightProvisioning = new Map<string, Promise<void>>();

export function provisionUser(userId: string, email?: string | null): Promise<void> {
  const key = `${userId}:${email ?? ""}`;
  const existing = inflightProvisioning.get(key);
  if (existing) return existing;

  const promise = (async () => {
    if (email && isAdminEmail(email)) {
      await db
        .update(users)
        .set({ role: "super-admin" })
        .where(and(eq(users.id, userId), ne(users.role, "super-admin")));
    }
    await ensureUserSchool(userId, email);
  })()
    .catch((error) => {
      console.error("Sign-in provisioning error:", error);
    })
    .finally(() => {
      inflightProvisioning.delete(key);
    });

  inflightProvisioning.set(key, promise);
  return promise;
}


/**
 * Places a user with no school in the school listing their email domain. A
 * removal by an admin ("schoolManuallyRemoved") is respected: only a school
 * assigned by an admin, or a fresh domain match, assigns or re-assigns.
 */
export async function ensureUserSchool(
  userId: string,
  email?: string | null
): Promise<boolean> {
  if (!email) return false;
  const at = email.lastIndexOf("@");
  if (at <= 0) return false;
  const domain = email.slice(at + 1).toLowerCase();
  if (!domain) return false;

  const [school] = await db
    .select({ id: schools.id })
    .from(schools)
    .where(sql`${domain} = ANY(${schools.domains})`)
    .limit(1);
  if (!school) return false;

  const assigned = await db
    .update(users)
    .set({ schoolId: school.id, schoolManuallyRemoved: false })
    .where(
      and(
        eq(users.id, userId),
        isNull(users.schoolId),
        eq(users.schoolManuallyRemoved, false)
      )
    )
    .returning({ id: users.id });

  if (assigned.length > 0) {
    // The school's grant (if any) reaches the new member on their next visit.
    await refreshMonthlyGrant(userId).catch((error) => {
      console.error("Monthly grant refresh error:", error);
    });
    return true;
  }
  return false;
}

/**
 * Puts the user in a school, or takes them out with `null`. Taking a user out
 * sets `schoolManuallyRemoved` so the domain rule cannot put them back; the
 * flag is cleared by any assignment. Their class memberships go with the
 * school.
 */
export async function assignUserSchool(
  userId: string,
  schoolId: string | null
): Promise<boolean> {
  const [current] = await db
    .select({ schoolId: users.schoolId })
    .from(users)
    .where(eq(users.id, userId))
    .limit(1);
  if (!current) return false;
  if ((current.schoolId ?? null) === schoolId) {
    // Re-assigning the school they are already in changes nothing — and must
    // not wipe their class memberships.
    return true;
  }

  const updated = await db
    .update(users)
    .set({
      schoolId,
      // Only mark the removal when there is a school to be removed from; an
      // assignment always clears the flag.
      schoolManuallyRemoved: schoolId === null,
    })
    .where(eq(users.id, userId))
    .returning({ id: users.id });

  if (updated.length === 0) return false;

  // Memberships only exist within a school, so a school change clears them.
  await db.delete(classMembers).where(eq(classMembers.studentId, userId));

  if (schoolId !== null) {
    // The school's grant (if any) reaches the new member on their next visit.
    await refreshMonthlyGrant(userId).catch((error) => {
      console.error("Monthly grant refresh error:", error);
    });
  }
  return true;
}

export async function setUserRole(userId: string, role: UserRole): Promise<boolean> {
  const updated = await db
    .update(users)
    .set({ role })
    .where(eq(users.id, userId))
    .returning({ id: users.id });
  return updated.length > 0;
}

/** Ends every session of the user: the next request signs them out. */
export async function endUserSessions(userId: string): Promise<void> {
  await db.delete(userSessions).where(eq(userSessions.userId, userId));
}

/**
 * Bans or unbans a user. Banning also ends their sessions, so the ban takes
 * hold at once; the sign-in callback then refuses them (src/lib/auth.ts).
 */
export async function setUserBanned(userId: string, banned: boolean): Promise<boolean> {
  const updated = await db
    .update(users)
    .set({ banned })
    .where(eq(users.id, userId))
    .returning({ id: users.id });
  if (updated.length === 0) return false;
  if (banned) await endUserSessions(userId);
  return true;
}

/** Whether the user is banned. A missing row is not a ban. */
export async function isUserBanned(userId: string): Promise<boolean> {
  const [row] = await db
    .select({ banned: users.banned })
    .from(users)
    .where(eq(users.id, userId))
    .limit(1);
  return row?.banned ?? false;
}

// ── Permission predicates ─────────────────────────────────────────────────────
//
// Every staff-facing API re-checks its caller against these before touching
// data. They live in src/lib/db/scope.ts (so the class module can use them
// without importing this one); re-exported here for one-stop imports.
export {
  canAccessClass,
  canAccessStudent,
  canEditClass,
  canManageClass,
  canManageUser,
  canViewSession,
  getClassSchoolId,
  sessionScope,
} from "@/lib/db/scope";

// ── The Users tab ─────────────────────────────────────────────────────────────

export interface ManagedUser {
  id: string;
  name: string | null;
  email: string | null;
  image: string | null;
  role: UserRole;
  schoolId: string | null;
  schoolName: string | null;
  banned: boolean;
  classes: { id: string; name: string }[];
  taughtClasses: { id: string; name: string }[];
  lastSeenAt: string | null;
  createdAt: string;
}

/**
 * The users the Users tab lists. A super-admin sees everyone (optionally one
 * school, or those in no school); an admin sees their school and the users in
 * no school, who they can place — minus every super-admin row, who are out of
 * an admin's hands whatever school they belong to. Class filters check the
 * class is in the viewer's scope first.
 */
export async function listManagedUsers(
  viewer: StaffContext,
  filters: {
    schoolId?: string | null;
    classId?: string;
    role?: UserRole;
    q?: string;
  } = {}
): Promise<ManagedUser[]> {
  const conditions: SQL[] = [];

  if (viewer.role === "super-admin") {
    if (filters.schoolId === "none") {
      conditions.push(isNull(users.schoolId));
    } else if (filters.schoolId) {
      conditions.push(eq(users.schoolId, filters.schoolId));
    }
  } else if (viewer.role === "admin") {
    if (!viewer.schoolId) return [];
    conditions.push(or(eq(users.schoolId, viewer.schoolId), isNull(users.schoolId))!);
  } else {
    // Teachers have no Users tab; nothing to list.
    return [];
  }

  // Super-admins are invisible below the super-admin level. The role column
  // alone is not enough: ADMIN_EMAIL users are super-admins at read time
  // (getStaffContext) whatever their row says, so their emails hide too.
  if (viewer.role !== "super-admin") {
    conditions.push(ne(users.role, "super-admin"));
    const adminEmails = getAdminEmails();
    if (adminEmails.length > 0) {
      conditions.push(notInArray(users.email, adminEmails));
    }
  }

  if (filters.role) conditions.push(eq(users.role, filters.role));
  if (filters.q?.trim()) {
    const term = `%${filters.q.trim()}%`;
    conditions.push(or(ilike(users.name, term), ilike(users.email, term))!);
  }
  if (filters.classId) {
    const classSchoolId = await getClassSchoolId(filters.classId);
    const inScope =
      viewer.role === "super-admin" ||
      (!!classSchoolId && classSchoolId === viewer.schoolId);
    if (!inScope) return [];
    conditions.push(sql`EXISTS (
      SELECT 1 FROM "class_members" cm WHERE cm."classId" = ${filters.classId}
        AND cm."studentId" = ${users.id}
    )`);
  }

  const rows = await db
    .select({
      id: users.id,
      name: users.name,
      email: users.email,
      image: users.image,
      role: users.role,
      schoolId: users.schoolId,
      schoolName: schools.name,
      banned: users.banned,
      createdAt: users.createdAt,
    })
    .from(users)
    .leftJoin(schools, eq(schools.id, users.schoolId))
    .where(and(...conditions))
    .orderBy(desc(users.createdAt))
    .limit(500);

  const ids = rows.map((row) => row.id);
  if (ids.length === 0) return [];

  const memberships = await db
    .select({ studentId: classMembers.studentId, id: classes.id, name: classes.name })
    .from(classMembers)
    .innerJoin(classes, eq(classes.id, classMembers.classId))
    .where(inArray(classMembers.studentId, ids))
    .orderBy(asc(classMembers.joinedAt));
  const taught = await db
    .select({ teacherId: classes.teacherId, id: classes.id, name: classes.name })
    .from(classes)
    .where(inArray(classes.teacherId, ids))
    .orderBy(asc(classes.createdAt));
  const lastSeen = await db
    .select({
      userId: signInLogs.userId,
      last: sql<Date>`MAX(${signInLogs.createdAt})`,
    })
    .from(signInLogs)
    .where(inArray(signInLogs.userId, ids))
    .groupBy(signInLogs.userId);

  const membershipsByUser = new Map<string, { id: string; name: string }[]>();
  for (const row of memberships) {
    const list = membershipsByUser.get(row.studentId) ?? [];
    list.push({ id: row.id, name: row.name });
    membershipsByUser.set(row.studentId, list);
  }
  const taughtByUser = new Map<string, { id: string; name: string }[]>();
  for (const row of taught) {
    if (row.teacherId === null) continue;
    const list = taughtByUser.get(row.teacherId) ?? [];
    list.push({ id: row.id, name: row.name });
    taughtByUser.set(row.teacherId, list);
  }
  const lastSeenByUser = new Map(lastSeen.map((row) => [row.userId, row.last]));

  return rows.map((row) => ({
    id: row.id,
    name: row.name,
    email: row.email,
    image: row.image,
    role: (isStaffRole(row.role) ? row.role : "student") as UserRole,
    schoolId: row.schoolId,
    schoolName: row.schoolName,
    banned: row.banned,
    classes: membershipsByUser.get(row.id) ?? [],
    taughtClasses: taughtByUser.get(row.id) ?? [],
    lastSeenAt: toIso(lastSeenByUser.get(row.id) ?? null),
    createdAt: row.createdAt.toISOString(),
  }));
}

// ── The practice report's users ───────────────────────────────────────────────

/** A user in the practice report's scope, for the browser's class and audience filters. */
export interface ScopedPracticeUser {
  id: string;
  name: string | null;
  email: string | null;
  role: string;
  schoolId: string | null;
  classes: { id: string; name: string }[];
}

/**
 * Every student and teacher the viewer may see in the Usage and Practice tabs,
 * with their class memberships. The class filter is applied in the browser, so
 * the rows carry their memberships.
 */
export async function listScopedPracticeUsers(
  viewer: StaffContext
): Promise<ScopedPracticeUser[]> {
  const conditions: SQL[] = [inArray(users.role, ["student", "teacher"]), eq(users.banned, false)];
  if (viewer.role === "admin") {
    if (!viewer.schoolId) return [];
    conditions.push(eq(users.schoolId, viewer.schoolId));
  } else if (viewer.role === "teacher") {
    conditions.push(sql`EXISTS (
      SELECT 1 FROM "class_members" cm
      JOIN "classes" c ON c."id" = cm."classId"
      WHERE cm."studentId" = ${users.id} AND c."teacherId" = ${viewer.userId}
    )`);
  }

  const rows = await db
    .select({
      id: users.id,
      name: users.name,
      email: users.email,
      role: users.role,
      schoolId: users.schoolId,
      classId: classMembers.classId,
      className: classes.name,
    })
    .from(users)
    .leftJoin(classMembers, eq(classMembers.studentId, users.id))
    .leftJoin(classes, eq(classes.id, classMembers.classId))
    .where(and(...conditions));

  const byUser = new Map<string, ScopedPracticeUser>();
  for (const row of rows) {
    let user = byUser.get(row.id);
    if (!user) {
      user = {
        id: row.id,
        name: row.name,
        email: row.email,
        // ADMIN_EMAIL users are super-admins whatever their row says, as
        // everywhere else the role is resolved.
        role: isAdminEmail(row.email) ? "super-admin" : row.role,
        schoolId: row.schoolId,
        classes: [],
      };
      byUser.set(row.id, user);
    }
    if (row.classId && !user.classes.some((c) => c.id === row.classId)) {
      user.classes.push({ id: row.classId, name: row.className ?? "" });
    }
  }
  return [...byUser.values()];
}

// ── What the layout hands the header ──────────────────────────────────────────
export interface ViewerSummary {
  role: UserRole;
  schoolId: string | null;
  schoolName: string | null;
  /** The classes shown in the avatar menu: taught ones, or a student's own. */
  classes: { id: string; name: string; form: string | null }[];
  /** The user receives a monthly grant (school or SPECIAL_ACCESS_EMAILS). */
  subscriber: boolean;
}

/**
 * The signed-in user's role and memberships, read from the database for the
 * root layout. One small query plus the class list: no client fetch, and a
 * role change shows on the next page load.
 */
export async function getViewerSummary(userId: string): Promise<ViewerSummary | null> {
  const [row] = await db
    .select({
      role: users.role,
      schoolId: users.schoolId,
      schoolName: schools.name,
      schoolCredits: schools.monthlyCredits,
      email: users.email,
    })
    .from(users)
    .leftJoin(schools, eq(schools.id, users.schoolId))
    .where(eq(users.id, userId))
    .limit(1);
  if (!row) return null;

  const role: UserRole = isAdminEmail(row.email)
    ? "super-admin"
    : isStaffRole(row.role)
      ? (row.role as UserRole)
      : "student";

  const schoolCredits = row.schoolCredits ?? 0;
  const subscriber =
    schoolCredits > 0 || isSpecialAccessEmail(row.email);

  return {
    role,
    schoolId: row.schoolId,
    schoolName: row.schoolName,
    classes: await getViewerClasses(userId, role),
    subscriber,
  };
}
