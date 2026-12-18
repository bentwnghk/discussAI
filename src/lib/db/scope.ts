import { db } from "@/lib/db";
import {
  classMembers,
  classes,
  discussionSessions,
  users,
} from "@/lib/db/schema";
import { and, eq, sql, type SQL } from "drizzle-orm";
import { isAdminEmail } from "@/lib/admin";
import type { StaffContext } from "@/lib/db/staff";

// The permission predicates every staff-facing API checks against, and the
// session-scope condition. They live apart from src/lib/db/staff.ts so the
// class module can use them without importing it (and without a cycle).

export async function getClassSchoolId(classId: string): Promise<string | null> {
  const [row] = await db
    .select({ schoolId: classes.schoolId })
    .from(classes)
    .where(eq(classes.id, classId))
    .limit(1);
  return row?.schoolId ?? null;
}

/** May `actor` change the target's role, school or classes, or ban them? */
export async function canManageUser(
  actor: StaffContext,
  targetId: string
): Promise<boolean> {
  if (actor.role === "super-admin") return true;
  if (actor.role !== "admin") return false;

  const [row] = await db
    .select({ role: users.role, schoolId: users.schoolId, email: users.email })
    .from(users)
    .where(eq(users.id, targetId))
    .limit(1);
  if (!row) return false;
  // ADMIN_EMAIL users are super-admins at read time (getStaffContext) whatever
  // their row says, so an admin's hands are off them like any super-admin's.
  if (isAdminEmail(row.email)) return false;
  // Admins manage their school's teachers and students, never another school
  // and never an admin (that is the super-admin's call).
  if (!actor.schoolId || row.schoolId !== actor.schoolId) return false;
  return row.role === "student" || row.role === "teacher";
}

/** May `actor` edit a class (rename, change the form, manage members)? */
export async function canEditClass(
  actor: StaffContext,
  classId: string
): Promise<boolean> {
  if (actor.role === "super-admin") return true;
  const schoolId = await getClassSchoolId(classId);
  if (!schoolId) return false;
  if (actor.role === "admin") return schoolId === actor.schoolId;
  if (actor.role === "teacher") {
    const [row] = await db
      .select({ teacherId: classes.teacherId })
      .from(classes)
      .where(eq(classes.id, classId))
      .limit(1);
    return row?.teacherId === actor.userId;
  }
  return false;
}

/** May `actor` delete a class? Teachers cannot; only admins and above. */
export async function canManageClass(
  actor: StaffContext,
  classId: string
): Promise<boolean> {
  if (actor.role === "super-admin") return true;
  if (actor.role !== "admin") return false;
  const schoolId = await getClassSchoolId(classId);
  return !!schoolId && schoolId === actor.schoolId;
}

/** May `actor` see a class at all (member lists, the class filter)? */
export async function canAccessClass(
  actor: StaffContext,
  classId: string
): Promise<boolean> {
  return canEditClass(actor, classId);
}

/** May `actor` see the student and their data? */
export async function canAccessStudent(
  actor: StaffContext,
  studentId: string
): Promise<boolean> {
  if (actor.role === "super-admin") return true;
  if (actor.role === "admin") {
    if (!actor.schoolId) return false;
    const [row] = await db
      .select({ schoolId: users.schoolId })
      .from(users)
      .where(eq(users.id, studentId))
      .limit(1);
    return row?.schoolId === actor.schoolId;
  }
  if (actor.role === "teacher") {
    const [row] = await db
      .select({ id: classMembers.classId })
      .from(classMembers)
      .innerJoin(classes, eq(classes.id, classMembers.classId))
      .where(
        and(eq(classMembers.studentId, studentId), eq(classes.teacherId, actor.userId))
      )
      .limit(1);
    return !!row;
  }
  return false;
}

/** May `actor` open one discussion session? */
export async function canViewSession(
  actor: StaffContext,
  sessionId: string
): Promise<boolean> {
  const [row] = await db
    .select({ userId: discussionSessions.userId })
    .from(discussionSessions)
    .where(eq(discussionSessions.id, sessionId))
    .limit(1);
  if (!row) return false;
  return canAccessStudent(actor, row.userId);
}

/**
 * The SQL condition that narrows a session query to what `viewer` may see.
 * The query must join `users` (the admin branch reads the owner's school from
 * it). `undefined` means no condition: a super-admin sees everything.
 */
export function sessionScope(viewer: StaffContext): SQL | undefined {
  if (viewer.role === "super-admin") return undefined;
  if (viewer.role === "admin") {
    return sql`${users.schoolId} = (SELECT "schoolId" FROM "user" WHERE "id" = ${viewer.userId})`;
  }
  // A teacher sees their students' sessions: owners who sit in a class they
  // teach.
  return sql`EXISTS (
    SELECT 1 FROM "class_members" cm
    JOIN "classes" c ON c."id" = cm."classId"
    WHERE cm."studentId" = ${discussionSessions.userId}
      AND c."teacherId" = ${viewer.userId}
  )`;
}
