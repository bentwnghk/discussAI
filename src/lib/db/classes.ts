import { db } from "@/lib/db";
import { classMembers, classes, schools, users } from "@/lib/db/schema";
import {
  and,
  asc,
  desc,
  eq,
  ilike,
  inArray,
  isNull,
  or,
  sql,
  type SQL,
} from "drizzle-orm";
import { customAlphabet } from "nanoid";
import type { StaffContext } from "@/lib/db/staff";
import { canEditClass, getClassSchoolId } from "@/lib/db/scope";
import { normalizeDomain } from "@/lib/db/schools";
import { refreshMonthlyGrant } from "@/lib/db/credits";

export interface ClassInfo {
  id: string;
  schoolId: string;
  schoolName: string;
  name: string;
  form: string | null;
  teacherId: string | null;
  teacherName: string | null;
  studentCount: number;
  joinCode: string;
  createdAt: string;
}

export interface ClassMemberInfo {
  studentId: string;
  name: string | null;
  email: string | null;
  image: string | null;
  joinedAt: string;
}

export interface JoinableClassInfo {
  id: string;
  name: string;
  form: string | null;
  schoolName: string;
  teacherName: string | null;
}

// The session access code's alphabet (no I, O, 0 or 1), a digit longer: a join
// link is typed or pasted by students, so it stays unambiguous.
const JOIN_CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789";
const generateCode = customAlphabet(JOIN_CODE_ALPHABET, 8);

export async function generateUniqueJoinCode(): Promise<string> {
  for (let i = 0; i < 10; i++) {
    const code = generateCode();
    const existing = await db
      .select({ id: classes.id })
      .from(classes)
      .where(eq(classes.joinCode, code))
      .limit(1);
    if (existing.length === 0) return code;
  }
  throw new Error("Failed to generate a unique join code");
}

const studentCountSql = sql<number>`(
  SELECT COUNT(*) FROM "class_members" cm WHERE cm."classId" = ${classes.id}
)`;

const classSelect = {
  id: classes.id,
  schoolId: classes.schoolId,
  schoolName: schools.name,
  name: classes.name,
  form: classes.form,
  teacherId: classes.teacherId,
  teacherName: users.name,
  joinCode: classes.joinCode,
  studentCount: studentCountSql,
  createdAt: classes.createdAt,
};

type ClassRow = {
  id: string;
  schoolId: string;
  schoolName: string | null;
  name: string;
  form: string | null;
  teacherId: string | null;
  teacherName: string | null;
  joinCode: string;
  studentCount: number;
  createdAt: Date;
};

function mapClassRow(row: ClassRow): ClassInfo {
  return {
    id: row.id,
    schoolId: row.schoolId,
    schoolName: row.schoolName ?? "",
    name: row.name,
    form: row.form,
    teacherId: row.teacherId,
    teacherName: row.teacherName,
    studentCount: Number(row.studentCount),
    joinCode: row.joinCode,
    createdAt: row.createdAt.toISOString(),
  };
}

/**
 * The classes the viewer may see: a super-admin every school's, an admin their
 * school's, a teacher their own. `schoolId` narrows a super-admin's list.
 */
export async function listClasses(
  viewer: StaffContext,
  schoolId?: string | null
): Promise<ClassInfo[]> {
  const conditions: SQL[] = [];
  if (viewer.role === "super-admin") {
    if (schoolId) conditions.push(eq(classes.schoolId, schoolId));
  } else if (viewer.role === "admin") {
    if (!viewer.schoolId) return [];
    conditions.push(eq(classes.schoolId, viewer.schoolId));
  } else {
    conditions.push(eq(classes.teacherId, viewer.userId));
  }

  const rows = await db
    .select(classSelect)
    .from(classes)
    .innerJoin(schools, eq(schools.id, classes.schoolId))
    .leftJoin(users, eq(users.id, classes.teacherId))
    .where(conditions.length > 0 ? and(...conditions) : undefined)
    .orderBy(desc(classes.createdAt));

  return rows.map(mapClassRow);
}

export async function getClass(
  viewer: StaffContext,
  classId: string
): Promise<ClassInfo | null> {
  const rows = await db
    .select(classSelect)
    .from(classes)
    .innerJoin(schools, eq(schools.id, classes.schoolId))
    .leftJoin(users, eq(users.id, classes.teacherId))
    .where(eq(classes.id, classId))
    .limit(1);
  return rows.length > 0 ? mapClassRow(rows[0]) : null;
}

export interface CreateClassInput {
  name: string;
  form?: string | null;
  teacherId?: string | null;
  schoolId?: string | null;
}

/**
 * Creates a class. The school comes from the caller (an admin's or teacher's
 * own school) unless a super-admin names one or a teacher is given, whose
 * school is used. A teacher always owns the class they create.
 */
export async function createClass(
  viewer: StaffContext,
  input: CreateClassInput
): Promise<{ classId: string } | { error: string }> {
  let schoolId: string | null = null;
  let teacherId: string | null = null;

  if (viewer.role === "teacher") {
    // Teachers create for their own school and own what they create.
    schoolId = viewer.schoolId;
    teacherId = viewer.userId;
    if (!schoolId) {
      return {
        error:
          "You are not in a school yet. Ask your school admin to add you before creating a class.",
      };
    }
  } else if (viewer.role === "admin") {
    schoolId = viewer.schoolId;
    teacherId = input.teacherId ?? null;
    if (!schoolId) return { error: "You are not in a school yet." };
  } else {
    schoolId = input.schoolId ?? null;
    teacherId = input.teacherId ?? null;
    if (!schoolId && teacherId) {
      const [teacher] = await db
        .select({ schoolId: users.schoolId })
        .from(users)
        .where(eq(users.id, teacherId))
        .limit(1);
      schoolId = teacher?.schoolId ?? null;
    }
    if (!schoolId) return { error: "A class needs a school." };
  }

  if (teacherId) {
    // The class's teacher must belong to the class's school.
    const [teacher] = await db
      .select({ schoolId: users.schoolId, role: users.role })
      .from(users)
      .where(eq(users.id, teacherId))
      .limit(1);
    if (!teacher || teacher.schoolId !== schoolId || teacher.role !== "teacher") {
      return { error: "The class teacher must be a teacher of this school." };
    }
  }

  const joinCode = await generateUniqueJoinCode();
  const [row] = await db
    .insert(classes)
    .values({
      schoolId,
      name: input.name,
      form: input.form?.trim() || null,
      teacherId,
      joinCode,
    })
    .returning({ id: classes.id });

  return { classId: row.id };
}

export interface UpdateClassInput {
  name?: string;
  form?: string | null;
  teacherId?: string | null;
}

/** Updates a class. Teachers can edit their own class but never its teacher. */
export async function updateClass(
  viewer: StaffContext,
  classId: string,
  input: UpdateClassInput
): Promise<{ ok: true } | { error: string }> {
  if (!(await canEditClass(viewer, classId))) {
    return { error: "You can only edit your own classes." };
  }

  const patch: Record<string, unknown> = {};
  if (input.name !== undefined) patch.name = input.name;
  if (input.form !== undefined) patch.form = input.form?.trim() || null;

  if (input.teacherId !== undefined && viewer.role !== "teacher") {
    if (input.teacherId === null) {
      patch.teacherId = null;
    } else {
      const schoolId = await getClassSchoolId(classId);
      const [teacher] = await db
        .select({ schoolId: users.schoolId, role: users.role })
        .from(users)
        .where(eq(users.id, input.teacherId))
        .limit(1);
      if (!teacher || !schoolId || teacher.schoolId !== schoolId || teacher.role !== "teacher") {
        return { error: "The class teacher must be a teacher of this school." };
      }
      patch.teacherId = input.teacherId;
    }
  }

  const updated = await db
    .update(classes)
    .set(patch)
    .where(eq(classes.id, classId))
    .returning({ id: classes.id });
  if (updated.length === 0) return { error: "Class not found." };
  return { ok: true };
}

/** Deletes a class. Teachers cannot: they can remove the members instead. */
export async function deleteClass(
  viewer: StaffContext,
  classId: string
): Promise<boolean> {
  if (viewer.role !== "super-admin" && viewer.role !== "admin") return false;
  const schoolId = await getClassSchoolId(classId);
  if (!schoolId) return false;
  if (viewer.role === "admin" && schoolId !== viewer.schoolId) return false;

  const deleted = await db
    .delete(classes)
    .where(eq(classes.id, classId))
    .returning({ id: classes.id });
  return deleted.length > 0;
}

/** A class's students, newest first. Banned students are left out. */
export async function listMembers(classId: string): Promise<ClassMemberInfo[]> {
  const rows = await db
    .select({
      studentId: classMembers.studentId,
      name: users.name,
      email: users.email,
      image: users.image,
      joinedAt: classMembers.joinedAt,
    })
    .from(classMembers)
    .innerJoin(users, eq(users.id, classMembers.studentId))
    .where(and(eq(classMembers.classId, classId), eq(users.banned, false)))
    .orderBy(sql`${classMembers.joinedAt} DESC`);

  return rows.map((row) => ({
    studentId: row.studentId,
    name: row.name,
    email: row.email,
    image: row.image,
    joinedAt: row.joinedAt.toISOString(),
  }));
}

/**
 * Adds students to a class. Every id has to be a current, unbanned student of
 * the class's school — a class never reaches outside its school.
 */
export async function addMembers(
  viewer: StaffContext,
  classId: string,
  studentIds: string[]
): Promise<{ added: number } | { error: string }> {
  if (studentIds.length === 0) return { added: 0 };
  if (!(await canEditClass(viewer, classId))) {
    return { error: "You can only manage members of your own classes." };
  }

  const schoolId = await getClassSchoolId(classId);
  if (!schoolId) return { error: "Class not found." };

  const candidates = await db
    .select({ id: users.id, schoolId: users.schoolId, role: users.role, banned: users.banned })
    .from(users)
    .where(inArray(users.id, studentIds));

  for (const id of studentIds) {
    const candidate = candidates.find((c) => c.id === id);
    if (!candidate || candidate.role !== "student" || candidate.banned) {
      return { error: "Only current students can join a class." };
    }
    if (candidate.schoolId !== schoolId) {
      return { error: "Students can only join classes of their own school." };
    }
  }

  await db
    .insert(classMembers)
    .values(studentIds.map((studentId) => ({ classId, studentId })))
    .onConflictDoNothing();

  return { added: studentIds.length };
}

export async function removeMember(
  viewer: StaffContext,
  classId: string,
  studentId: string
): Promise<boolean> {
  if (!(await canEditClass(viewer, classId))) return false;
  const removed = await db
    .delete(classMembers)
    .where(
      and(eq(classMembers.classId, classId), eq(classMembers.studentId, studentId))
    )
    .returning({ studentId: classMembers.studentId });
  return removed.length > 0;
}

/**
 * Students who could join the class: of the class's school, not in it yet.
 * Membership in another class does not disqualify — students may be in several.
 */
export async function listAvailableStudents(
  viewer: StaffContext,
  classId: string,
  search?: string
): Promise<Array<{ id: string; name: string | null; email: string | null }>> {
  if (!(await canEditClass(viewer, classId))) return [];
  const schoolId = await getClassSchoolId(classId);
  if (!schoolId) return [];

  const conditions = [
    eq(users.role, "student"),
    eq(users.banned, false),
    eq(users.schoolId, schoolId),
    sql`NOT EXISTS (
      SELECT 1 FROM "class_members" cm WHERE cm."classId" = ${classId} AND cm."studentId" = ${users.id}
    )`,
  ];
  if (search?.trim()) {
    const term = `%${search.trim()}%`;
    conditions.push(or(ilike(users.name, term), ilike(users.email, term))!);
  }

  return db
    .select({ id: users.id, name: users.name, email: users.email })
    .from(users)
    .where(and(...conditions))
    .orderBy(asc(users.name), asc(users.email))
    .limit(50);
}

/** A new code for the class; the old link stops working. */
export async function resetJoinCode(
  viewer: StaffContext,
  classId: string
): Promise<{ joinCode: string } | { error: string }> {
  if (!(await canEditClass(viewer, classId))) {
    return { error: "You can only manage your own classes." };
  }
  const joinCode = await generateUniqueJoinCode();
  const updated = await db
    .update(classes)
    .set({ joinCode })
    .where(eq(classes.id, classId))
    .returning({ joinCode: classes.joinCode });
  if (updated.length === 0) return { error: "Class not found." };
  return { joinCode: updated[0].joinCode };
}

/** What the /join/[code] page shows before anyone joins. */
export async function getClassByJoinCode(
  code: string
): Promise<
  | (JoinableClassInfo & { schoolId: string; schoolDomains: string[] })
  | null
> {
  const normalized = code.trim().toUpperCase();
  if (!normalized) return null;
  const [row] = await db
    .select({
      id: classes.id,
      name: classes.name,
      form: classes.form,
      schoolId: classes.schoolId,
      schoolName: schools.name,
      schoolDomains: schools.domains,
      teacherName: users.name,
    })
    .from(classes)
    .innerJoin(schools, eq(schools.id, classes.schoolId))
    .leftJoin(users, eq(users.id, classes.teacherId))
    .where(eq(classes.joinCode, normalized))
    .limit(1);
  if (!row) return null;
  return { ...row, schoolDomains: row.schoolDomains ?? [] };
}

export type JoinOutcome =
  | { status: "joined"; classId: string; className: string; schoolName: string }
  | { status: "rejected"; reason: string };

/**
 * Joins a class through its join code. Only students on a domain the class's
 * school lists can join: they are placed in the school if they have none, and
 * a member of another school, a removed student, or a staff member is turned
 * away. A leaked link therefore cannot hand the school's credits to strangers.
 */
export async function joinClassByCode(
  userId: string,
  code: string
): Promise<JoinOutcome> {
  const classInfo = await getClassByJoinCode(code);
  if (!classInfo) {
    return { status: "rejected", reason: "We couldn't find a class for that code." };
  }

  const [user] = await db
    .select({
      role: users.role,
      banned: users.banned,
      schoolId: users.schoolId,
      schoolManuallyRemoved: users.schoolManuallyRemoved,
      email: users.email,
    })
    .from(users)
    .where(eq(users.id, userId))
    .limit(1);
  if (!user) {
    return { status: "rejected", reason: "Your account could not be found." };
  }
  if (user.role !== "student") {
    return {
      status: "rejected",
      reason:
        "Only students join classes. Teachers are added to a class by their admin.",
    };
  }

  const classId = classInfo.id;
  const [existing] = await db
    .select({ studentId: classMembers.studentId })
    .from(classMembers)
    .where(and(eq(classMembers.classId, classId), eq(classMembers.studentId, userId)))
    .limit(1);
  if (existing) {
    return {
      status: "joined",
      classId,
      className: classInfo.name,
      schoolName: classInfo.schoolName,
    };
  }

  if (user.schoolId && user.schoolId !== classInfo.schoolId) {
    return {
      status: "rejected",
      reason: "You already belong to another school, so you cannot join this class.",
    };
  }

  if (!user.schoolId) {
    if (user.schoolManuallyRemoved) {
      return {
        status: "rejected",
        reason:
          "Ask your teacher or school admin to add you: your school assignment is managed for you.",
      };
    }
    // The link only works for the school's own accounts: the email's domain
    // has to be one the school lists.
    const at = user.email ? user.email.lastIndexOf("@") : -1;
    const domain = at > 0 ? normalizeDomain(user.email!.slice(at + 1)) : null;
    if (!domain || !classInfo.schoolDomains?.includes(domain)) {
      return {
        status: "rejected",
        reason: `This class is for ${classInfo.schoolName} accounts. Ask your teacher to add you.`,
      };
    }
  }

  await db
    .insert(classMembers)
    .values({ classId, studentId: userId })
    .onConflictDoNothing();

  // A first-time join also places the student in the school, which brings the
  // school's credit grant with it.
  if (!user.schoolId) {
    const updated = await db
      .update(users)
      .set({ schoolId: classInfo.schoolId, schoolManuallyRemoved: false })
      .where(and(eq(users.id, userId), isNull(users.schoolId)))
      .returning({ id: users.id });
    if (updated.length > 0) {
      await refreshMonthlyGrant(userId).catch(() => {});
    }
  }

  return {
    status: "joined",
    classId,
    className: classInfo.name,
    schoolName: classInfo.schoolName,
  };
}

/**
 * A user's classes for display: the ones they teach, or — for a student — the
 * ones they are in. Powers the avatar menu.
 */
export async function getViewerClasses(
  userId: string,
  role: string
): Promise<Array<{ id: string; name: string; form: string | null }>> {
  if (role === "teacher" || role === "admin" || role === "super-admin") {
    const taught = await db
      .select({ id: classes.id, name: classes.name, form: classes.form })
      .from(classes)
      .where(eq(classes.teacherId, userId))
      .orderBy(asc(classes.createdAt))
      .limit(20);
    if (taught.length > 0) return taught;
  }
  if (role === "student") {
    return db
      .select({ id: classes.id, name: classes.name, form: classes.form })
      .from(classMembers)
      .innerJoin(classes, eq(classes.id, classMembers.classId))
      .where(eq(classMembers.studentId, userId))
      .orderBy(asc(classMembers.joinedAt))
      .limit(20);
  }
  return [];
}
