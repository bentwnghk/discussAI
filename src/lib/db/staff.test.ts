import { randomUUID } from "node:crypto";
import { sql } from "drizzle-orm";
import { beforeAll, beforeEach, describe, expect, test, vi } from "vitest";
import { resetTestDatabase } from "@/test/database";
import * as schema from "@/lib/db/schema";

// The code under test gets a private PostgreSQL instead of the app's connection.
const pg = await vi.hoisted(async () => {
  const { createTestDatabase } = await import("@/test/database");
  return createTestDatabase();
});
vi.mock("@/lib/db", () => ({ db: pg.db }));

import { getStaffContext, listManagedUsers, provisionUser } from "@/lib/db/staff";
import { canManageUser } from "@/lib/db/scope";
import {
  addMembers,
  createClass,
  getClass,
  getViewerClasses,
  joinClassByCode,
  listClasses,
  listMembers,
  removeMember,
} from "@/lib/db/classes";

const EMAILS = {
  super: "boss@example.com",
  admin: "admin@school.edu.hk",
  teacher: "teacher@school.edu.hk",
  student: "student@school.edu.hk",
  outsider: "someone@gmail.com",
};

let superId: string;
let adminId: string;
let teacherId: string;
let studentId: string;
let outsiderId: string;
let schoolId: string;
let otherSchoolId: string;
let classId: string;

type Viewer = Awaited<ReturnType<typeof getStaffContext>>;

async function viewerOf(userId: string): Promise<Viewer> {
  return getStaffContext(userId);
}

beforeAll(async () => {
  await resetTestDatabase(pg.client);
});

beforeEach(async () => {
  await pg.db.delete(schema.users).where(sql`true`);
  await pg.db.delete(schema.schools).where(sql`true`);

  schoolId = randomUUID();
  otherSchoolId = randomUUID();
  await pg.db.insert(schema.schools).values([
    { id: schoolId, name: "St. Mary's College", domains: ["school.edu.hk"] },
    { id: otherSchoolId, name: "Another School", domains: ["other.edu.hk"] },
  ]);

  superId = randomUUID();
  adminId = randomUUID();
  teacherId = randomUUID();
  studentId = randomUUID();
  outsiderId = randomUUID();
  await pg.db.insert(schema.users).values([
    { id: superId, email: EMAILS.super, name: "Boss", role: "super-admin" },
    { id: adminId, email: EMAILS.admin, name: "Admin", role: "admin", schoolId },
    { id: teacherId, email: EMAILS.teacher, name: "Teacher", role: "teacher", schoolId },
    { id: studentId, email: EMAILS.student, name: "Chan Tai Man", role: "student", schoolId },
    { id: outsiderId, email: EMAILS.outsider, name: "Gmail User", role: "student" },
  ]);

  const created = await createClass(await viewerOf(adminId), {
    name: "4A",
    form: "Form 4",
    teacherId,
  });
  if (!("classId" in created)) throw new Error("class setup failed");
  classId = created.classId;
});

describe("roles", () => {
  test("ADMIN_EMAIL is a super-admin whatever the row says", async () => {
    // The row still says student; the env override decides.
    vi.stubEnv("ADMIN_EMAIL", EMAILS.student);
    try {
      const viewer = await getStaffContext(studentId);
      expect(viewer.role).toBe("super-admin");
    } finally {
      vi.unstubAllEnvs();
    }
  });

  test("sign-in provisioning writes ADMIN_EMAIL through to the row", async () => {
    vi.stubEnv("ADMIN_EMAIL", EMAILS.student);
    try {
      await provisionUser(studentId, EMAILS.student);
      const [row] = await pg.db.select().from(schema.users).where(sql`${schema.users.id} = ${studentId}`);
      expect(row.role).toBe("super-admin");
    } finally {
      vi.unstubAllEnvs();
    }
  });
});

describe("listManagedUsers", () => {
  test("an admin does not see super-admin rows, in their school or out of it", async () => {
    const ids = (await listManagedUsers(await viewerOf(adminId))).map((u) => u.id);
    expect(ids).not.toContain(superId);
    // The rest of the admin's scope is untouched: the school's staff and
    // students, plus the users in no school who the admin can place.
    expect(ids).toContain(adminId);
    expect(ids).toContain(teacherId);
    expect(ids).toContain(studentId);
    expect(ids).toContain(outsiderId);
  });

  test("an ADMIN_EMAIL user hides even though their row says teacher", async () => {
    // The read-time override makes this row a super-admin whatever it says.
    vi.stubEnv("ADMIN_EMAIL", EMAILS.teacher);
    try {
      const ids = (await listManagedUsers(await viewerOf(adminId))).map((u) => u.id);
      expect(ids).not.toContain(teacherId);
    } finally {
      vi.unstubAllEnvs();
    }
  });

  test("a super-admin still sees every super-admin row", async () => {
    const users = await listManagedUsers(await viewerOf(superId));
    expect(users.map((u) => u.id)).toContain(superId);
    expect(users.map((u) => u.role)).toContain("super-admin");
  });

  test("the role filter still works within what remains", async () => {
    const ids = (await listManagedUsers(await viewerOf(adminId), { role: "student" })).map(
      (u) => u.id
    );
    expect(ids).toContain(studentId);
    expect(ids).not.toContain(teacherId);
    expect(ids).not.toContain(adminId);
  });
});

describe("canManageUser", () => {
  test("an admin manages their school's teachers and students", async () => {
    const admin = await viewerOf(adminId);
    expect(await canManageUser(admin, teacherId)).toBe(true);
    expect(await canManageUser(admin, studentId)).toBe(true);
  });

  test("an ADMIN_EMAIL user is out of an admin's hands whatever their row says", async () => {
    // The row says teacher, which alone would be manageable; the env decides.
    vi.stubEnv("ADMIN_EMAIL", EMAILS.teacher);
    try {
      expect(await canManageUser(await viewerOf(adminId), teacherId)).toBe(false);
      // The super-admin keeps their power over the env-listed user.
      expect(await canManageUser(await viewerOf(superId), teacherId)).toBe(true);
    } finally {
      vi.unstubAllEnvs();
    }
  });
});

describe("sign-in school assignment", () => {
  test("a listed domain places the user in the school", async () => {
    const joined = randomUUID();
    await pg.db.insert(schema.users).values({ id: joined, email: "new@school.edu.hk", name: "New" });
    await provisionUser(joined, "new@school.edu.hk");
    const [row] = await pg.db.select().from(schema.users).where(sql`${schema.users.id} = ${joined}`);
    expect(row.schoolId).toBe(schoolId);
  });

  test("an unlisted domain does not", async () => {
    await provisionUser(outsiderId, EMAILS.outsider);
    const [row] = await pg.db.select().from(schema.users).where(sql`${schema.users.id} = ${outsiderId}`);
    expect(row.schoolId).toBeNull();
  });

  test("a removed user is not put back", async () => {
    await pg.db
      .update(schema.users)
      .set({ schoolId: null, schoolManuallyRemoved: true })
      .where(sql`${schema.users.id} = ${studentId}`);
    await provisionUser(studentId, EMAILS.student);
    const [row] = await pg.db.select().from(schema.users).where(sql`${schema.users.id} = ${studentId}`);
    expect(row.schoolId).toBeNull();
    expect(row.schoolManuallyRemoved).toBe(true);
  });
});

describe("classes", () => {
  test("a teacher sees only their own classes", async () => {
    const mine = await listClasses(await viewerOf(teacherId));
    expect(mine.map((c) => c.name)).toEqual(["4A"]);
    const other = randomUUID();
    await pg.db.insert(schema.classes).values({
      id: other,
      schoolId,
      name: "5B",
      joinCode: "OTHERJB",
    });
    expect((await listClasses(await viewerOf(teacherId))).map((c) => c.name)).toEqual(["4A"]);
  });

  test("an admin sees their school's classes; a super-admin everyone's", async () => {
    await pg.db.insert(schema.classes).values({
      id: randomUUID(),
      schoolId: otherSchoolId,
      name: "Other 1A",
      joinCode: "OTHERSB",
    });
    expect((await listClasses(await viewerOf(adminId))).map((c) => c.name)).toEqual(["4A"]);
    // Newest first; both were created within the same millisecond.
    expect((await listClasses(await viewerOf(superId))).map((c) => c.name).sort()).toEqual([
      "4A",
      "Other 1A",
    ]);
  });

  test("members must be students of the class's school", async () => {
    const ok = await addMembers(await viewerOf(adminId), classId, [studentId]);
    expect("added" in ok && ok.added).toBe(1);
    expect((await listMembers(classId)).map((m) => m.studentId)).toEqual([studentId]);

    const outsider = await addMembers(await viewerOf(adminId), classId, [outsiderId]);
    expect("error" in outsider).toBe(true);
  });

  test("re-assigning the school a student is already in keeps their memberships", async () => {
    await addMembers(await viewerOf(adminId), classId, [studentId]);
    const { assignUserSchool } = await import("@/lib/db/staff");
    expect(await assignUserSchool(studentId, schoolId)).toBe(true);
    expect((await listMembers(classId)).map((m) => m.studentId)).toEqual([studentId]);
    // A real change removes them: their new school would be another's.
    expect(await assignUserSchool(studentId, null)).toBe(true);
    expect(await listMembers(classId)).toEqual([]);
  });

  test("a teacher manages their own class's members, but not another's", async () => {
    // Their own class: allowed.
    const own = await addMembers(await viewerOf(teacherId), classId, [studentId]);
    expect("added" in own && own.added).toBe(1);

    // Another teacher's class in the same school: not allowed.
    const otherTeacher = randomUUID();
    await pg.db.insert(schema.users).values({
      id: otherTeacher,
      email: "other.teacher@school.edu.hk",
      name: "Other Teacher",
      role: "teacher",
      schoolId,
    });
    const created = await createClass(await viewerOf(adminId), {
      name: "5B",
      teacherId: otherTeacher,
    });
    if (!("classId" in created)) throw new Error("setup failed");
    const notMine = await addMembers(await viewerOf(teacherId), created.classId, [outsiderId]);
    expect("error" in notMine).toBe(true);
  });

  test("removing a membership works for the class's teacher", async () => {
    await addMembers(await viewerOf(adminId), classId, [studentId]);
    const removed = await removeMember(await viewerOf(teacherId), classId, studentId);
    expect(removed).toBe(true);
    expect(await listMembers(classId)).toEqual([]);
  });

  test("teachers cannot delete a class; admins can", async () => {
    const created = await createClass(await viewerOf(adminId), { name: "6C" });
    if (!("classId" in created)) throw new Error("setup failed");
    expect(await import("@/lib/db/staff").then((m) => m.getClassSchoolId(created.classId))).toBe(schoolId);
    const { canManageClass } = await import("@/lib/db/staff");
    expect(await canManageClass(await viewerOf(teacherId), created.classId)).toBe(false);
    expect(await canManageClass(await viewerOf(adminId), created.classId)).toBe(true);
  });
});

describe("joining by code", () => {
  test("an unknown code is rejected", async () => {
    const result = await joinClassByCode(outsiderId, "NOPE1234");
    expect(result.status).toBe("rejected");
  });

  test("a school account joins at once, and joins the school when it had none", async () => {
    const joiner = randomUUID();
    await pg.db
      .insert(schema.users)
      .values({ id: joiner, email: "fresh@school.edu.hk", name: "Fresh", role: "student" });

    const result = await joinClassByCode(joiner, (await getClass(await viewerOf(adminId), classId))!.joinCode);
    expect(result).toMatchObject({ status: "joined", classId });
    const [row] = await pg.db.select().from(schema.users).where(sql`${schema.users.id} = ${joiner}`);
    expect(row.schoolId).toBe(schoolId);
    expect((await listMembers(classId)).map((m) => m.studentId)).toContain(joiner);
  });

  test("an account outside the school's domains is turned away", async () => {
    const result = await joinClassByCode(outsiderId, (await getClass(await viewerOf(adminId), classId))!.joinCode);
    expect(result).toMatchObject({ status: "rejected" });
    if (result.status === "rejected") {
      expect(result.reason).toContain("St. Mary's College");
    }
  });

  test("another school's student is turned away", async () => {
    const joiner = randomUUID();
    await pg.db
      .insert(schema.users)
      .values({ id: joiner, email: "x@other.edu.hk", name: "Other", role: "student", schoolId: otherSchoolId });
    const result = await joinClassByCode(joiner, (await getClass(await viewerOf(adminId), classId))!.joinCode);
    expect(result.status).toBe("rejected");
  });

  test("an admin's removal is not undone by the link", async () => {
    await pg.db
      .update(schema.users)
      .set({ schoolId: null, schoolManuallyRemoved: true })
      .where(sql`${schema.users.id} = ${studentId}`);
    const result = await joinClassByCode(studentId, (await getClass(await viewerOf(adminId), classId))!.joinCode);
    expect(result.status).toBe("rejected");
  });

  test("a teacher is not a member", async () => {
    const result = await joinClassByCode(teacherId, (await getClass(await viewerOf(adminId), classId))!.joinCode);
    expect(result.status).toBe("rejected");
  });

  test("a reset code invalidates the old link", async () => {
    const { resetJoinCode } = await import("@/lib/db/classes");
    const old = (await getClass(await viewerOf(adminId), classId))!.joinCode;
    const reset = await resetJoinCode(await viewerOf(adminId), classId);
    if (!("joinCode" in reset)) throw new Error("reset failed");
    expect(reset.joinCode).not.toBe(old);
    const result = await joinClassByCode(outsiderId, old);
    expect(result.status).toBe("rejected");
  });
});

describe("the header's class list", () => {
  test("a student sees their classes; a teacher sees the ones they teach", async () => {
    await addMembers(await viewerOf(adminId), classId, [studentId]);
    expect(await getViewerClasses(studentId, "student")).toEqual([
      { id: classId, name: "4A", form: "Form 4" },
    ]);
    expect(await getViewerClasses(teacherId, "teacher")).toEqual([
      { id: classId, name: "4A", form: "Form 4" },
    ]);
    expect(await getViewerClasses(adminId, "admin")).toEqual([]);
  });
});
