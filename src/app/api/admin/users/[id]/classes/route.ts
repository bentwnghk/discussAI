import { NextResponse } from "next/server";
import { z } from "zod";
import { eq } from "drizzle-orm";
import { guard } from "@/lib/api-staff";
import { canManageUser } from "@/lib/db/staff";
import { db } from "@/lib/db";
import { classMembers, users } from "@/lib/db/schema";
import { addMembers, getClass, removeMember } from "@/lib/db/classes";

const putSchema = z.object({
  classIds: z.array(z.string().uuid()).max(50),
});

/**
 * Sets every class the student is in: adds the missing memberships and
 * removes the ones no longer listed. The Users tab's "Edit classes" action.
 */
export async function PUT(
  req: Request,
  { params }: { params: Promise<{ id: string }> }
) {
  const gate = await guard("super-admin", "admin");
  if (gate.response) return gate.response;
  const { viewer } = gate;

  try {
    const { id } = await params;
    if (!(await canManageUser(viewer, id))) {
      return NextResponse.json(
        { error: "You can only manage users in your own school." },
        { status: 403 }
      );
    }

    const parsed = putSchema.safeParse(await req.json());
    if (!parsed.success) {
      return NextResponse.json({ error: "Invalid request body." }, { status: 400 });
    }
    const targetIds = [...new Set(parsed.data.classIds)];

    // Every class has to belong to the student's school.
    const [user] = await db
      .select({ schoolId: users.schoolId, role: users.role })
      .from(users)
      .where(eq(users.id, id))
      .limit(1);
    if (!user || user.role !== "student") {
      return NextResponse.json(
        { error: "Only students can be members of a class." },
        { status: 400 }
      );
    }
    for (const classId of targetIds) {
      const klass = await getClass(viewer, classId);
      if (!klass) {
        return NextResponse.json({ error: "Class not found." }, { status: 404 });
      }
      if (klass.schoolId !== user.schoolId) {
        return NextResponse.json(
          { error: "Classes must belong to the student's school." },
          { status: 400 }
        );
      }
    }

    const current = await db
      .select({ classId: classMembers.classId })
      .from(classMembers)
      .where(eq(classMembers.studentId, id));
    const currentIds = new Set(current.map((row) => row.classId));

    // `addMembers` checks each membership against the class's school, the
    // student's role and the ban flag, one class at a time.
    for (const classId of targetIds) {
      if (!currentIds.has(classId)) {
        const added = await addMembers(viewer, classId, [id]);
        if ("error" in added) {
          return NextResponse.json({ error: added.error }, { status: 400 });
        }
      }
    }
    for (const classId of currentIds) {
      if (!targetIds.includes(classId)) {
        await removeMember(viewer, classId, id);
      }
    }

    return NextResponse.json({ ok: true });
  } catch (error) {
    console.error("Admin user classes PUT error:", error);
    return NextResponse.json({ error: "Failed to set the classes." }, { status: 500 });
  }
}
