import { NextResponse } from "next/server";
import { z } from "zod";
import { guard } from "@/lib/api-staff";
import {
  assignUserSchool,
  canManageUser,
  setUserBanned,
  setUserRole,
} from "@/lib/db/staff";
import { ADMIN_ASSIGNABLE_ROLES, isUserRole } from "@/lib/roles";

const patchSchema = z.object({
  role: z.string().optional(),
  schoolId: z.string().uuid().nullable().optional(),
  banned: z.boolean().optional(),
});

/**
 * Changes one user's role, school, or banned flag — the Users tab's actions.
 * A super-admin may do all three to anyone; an admin only within their own
 * school, and only the teacher and student roles.
 */
export async function PATCH(
  req: Request,
  { params }: { params: Promise<{ id: string }> }
) {
  const gate = await guard("super-admin", "admin");
  if (gate.response) return gate.response;
  const { viewer } = gate;

  try {
    const { id } = await params;
    if (id === viewer.userId) {
      return NextResponse.json(
        { error: "You cannot change your own account here." },
        { status: 400 }
      );
    }
    if (!(await canManageUser(viewer, id))) {
      return NextResponse.json(
        { error: "You can only manage users in your own school." },
        { status: 403 }
      );
    }

    const parsed = patchSchema.safeParse(await req.json());
    if (!parsed.success) {
      return NextResponse.json({ error: "Invalid request body." }, { status: 400 });
    }
    const { role, schoolId, banned } = parsed.data;

    if (role !== undefined) {
      if (!isUserRole(role)) {
        return NextResponse.json({ error: "Unknown role." }, { status: 400 });
      }
      if (viewer.role === "admin" && !ADMIN_ASSIGNABLE_ROLES.includes(role)) {
        return NextResponse.json(
          { error: "Admins can assign the teacher and student roles." },
          { status: 403 }
        );
      }
      await setUserRole(id, role);
    }

    if (schoolId !== undefined) {
      // An admin may only bring users into their own school, or take them out
      // of it; moving between schools is the super-admin's call.
      if (viewer.role === "admin" && schoolId !== null && schoolId !== viewer.schoolId) {
        return NextResponse.json(
          { error: "You can only assign users to your own school." },
          { status: 403 }
        );
      }
      await assignUserSchool(id, schoolId);
    }

    if (banned !== undefined) {
      await setUserBanned(id, banned);
    }

    return NextResponse.json({ ok: true });
  } catch (error) {
    console.error("Admin user PATCH error:", error);
    return NextResponse.json({ error: "Failed to update the user." }, { status: 500 });
  }
}
