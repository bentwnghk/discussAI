import { NextResponse } from "next/server";
import { auth } from "@/lib/auth";
import { getStaffContext, type StaffContext } from "@/lib/db/staff";
import { isStaffRole, type UserRole } from "@/lib/roles";

/**
 * The signed-in caller as a StaffContext, resolved from the database — or null
 * when there is no session or no user row.
 */
export async function getStaffViewer(): Promise<StaffContext | null> {
  const session = await auth();
  if (!session?.user?.id) return null;
  try {
    return await getStaffContext(session.user.id);
  } catch {
    return null;
  }
}

/**
 * Signs the caller in and checks the role in one step. With no roles named,
 * any staff role passes. Routes use it like this:
 *
 *   const gate = await guard("super-admin", "admin");
 *   if (gate.response) return gate.response;
 *   const viewer = gate.viewer;
 */
export async function guard(
  ...allowed: UserRole[]
): Promise<{ viewer: StaffContext; response: NextResponse | null }> {
  const viewer = await getStaffViewer();
  if (!viewer) {
    return {
      viewer: {
        userId: "",
        role: "student",
        schoolId: null,
        schoolName: null,
        email: null,
      },
      response: NextResponse.json({ error: "Unauthorized" }, { status: 401 }),
    };
  }
  const passes =
    allowed.length > 0 ? allowed.includes(viewer.role) : isStaffRole(viewer.role);
  if (!passes) {
    return { viewer, response: NextResponse.json({ error: "Forbidden" }, { status: 403 }) };
  }
  return { viewer, response: null };
}
