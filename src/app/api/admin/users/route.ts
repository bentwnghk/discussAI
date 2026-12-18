import { NextRequest, NextResponse } from "next/server";
import { guard } from "@/lib/api-staff";
import { listManagedUsers } from "@/lib/db/staff";
import { isUserRole } from "@/lib/roles";

/**
 * The Users tab's rows. A super-admin sees everyone (with schoolId=all|none|<id>),
 * an admin their school plus the users in no school, minus the super-admin rows.
 * Teachers have no Users tab.
 */
export async function GET(req: NextRequest) {
  const gate = await guard("super-admin", "admin");
  if (gate.response) return gate.response;

  try {
    const { searchParams } = new URL(req.url);
    const roleParam = searchParams.get("role") || "";
    const users = await listManagedUsers(gate.viewer, {
      schoolId: searchParams.get("schoolId") || undefined,
      classId: searchParams.get("classId") || undefined,
      role: isUserRole(roleParam) ? roleParam : undefined,
      q: searchParams.get("q") || undefined,
    });
    return NextResponse.json({ users });
  } catch (error) {
    console.error("Admin users GET error:", error);
    return NextResponse.json({ error: "Failed to fetch users." }, { status: 500 });
  }
}
