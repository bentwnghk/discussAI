import { NextRequest, NextResponse } from "next/server";
import { guard } from "@/lib/api-staff";
import { listAvailableStudents } from "@/lib/db/classes";

/** Students of the class's school who are not in the class yet. */
export async function GET(
  req: NextRequest,
  { params }: { params: Promise<{ id: string }> }
) {
  const gate = await guard("super-admin", "admin", "teacher");
  if (gate.response) return gate.response;

  try {
    const { id } = await params;
    const q = new URL(req.url).searchParams.get("q") || undefined;
    return NextResponse.json({ students: await listAvailableStudents(gate.viewer, id, q) });
  } catch (error) {
    console.error("Available students GET error:", error);
    return NextResponse.json({ error: "Failed to fetch the students." }, { status: 500 });
  }
}
