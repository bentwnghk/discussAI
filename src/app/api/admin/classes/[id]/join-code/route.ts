import { NextResponse } from "next/server";
import { guard } from "@/lib/api-staff";
import { resetJoinCode } from "@/lib/db/classes";

/** A new join code for the class; the old link stops working. */
export async function POST(
  _req: Request,
  { params }: { params: Promise<{ id: string }> }
) {
  const gate = await guard("super-admin", "admin", "teacher");
  if (gate.response) return gate.response;

  try {
    const { id } = await params;
    const result = await resetJoinCode(gate.viewer, id);
    if ("error" in result) {
      return NextResponse.json({ error: result.error }, { status: 403 });
    }
    return NextResponse.json(result);
  } catch (error) {
    console.error("Join code POST error:", error);
    return NextResponse.json({ error: "Failed to reset the join code." }, { status: 500 });
  }
}
