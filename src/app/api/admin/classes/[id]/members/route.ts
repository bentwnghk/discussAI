import { NextRequest, NextResponse } from "next/server";
import { z } from "zod";
import { guard } from "@/lib/api-staff";
import { addMembers, listMembers, removeMember } from "@/lib/db/classes";

const postSchema = z.object({
  studentIds: z.array(z.string().uuid()).min(1).max(100),
});

/** A class's students. Teachers see their own classes; admins their school's. */
export async function GET(
  _req: Request,
  { params }: { params: Promise<{ id: string }> }
) {
  const gate = await guard("super-admin", "admin", "teacher");
  if (gate.response) return gate.response;

  try {
    const { id } = await params;
    return NextResponse.json({ members: await listMembers(id) });
  } catch (error) {
    console.error("Class members GET error:", error);
    return NextResponse.json({ error: "Failed to fetch the members." }, { status: 500 });
  }
}

export async function POST(
  req: Request,
  { params }: { params: Promise<{ id: string }> }
) {
  const gate = await guard("super-admin", "admin", "teacher");
  if (gate.response) return gate.response;

  try {
    const { id } = await params;
    const parsed = postSchema.safeParse(await req.json());
    if (!parsed.success) {
      return NextResponse.json({ error: "Invalid request body." }, { status: 400 });
    }

    const result = await addMembers(gate.viewer, id, parsed.data.studentIds);
    if ("error" in result) {
      return NextResponse.json({ error: result.error }, { status: 400 });
    }
    return NextResponse.json({ ok: true, added: result.added });
  } catch (error) {
    console.error("Class members POST error:", error);
    return NextResponse.json({ error: "Failed to add the students." }, { status: 500 });
  }
}

export async function DELETE(
  req: NextRequest,
  { params }: { params: Promise<{ id: string }> }
) {
  const gate = await guard("super-admin", "admin", "teacher");
  if (gate.response) return gate.response;

  try {
    const { id } = await params;
    const studentId = new URL(req.url).searchParams.get("studentId");
    if (!studentId) {
      return NextResponse.json({ error: "studentId is required." }, { status: 400 });
    }

    const ok = await removeMember(gate.viewer, id, studentId);
    if (!ok) {
      return NextResponse.json(
        { error: "You can only manage members of your own classes." },
        { status: 403 }
      );
    }
    return NextResponse.json({ ok: true });
  } catch (error) {
    console.error("Class members DELETE error:", error);
    return NextResponse.json({ error: "Failed to remove the student." }, { status: 500 });
  }
}
