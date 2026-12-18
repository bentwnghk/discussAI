import { NextResponse } from "next/server";
import { z } from "zod";
import { guard } from "@/lib/api-staff";
import { deleteClass, getClass, updateClass } from "@/lib/db/classes";

const patchSchema = z.object({
  name: z.string().min(1).max(100).optional(),
  form: z.string().max(50).nullable().optional(),
  teacherId: z.string().uuid().nullable().optional(),
});

export async function GET(
  _req: Request,
  { params }: { params: Promise<{ id: string }> }
) {
  const gate = await guard("super-admin", "admin", "teacher");
  if (gate.response) return gate.response;

  try {
    const { id } = await params;
    const klass = await getClass(gate.viewer, id);
    if (!klass) return NextResponse.json({ error: "Class not found." }, { status: 404 });
    return NextResponse.json(klass);
  } catch (error) {
    console.error("Admin class GET error:", error);
    return NextResponse.json({ error: "Failed to fetch the class." }, { status: 500 });
  }
}

export async function PATCH(
  req: Request,
  { params }: { params: Promise<{ id: string }> }
) {
  const gate = await guard("super-admin", "admin", "teacher");
  if (gate.response) return gate.response;

  try {
    const { id } = await params;
    const parsed = patchSchema.safeParse(await req.json());
    if (!parsed.success) {
      return NextResponse.json({ error: "Invalid request body." }, { status: 400 });
    }

    const result = await updateClass(gate.viewer, id, parsed.data);
    if ("error" in result) {
      return NextResponse.json({ error: result.error }, { status: 403 });
    }
    return NextResponse.json({ ok: true });
  } catch (error) {
    console.error("Admin class PATCH error:", error);
    return NextResponse.json({ error: "Failed to update the class." }, { status: 500 });
  }
}

/** Teachers cannot delete a class; admins and super-admins can. */
export async function DELETE(
  _req: Request,
  { params }: { params: Promise<{ id: string }> }
) {
  const gate = await guard("super-admin", "admin");
  if (gate.response) return gate.response;

  try {
    const { id } = await params;
    const ok = await deleteClass(gate.viewer, id);
    if (!ok) {
      return NextResponse.json(
        { error: "You can only delete classes in your own school." },
        { status: 403 }
      );
    }
    return NextResponse.json({ ok: true });
  } catch (error) {
    console.error("Admin class DELETE error:", error);
    return NextResponse.json({ error: "Failed to delete the class." }, { status: 500 });
  }
}
