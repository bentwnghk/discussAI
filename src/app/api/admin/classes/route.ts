import { NextRequest, NextResponse } from "next/server";
import { z } from "zod";
import { guard } from "@/lib/api-staff";
import { createClass, listClasses } from "@/lib/db/classes";

const postSchema = z.object({
  name: z.string().min(1).max(100),
  form: z.string().max(50).nullable().optional(),
  teacherId: z.string().uuid().nullable().optional(),
  schoolId: z.string().uuid().nullable().optional(),
});

/** The classes the caller may see: every school's, their school's, or their own. */
export async function GET(req: NextRequest) {
  const gate = await guard("super-admin", "admin", "teacher");
  if (gate.response) return gate.response;

  try {
    const { searchParams } = new URL(req.url);
    const schoolId = searchParams.get("schoolId") || undefined;
    return NextResponse.json({ classes: await listClasses(gate.viewer, schoolId) });
  } catch (error) {
    console.error("Admin classes GET error:", error);
    return NextResponse.json({ error: "Failed to fetch classes." }, { status: 500 });
  }
}

export async function POST(req: Request) {
  const gate = await guard("super-admin", "admin", "teacher");
  if (gate.response) return gate.response;

  try {
    const parsed = postSchema.safeParse(await req.json());
    if (!parsed.success) {
      return NextResponse.json({ error: "Invalid request body." }, { status: 400 });
    }

    const result = await createClass(gate.viewer, {
      name: parsed.data.name.trim(),
      form: parsed.data.form ?? null,
      teacherId: parsed.data.teacherId ?? null,
      schoolId: parsed.data.schoolId ?? null,
    });
    if ("error" in result) {
      return NextResponse.json({ error: result.error }, { status: 400 });
    }
    return NextResponse.json({ id: result.classId });
  } catch (error) {
    console.error("Admin classes POST error:", error);
    return NextResponse.json({ error: "Failed to create the class." }, { status: 500 });
  }
}
