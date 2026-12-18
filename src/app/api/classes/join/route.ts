import { NextRequest, NextResponse } from "next/server";
import { z } from "zod";
import { auth } from "@/lib/auth";
import { getClassByJoinCode, joinClassByCode } from "@/lib/db/classes";

const postSchema = z.object({ code: z.string().min(4).max(12) });

/** What the /join/[code] page shows: the class, its school and its teacher. */
export async function GET(req: NextRequest) {
  const session = await auth();
  if (!session?.user?.id) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }

  try {
    const code = new URL(req.url).searchParams.get("code") || "";
    const klass = await getClassByJoinCode(code);
    if (!klass) {
      return NextResponse.json({ error: "Class not found." }, { status: 404 });
    }
    return NextResponse.json({
      class: {
        name: klass.name,
        form: klass.form,
        schoolName: klass.schoolName,
        teacherName: klass.teacherName,
      },
    });
  } catch (error) {
    console.error("Join preview GET error:", error);
    return NextResponse.json({ error: "Failed to look up the class." }, { status: 500 });
  }
}

/** Joins the class behind the code, when the caller's account may. */
export async function POST(req: Request) {
  const session = await auth();
  if (!session?.user?.id) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }
  try {
    const parsed = postSchema.safeParse(await req.json());
    if (!parsed.success) {
      return NextResponse.json({ error: "Invalid request body." }, { status: 400 });
    }

    const outcome = await joinClassByCode(session.user.id, parsed.data.code);
    if (outcome.status === "rejected") {
      return NextResponse.json({ error: outcome.reason }, { status: 403 });
    }
    return NextResponse.json(outcome);
  } catch (error) {
    console.error("Join POST error:", error);
    return NextResponse.json({ error: "Failed to join the class." }, { status: 500 });
  }
}
