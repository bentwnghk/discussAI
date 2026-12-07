import { NextRequest, NextResponse } from "next/server";
import { z } from "zod";
import { auth } from "@/lib/auth";
import { keepSession } from "@/lib/db/keep-session";

const bodySchema = z.object({ code: z.string().trim().min(1).max(8) });

export async function POST(req: NextRequest) {
  try {
    const session = await auth();
    if (!session?.user?.id) {
      return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
    }

    const parsed = bodySchema.safeParse(await req.json().catch(() => null));
    if (!parsed.success) {
      return NextResponse.json({ error: "Access code is required." }, { status: 400 });
    }

    const result = await keepSession(session.user.id, parsed.data.code);
    if (result.status === "not-found") {
      return NextResponse.json({ error: "Invalid access code." }, { status: 404 });
    }

    if (result.status === "no-audio") {
      return NextResponse.json(
        { error: "This session has no audio left, so it can no longer be kept." },
        { status: 409 }
      );
    }

    return NextResponse.json(result, { status: result.status === "kept" ? 201 : 200 });
  } catch (error) {
    console.error("History keep POST error:", error);
    return NextResponse.json({ error: "Failed to keep session." }, { status: 500 });
  }
}
