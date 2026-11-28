import { NextResponse } from "next/server";
import { auth } from "@/lib/auth";
import { getCreditSummary } from "@/lib/db/credits";

export async function GET() {
  try {
    const session = await auth();
    if (!session?.user?.id) {
      return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
    }

    const summary = await getCreditSummary(session.user.id);
    return NextResponse.json(summary);
  } catch (error) {
    console.error("Get credits error:", error);
    return NextResponse.json({ error: "Failed to get credits" }, { status: 500 });
  }
}
