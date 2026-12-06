import { NextResponse } from "next/server";
import { auth } from "@/lib/auth";
import { isAdminEmail } from "@/lib/admin";
import { listSessionsWithWorksheets } from "@/lib/db/discussion-sessions";
import { buildPracticeReport } from "@/lib/worksheet/report";

/** Every stored worksheet's best scores, XP and paused runs, for the admin practice report. */
export async function GET() {
  try {
    const session = await auth();
    if (!session?.user?.id || !isAdminEmail(session.user.email)) {
      return NextResponse.json({ error: "Forbidden" }, { status: 403 });
    }

    const sources = await listSessionsWithWorksheets();
    return NextResponse.json(buildPracticeReport(sources));
  } catch (error) {
    console.error("Admin practice GET error:", error);
    return NextResponse.json(
      { error: "Failed to fetch the practice report." },
      { status: 500 }
    );
  }
}
