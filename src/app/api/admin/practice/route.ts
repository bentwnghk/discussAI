import { NextResponse } from "next/server";
import { guard } from "@/lib/api-staff";
import { listSessionsWithWorksheets } from "@/lib/db/discussion-sessions";
import { listScopedPracticeUsers } from "@/lib/db/staff";
import { buildPracticeReport } from "@/lib/worksheet/report";

/**
 * The Practice tab's data: who is in the caller's scope, and every stored
 * worksheet in it (best scores, XP, paused runs — never the exercises or
 * answers). A teacher is sent no credit figures.
 */
export async function GET() {
  const gate = await guard();
  if (gate.response) return gate.response;
  const { viewer } = gate;
  const showCosts = viewer.role !== "teacher";

  try {
    const [sources, users] = await Promise.all([
      listSessionsWithWorksheets(viewer),
      listScopedPracticeUsers(viewer),
    ]);
    const report = buildPracticeReport(sources, users);
    if (!showCosts) {
      // The tutor's credit cost never reaches a teacher.
      return NextResponse.json({
        users: report.users,
        worksheets: report.worksheets.map((worksheet) => ({
          ...worksheet,
          practiceCreditsUsed: 0,
        })),
      });
    }
    return NextResponse.json(report);
  } catch (error) {
    console.error("Admin practice GET error:", error);
    return NextResponse.json(
      { error: "Failed to fetch the practice report." },
      { status: 500 }
    );
  }
}
