import { NextRequest, NextResponse } from "next/server";
import { auth } from "@/lib/auth";
import { db } from "@/lib/db";
import { discussionSessions } from "@/lib/db/schema";
import { eq } from "drizzle-orm";
import { getGenerationCost, getResponseCost } from "@/lib/db/credits";
import { AUDIO_TTL_MS } from "@/lib/audio-ttl";
import { canViewSession, getStaffContext } from "@/lib/db/staff";

/**
 * One session's full content, for the Usage tab's dialog. Staff may open it
 * only when the owner is in their scope; a teacher is sent no credit or cost
 * figures.
 */
export async function GET(
  _req: NextRequest,
  { params }: { params: Promise<{ id: string }> }
) {
  try {
    const session = await auth();
    if (!session?.user?.id) {
      return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
    }
    const viewer = await getStaffContext(session.user.id);
    if (viewer.role === "student") {
      return NextResponse.json({ error: "Forbidden" }, { status: 403 });
    }

    const { id } = await params;
    const [result] = await db
      .select()
      .from(discussionSessions)
      .where(eq(discussionSessions.id, id));

    if (!result) {
      return NextResponse.json({ error: "Not found." }, { status: 404 });
    }
    // Scope check after the row exists, so the answer is the same for a
    // missing session and one outside the caller's reach.
    if (!(await canViewSession(viewer, id))) {
      return NextResponse.json({ error: "Forbidden" }, { status: 403 });
    }

    const showCosts = viewer.role !== "teacher";
    const audioExpiresAt = result.audioUrl
      ? new Date(
          new Date(result.createdAt).getTime() + AUDIO_TTL_MS
        ).toISOString()
      : null;

    const baseGenerationCost =
      result.creditsUsed ??
      (result.sessionType === "response"
        ? getResponseCost()
        : getGenerationCost());

    const body: Record<string, unknown> = {
      ...result,
      audioExpiresAt,
      showCosts,
    };
    if (showCosts) {
      body.generationCost = baseGenerationCost;
      body.totalCreditsUsed =
        Math.round(
          (baseGenerationCost +
            result.adjustmentsCreditsUsed +
            result.playbackCreditsUsed +
            result.practiceCreditsUsed) *
            10
        ) / 10;
    } else {
      // The credit columns never reach a teacher.
      for (const field of [
        "creditsUsed",
        "adjustmentsCreditsUsed",
        "playbackCreditsUsed",
        "practiceCreditsUsed",
        "ttsCostHKD",
        "usedOwnApiKey",
      ]) {
        delete body[field];
      }
    }

    return NextResponse.json(body);
  } catch (error) {
    console.error("Admin discussion detail GET error:", error);
    return NextResponse.json(
      { error: "Failed to fetch session." },
      { status: 500 }
    );
  }
}
