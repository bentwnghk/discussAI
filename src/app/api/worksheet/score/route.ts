import { NextRequest, NextResponse } from "next/server";
import { z } from "zod";
import { and, eq } from "drizzle-orm";
import { auth } from "@/lib/auth";
import { db } from "@/lib/db";
import { discussionSessions } from "@/lib/db/schema";
import { summarizeWorksheets } from "@/lib/db/discussion-sessions";
import { addXp, mergeBestScore, MAX_XP_PER_RUN } from "@/lib/worksheet/score";
import type { PracticeRuns, Worksheets } from "@/types";

const scoreSchema = z.object({
  sessionId: z.uuid(),
  level: z.enum(["original", "simpler", "advanced"]),
  exercise: z.enum(["blanks", "scramble", "matching"]),
  points: z.number().int().min(0).max(5000),
  max: z.number().int().min(1).max(5000),
  /** XP earned by this run, added to the worksheet's total. */
  xp: z.number().int().min(0).max(MAX_XP_PER_RUN),
});

export async function POST(req: NextRequest) {
  const session = await auth();
  if (!session?.user?.id) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }
  const userId = session.user.id;

  const parsed = scoreSchema.safeParse(await req.json().catch(() => null));
  if (!parsed.success || parsed.data.points > parsed.data.max) {
    return NextResponse.json({ error: "Invalid score." }, { status: 400 });
  }
  const { sessionId, level, exercise, points, max, xp } = parsed.data;

  // Read, merge and write in one transaction, so two tabs cannot overwrite each other's best.
  const result = await db.transaction(async (tx) => {
    const [saved] = await tx
      .select({ worksheets: discussionSessions.worksheets })
      .from(discussionSessions)
      .where(and(eq(discussionSessions.id, sessionId), eq(discussionSessions.userId, userId)))
      .for("update");
    const worksheets = saved?.worksheets as Worksheets | null | undefined;
    const worksheet = worksheets?.[level];
    if (!worksheets || !worksheet) return null;

    const { scores, isBest } = mergeBestScore(worksheet.scores, exercise, points, max);
    // The run is finished: its paused snapshot would only offer a bogus "Resume".
    const runs: PracticeRuns = { ...worksheet.runs };
    delete runs[exercise];
    const updated: Worksheets = {
      ...worksheets,
      [level]: { ...worksheet, scores, xp: addXp(worksheet.xp, xp), runs },
    };
    await tx
      .update(discussionSessions)
      .set({ worksheets: updated })
      .where(and(eq(discussionSessions.id, sessionId), eq(discussionSessions.userId, userId)));
    return { updated, isBest };
  });

  if (!result) {
    return NextResponse.json({ error: "Worksheet not found." }, { status: 404 });
  }
  return NextResponse.json({
    isBest: result.isBest,
    worksheets: summarizeWorksheets(result.updated),
  });
}
