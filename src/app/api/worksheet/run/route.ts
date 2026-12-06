import { NextRequest, NextResponse } from "next/server";
import { z } from "zod";
import { and, eq } from "drizzle-orm";
import { auth } from "@/lib/auth";
import { db } from "@/lib/db";
import { discussionSessions } from "@/lib/db/schema";
import { runHasProgress, runTotal, sanitizeRun } from "@/lib/worksheet/run";
import { resolveVersion, resolveWorksheet } from "@/lib/worksheet/version";
import type { PracticeRuns, Worksheets } from "@/types";

const bodySchema = z.object({
  sessionId: z.uuid(),
  level: z.enum(["original", "simpler", "advanced"]),
  exercise: z.enum(["blanks", "scramble", "matching"]),
  /** The paused run, or null to clear it (a finished or restarted run). */
  run: z.unknown().nullable(),
});

export async function PUT(req: NextRequest) {
  const session = await auth();
  if (!session?.user?.id) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }
  const userId = session.user.id;

  const parsed = bodySchema.safeParse(await req.json().catch(() => null));
  if (!parsed.success) {
    return NextResponse.json({ error: "Invalid request." }, { status: 400 });
  }
  const { sessionId, level, exercise, run: rawRun } = parsed.data;

  const stored = await db.transaction(async (tx) => {
    const [saved] = await tx
      .select()
      .from(discussionSessions)
      .where(and(eq(discussionSessions.id, sessionId), eq(discussionSessions.userId, userId)))
      .for("update");
    const worksheets = saved?.worksheets as Worksheets | null | undefined;
    const version = saved ? resolveVersion(saved, level) : null;
    const worksheet = saved ? resolveWorksheet(saved, level) : null;
    if (!worksheets || !version || !worksheet) return null;

    // The worksheet itself decides how many items the run has, so a snapshot
    // cannot claim a position it could never reach. A malformed one is refused.
    const total = runTotal(exercise, version.items, worksheet);
    const checked = rawRun === null ? null : sanitizeRun(rawRun, total);
    if (rawRun !== null && !checked) return "invalid" as const;
    // A run without progress (just opened, or freshly restarted) is not kept.
    const run = checked && runHasProgress(checked) ? { ...checked, savedAt: new Date().toISOString() } : null;

    const runs: PracticeRuns = { ...worksheet.runs };
    if (run) runs[exercise] = run;
    else delete runs[exercise];

    const updated: Worksheets = { ...worksheets, [level]: { ...worksheet, runs } };
    await tx
      .update(discussionSessions)
      .set({ worksheets: updated })
      .where(and(eq(discussionSessions.id, sessionId), eq(discussionSessions.userId, userId)));
    return "saved" as const;
  });

  if (stored === null) {
    return NextResponse.json({ error: "Worksheet not found." }, { status: 404 });
  }
  if (stored === "invalid") {
    return NextResponse.json({ error: "Invalid run." }, { status: 400 });
  }
  return NextResponse.json({ saved: true });
}
