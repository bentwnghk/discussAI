import { NextRequest, NextResponse } from "next/server";
import { z } from "zod";
import { and, eq, sql } from "drizzle-orm";
import { auth } from "@/lib/auth";
import { db } from "@/lib/db";
import { discussionSessions } from "@/lib/db/schema";
import { getUserApiKey } from "@/lib/db/user-api-key";
import { deductCredits, getWorksheetCost, refundGeneration } from "@/lib/db/credits";
import { generateWorksheet } from "@/lib/ai/dialogue-generator";
import { resolveVersion } from "@/lib/worksheet/version";
import type { DialogueMode, SessionType, WorksheetSummaries } from "@/types";

export const maxDuration = 180;

export async function GET(req: NextRequest) {
  const session = await auth();
  if (!session?.user?.id) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }
  const sessionType =
    req.nextUrl.searchParams.get("sessionType") === "response" ? "response" : "discussion";
  const usedOwnApiKey = !!(await getUserApiKey(session.user.id));
  return NextResponse.json({
    cost: usedOwnApiKey ? 0 : getWorksheetCost(sessionType),
    usedOwnApiKey,
  });
}

const worksheetRequestSchema = z.object({
  sessionId: z.uuid(),
  level: z.enum(["original", "simpler", "advanced"]),
});

export async function POST(req: NextRequest) {
  const session = await auth();
  if (!session?.user?.id) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }
  const userId = session.user.id;

  const parsed = worksheetRequestSchema.safeParse(await req.json().catch(() => null));
  if (!parsed.success) {
    return NextResponse.json({ error: "Invalid request." }, { status: 400 });
  }
  const { sessionId, level } = parsed.data;

  const [saved] = await db
    .select()
    .from(discussionSessions)
    .where(and(eq(discussionSessions.id, sessionId), eq(discussionSessions.userId, userId)));
  if (!saved) {
    return NextResponse.json({ error: "Session not found." }, { status: 404 });
  }

  const version = resolveVersion(saved, level);
  if (!version) {
    return NextResponse.json({ error: "That version has not been generated." }, { status: 404 });
  }

  const sessionType = (saved.sessionType === "response" ? "response" : "discussion") as SessionType;
  const apiKey = await getUserApiKey(userId);
  const cost = apiKey ? 0 : getWorksheetCost(sessionType);

  let transactionId: string | null = null;
  if (cost > 0) {
    const deduction = await deductCredits(userId, cost, `Worksheet (${level}) - ${sessionType}`);
    if (!deduction.success) {
      return NextResponse.json(
        { error: deduction.error, creditsNeeded: cost, currentBalance: deduction.balance },
        { status: 402 }
      );
    }
    transactionId = deduction.transactionId ?? null;
  }

  try {
    const worksheet = await generateWorksheet(
      {
        level,
        sessionType,
        mode: (saved.dialogueMode === "Deeper" ? "Deeper" : "Normal") as DialogueMode,
        items: version.items,
        notes: version.learningNotes,
        taskText: saved.inputText,
      },
      apiKey
    );

    // Merged in the database so two levels generated at once do not overwrite each other.
    const [updated] = await db
      .update(discussionSessions)
      .set({
        worksheets: sql`coalesce(${discussionSessions.worksheets}, '{}'::jsonb) || ${JSON.stringify({ [level]: worksheet })}::jsonb`,
        adjustmentsCreditsUsed: sql`${discussionSessions.adjustmentsCreditsUsed} + ${cost}`,
      })
      .where(and(eq(discussionSessions.id, sessionId), eq(discussionSessions.userId, userId)))
      .returning({
        worksheets: discussionSessions.worksheets,
        adjustmentsCreditsUsed: discussionSessions.adjustmentsCreditsUsed,
      });

    const summaries: WorksheetSummaries = {};
    for (const [key, value] of Object.entries(
      (updated?.worksheets as Record<string, { createdAt: string }> | null) ?? {}
    )) {
      summaries[key as keyof WorksheetSummaries] = { createdAt: value.createdAt };
    }

    return NextResponse.json({
      worksheets: summaries,
      adjustmentsCreditsUsed: updated?.adjustmentsCreditsUsed ?? saved.adjustmentsCreditsUsed,
      usedOwnApiKey: !!apiKey,
      creditsConsumed: cost,
    });
  } catch (error: unknown) {
    console.error("Worksheet error:", error);
    if (transactionId) {
      await refundGeneration(userId, transactionId).catch(() => {});
    }
    const message = error instanceof Error ? error.message : "Failed to generate the worksheet.";
    return NextResponse.json({ error: message, refunded: !!transactionId }, { status: 500 });
  }
}
