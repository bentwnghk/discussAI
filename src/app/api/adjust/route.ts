import { NextRequest, NextResponse } from "next/server";
import { z } from "zod";
import { and, eq } from "drizzle-orm";
import { auth } from "@/lib/auth";
import { db } from "@/lib/db";
import { discussionSessions } from "@/lib/db/schema";
import { getUserApiKey } from "@/lib/db/user-api-key";
import { deductCredits, getAdjustCost, refundGeneration } from "@/lib/db/credits";
import { generateAdjustedContent } from "@/lib/ai/dialogue-generator";
import { adjustLevelSchema } from "@/lib/ai/schemas";
import type { AdjustResponse, DialogueItem, DialogueMode, LearningNotes, SessionType } from "@/types";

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
    cost: usedOwnApiKey ? 0 : getAdjustCost(sessionType),
    usedOwnApiKey,
  });
}

const adjustRequestSchema = z.object({
  sessionId: z.uuid(),
  level: adjustLevelSchema,
});

export async function POST(req: NextRequest) {
  const session = await auth();
  if (!session?.user?.id) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }
  const userId = session.user.id;

  const parsed = adjustRequestSchema.safeParse(await req.json().catch(() => null));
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

  const sessionType = (saved.sessionType === "response" ? "response" : "discussion") as SessionType;

  const apiKey = await getUserApiKey(userId);
  const usedOwnApiKey = !!apiKey;
  const cost = getAdjustCost(sessionType);

  let generationId: string | null = null;
  if (!usedOwnApiKey && cost > 0) {
    const deduction = await deductCredits(
      userId,
      cost,
      `Level adjustment (${level}) - ${sessionType}`
    );
    if (!deduction.success) {
      return NextResponse.json(
        {
          error: deduction.error,
          creditsNeeded: cost,
          currentBalance: deduction.balance,
        },
        { status: 402 }
      );
    }
    generationId = deduction.transactionId ?? null;
  }

  try {
    const result = await generateAdjustedContent(
      {
        level,
        sessionType,
        mode: (saved.dialogueMode === "Deeper" ? "Deeper" : "Normal") as DialogueMode,
        items: saved.transcript as DialogueItem[],
        notes: saved.learningNotes as LearningNotes,
        taskText: saved.inputText,
      },
      apiKey
    );

    const body: AdjustResponse = {
      items: result.items,
      learningNotes: result.learningNotes,
      charactersCount: result.items.reduce((sum, item) => sum + item.text.length, 0),
      generationId,
      usedOwnApiKey,
      creditsConsumed: generationId ? cost : 0,
    };
    return NextResponse.json(body);
  } catch (error: unknown) {
    console.error("Adjust error:", error);
    if (generationId) {
      await refundGeneration(userId, generationId).catch(() => {});
    }
    const message = error instanceof Error ? error.message : "Failed to adjust level.";
    return NextResponse.json({ error: message }, { status: 500 });
  }
}
