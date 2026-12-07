import { NextRequest, NextResponse } from "next/server";
import { and, eq } from "drizzle-orm";
import { auth } from "@/lib/auth";
import { db } from "@/lib/db";
import { discussionSessions } from "@/lib/db/schema";
import { getUserApiKey } from "@/lib/db/user-api-key";
import { deductCredits, getPracticeCoachCost, refundCredits } from "@/lib/db/credits";
import { attributePracticeSpend } from "@/lib/db/discussion-sessions";
import { generatePracticeCoaching } from "@/lib/ai/dialogue-generator";
import { coachRequestSchema, describeCoachItem } from "@/lib/worksheet/coach";
import { resolveVersion, resolveWorksheet } from "@/lib/worksheet/version";

export const maxDuration = 60;

export async function GET() {
  const session = await auth();
  if (!session?.user?.id) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }
  const usedOwnApiKey = !!(await getUserApiKey(session.user.id));
  return NextResponse.json({ cost: usedOwnApiKey ? 0 : getPracticeCoachCost(), usedOwnApiKey });
}

export async function POST(req: NextRequest) {
  const session = await auth();
  if (!session?.user?.id) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }
  const userId = session.user.id;

  const parsed = coachRequestSchema.safeParse(await req.json().catch(() => null));
  if (!parsed.success) {
    return NextResponse.json({ error: "Invalid request." }, { status: 400 });
  }
  const request = parsed.data;

  const [saved] = await db
    .select()
    .from(discussionSessions)
    .where(and(eq(discussionSessions.id, request.sessionId), eq(discussionSessions.userId, userId)));
  const version = saved ? resolveVersion(saved, request.level) : null;
  const worksheet = saved ? resolveWorksheet(saved, request.level) : null;
  if (!saved || !version || !worksheet) {
    return NextResponse.json({ error: "Worksheet not found." }, { status: 404 });
  }

  const item = describeCoachItem(request, version.items, version.learningNotes, worksheet);
  if (!item) {
    return NextResponse.json({ error: "That question is not in the worksheet." }, { status: 400 });
  }

  const apiKey = await getUserApiKey(userId);
  const cost = apiKey ? 0 : getPracticeCoachCost();
  let transactionId: string | undefined;
  let practiceCreditsUsed: number | null = null;
  if (cost > 0) {
    const deduction = await deductCredits(
      userId,
      cost,
      `Practice ${request.mode} - ${saved.title}`,
      "practice_coach"
    );
    if (!deduction.success) {
      return NextResponse.json(
        { error: deduction.error, creditsNeeded: cost, currentBalance: deduction.balance },
        { status: 402 }
      );
    }
    transactionId = deduction.transactionId;
    // Book the charge against the session so its credit badge includes it.
    practiceCreditsUsed = await attributePracticeSpend(userId, saved.id, cost);
  }

  try {
    const coaching = await generatePracticeCoaching(
      {
        mode: request.mode,
        ...item,
        acceptedAlternatives: item.acceptedAlternatives,
        correct: request.correct ?? false,
        final: request.final ?? false,
        hintLevel: request.hintLevel ?? 1,
      },
      apiKey ?? undefined
    );
    return NextResponse.json({ ...coaching, creditsConsumed: cost, practiceCreditsUsed });
  } catch (error) {
    console.error("Practice coach error:", error);
    if (transactionId) {
      await refundCredits(userId, cost, "Refund: practice help failed", transactionId).catch(() => {});
      await attributePracticeSpend(userId, saved.id, -cost).catch(() => {});
    }
    return NextResponse.json(
      { error: "The AI tutor could not answer just now. Try again.", refunded: !!transactionId },
      { status: 500 }
    );
  }
}
