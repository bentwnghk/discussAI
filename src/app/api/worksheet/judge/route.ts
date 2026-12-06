import { NextRequest, NextResponse } from "next/server";
import { and, eq } from "drizzle-orm";
import { z } from "zod";
import { auth } from "@/lib/auth";
import { db } from "@/lib/db";
import { discussionSessions } from "@/lib/db/schema";
import { getUserApiKey } from "@/lib/db/user-api-key";
import { deductCredits, getPracticeCoachCost, refundCredits } from "@/lib/db/credits";
import { attributePracticeSpend } from "@/lib/db/discussion-sessions";
import { judgeBlankAnswers } from "@/lib/ai/dialogue-generator";
import { buildSentences } from "@/lib/worksheet/practice";
import { resolveWorksheet } from "@/lib/worksheet/version";

export const maxDuration = 60;

const judgeRequestSchema = z.object({
  sessionId: z.uuid(),
  level: z.enum(["original", "simpler", "advanced"]),
  ref: z.object({
    prompt: z.number().int().min(0),
    idea: z.number().int().min(0),
    sentence: z.number().int().min(0),
  }),
  answer: z.array(z.string().max(300)).max(60),
});

export async function POST(req: NextRequest) {
  const session = await auth();
  if (!session?.user?.id) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }
  const userId = session.user.id;

  const parsed = judgeRequestSchema.safeParse(await req.json().catch(() => null));
  if (!parsed.success) {
    return NextResponse.json({ error: "Invalid request." }, { status: 400 });
  }
  const request = parsed.data;

  const [saved] = await db
    .select()
    .from(discussionSessions)
    .where(and(eq(discussionSessions.id, request.sessionId), eq(discussionSessions.userId, userId)));
  const worksheet = saved ? resolveWorksheet(saved, request.level) : null;
  if (!saved || !worksheet) {
    return NextResponse.json({ error: "Worksheet not found." }, { status: 404 });
  }

  const found = buildSentences(worksheet).find(
    (s) =>
      s.kind === "translate" &&
      s.promptIndex === request.ref.prompt &&
      s.ideaIndex === request.ref.idea &&
      s.sentenceIndex === request.ref.sentence
  );
  if (!found || found.answers.length !== request.answer.length) {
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
      `Practice answer check - ${saved.title}`,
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
    const accepted = await judgeBlankAnswers(
      {
        question: found.prompt,
        chinese: found.chinese,
        sentence: found.parts.map((part) => (part.blank ? "____" : part.text)).join(""),
        modelAnswers: found.answers,
        studentAnswers: request.answer,
      },
      apiKey ?? undefined
    );
    return NextResponse.json({ accepted, creditsConsumed: cost, practiceCreditsUsed });
  } catch (error) {
    console.error("Practice answer judge error:", error);
    if (transactionId) {
      await refundCredits(userId, cost, "Refund: answer check failed", transactionId).catch(() => {});
      await attributePracticeSpend(userId, saved.id, -cost).catch(() => {});
    }
    return NextResponse.json(
      { error: "The answers could not be checked just now.", refunded: !!transactionId },
      { status: 500 }
    );
  }
}
