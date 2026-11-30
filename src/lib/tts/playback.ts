import { and, eq, sql } from "drizzle-orm";
import { db } from "@/lib/db";
import { discussionSessions } from "@/lib/db/schema";
import { deductCredits, getTtsPlaybackCost, refundCredits } from "@/lib/db/credits";
import { getUserApiKey } from "@/lib/db/user-api-key";
import { generateTTSAudio, getPlaybackVoice } from "@/lib/tts/generate";

export class InsufficientCreditsError extends Error {
  constructor(
    public creditsNeeded: number,
    public currentBalance: number
  ) {
    super("Insufficient credits");
  }
}

async function attributeToSession(
  userId: string,
  sessionId: string | undefined,
  delta: number
): Promise<number | null> {
  if (!sessionId || delta === 0) return null;
  const [row] = await db
    .update(discussionSessions)
    .set({
      playbackCreditsUsed: sql`GREATEST(${discussionSessions.playbackCreditsUsed} + ${delta}, 0)`,
    })
    .where(
      and(eq(discussionSessions.id, sessionId), eq(discussionSessions.userId, userId))
    )
    .returning({ playbackCreditsUsed: discussionSessions.playbackCreditsUsed });
  return row?.playbackCreditsUsed ?? null;
}

/**
 * Synthesizes listen-aloud audio and charges `userId` for it (skipped when the
 * user brings their own API key). The charge is logged as a `tts_playback`
 * transaction, added to the session's playback total, and refunded on failure.
 */
export async function playbackWithCharge(params: {
  userId: string;
  sessionId?: string;
  text: string;
  description: string;
  voice?: string;
}): Promise<{ audio: Buffer; playbackCreditsUsed: number | null }> {
  const { userId, sessionId, text, description } = params;
  const apiKey = await getUserApiKey(userId);
  const cost = getTtsPlaybackCost();

  let deductionId: string | undefined;
  let playbackCreditsUsed: number | null = null;
  if (!apiKey && cost > 0) {
    const deduction = await deductCredits(userId, cost, description, "tts_playback");
    if (!deduction.success) {
      throw new InsufficientCreditsError(cost, deduction.balance);
    }
    deductionId = deduction.transactionId;
    playbackCreditsUsed = await attributeToSession(userId, sessionId, cost);
  }

  try {
    const audio = await generateTTSAudio(text, params.voice || getPlaybackVoice(), apiKey);
    return { audio, playbackCreditsUsed };
  } catch (error) {
    if (deductionId) {
      await refundCredits(userId, cost, "Refund: listen-aloud failed", deductionId);
      await attributeToSession(userId, sessionId, -cost);
    }
    throw error;
  }
}
