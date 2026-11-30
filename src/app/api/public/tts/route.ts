import { NextRequest, NextResponse } from "next/server";
import { eq } from "drizzle-orm";
import { z } from "zod";
import { db } from "@/lib/db";
import { discussionSessions } from "@/lib/db/schema";
import { InsufficientCreditsError, playbackWithCharge } from "@/lib/tts/playback";

const MAX_TEXT_LENGTH = 400;

const schema = z.object({
  code: z.string().min(1).max(16),
  text: z.string().trim().min(1).max(MAX_TEXT_LENGTH),
});

/**
 * Listen-aloud for visitors of the public /listen page. There is no signed-in
 * user, so the access code identifies the session and the cost is charged to
 * (and logged under) the session's owner.
 */
export async function POST(req: NextRequest) {
  try {
    const parsed = schema.safeParse(await req.json().catch(() => null));
    if (!parsed.success) {
      return NextResponse.json({ error: "Invalid request." }, { status: 400 });
    }

    const [session] = await db
      .select({
        id: discussionSessions.id,
        userId: discussionSessions.userId,
        title: discussionSessions.title,
      })
      .from(discussionSessions)
      .where(eq(discussionSessions.accessCode, parsed.data.code.toUpperCase()))
      .limit(1);

    if (!session) {
      return NextResponse.json({ error: "Invalid access code." }, { status: 404 });
    }

    try {
      const { audio, playbackCreditsUsed } = await playbackWithCharge({
        userId: session.userId,
        sessionId: session.id,
        text: parsed.data.text,
        description: `Listen-aloud playback (public /listen page): ${session.title}`,
      });
      return new NextResponse(new Uint8Array(audio), {
        headers: {
          "Content-Type": "audio/mpeg",
          "Content-Length": audio.length.toString(),
          ...(playbackCreditsUsed !== null
            ? { "X-Playback-Credits-Used": String(playbackCreditsUsed) }
            : {}),
        },
      });
    } catch (error) {
      if (error instanceof InsufficientCreditsError) {
        return NextResponse.json(
          { error: "Audio playback is unavailable for this session." },
          { status: 402 }
        );
      }
      throw error;
    }
  } catch (error) {
    console.error("Public TTS error:", error);
    return NextResponse.json({ error: "Audio playback failed." }, { status: 500 });
  }
}
