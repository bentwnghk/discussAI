import { NextRequest, NextResponse } from "next/server";
import { z } from "zod";
import { generateTTSAudio, getAvailableVoices, getPlaybackVoice, getTTSModel, getVoiceForSpeaker } from "@/lib/tts/generate";
import { auth } from "@/lib/auth";
import { getUserApiKey } from "@/lib/db/user-api-key";
import { deductCredits, getTtsPlaybackCost, refundCredits } from "@/lib/db/credits";
import type { Speaker } from "@/types";

const ttsRequestSchema = z
  .object({
    text: z.string().min(1),
    charge: z.boolean().optional(),
    speaker: z.string().optional(),
    voice: z.string().optional(),
  })
  .refine((data) => data.speaker || data.voice || data.charge, {
    message: "Either speaker or voice is required.",
  });

export async function GET() {
  const session = await auth();
  if (!session?.user?.id) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }

  return NextResponse.json({
    model: getTTSModel(),
    voices: getAvailableVoices(),
  });
}

export async function POST(req: NextRequest) {
  try {
    const session = await auth();
    if (!session?.user?.id) {
      return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
    }

    const apiKey = await getUserApiKey(session.user.id);

    const parsed = ttsRequestSchema.safeParse(await req.json());
    if (!parsed.success) {
      return NextResponse.json(
        { error: parsed.error.issues[0]?.message ?? "Invalid request." },
        { status: 400 }
      );
    }

    const { text, speaker, voice: explicitVoice, charge } = parsed.data;
    const voice =
      explicitVoice ||
      (speaker ? getVoiceForSpeaker(speaker as Speaker) : getPlaybackVoice());

    let deductionId: string | undefined;
    const cost = getTtsPlaybackCost();
    if (charge && !apiKey && cost > 0) {
      const deduction = await deductCredits(
        session.user.id,
        cost,
        "Listen-aloud playback",
        "tts_playback"
      );
      if (!deduction.success) {
        return NextResponse.json(
          { error: deduction.error, creditsNeeded: cost, currentBalance: deduction.balance },
          { status: 402 }
        );
      }
      deductionId = deduction.transactionId;
    }

    let audioBuffer: Buffer;
    try {
      audioBuffer = await generateTTSAudio(text, voice, apiKey);
    } catch (error) {
      if (deductionId) {
        await refundCredits(session.user.id, cost, "Refund: listen-aloud failed", deductionId);
      }
      throw error;
    }

    return new NextResponse(new Uint8Array(audioBuffer), {
      headers: {
        "Content-Type": "audio/mpeg",
        "Content-Length": audioBuffer.length.toString(),
      },
    });
  } catch (error: unknown) {
    const message =
      error instanceof Error ? error.message : "TTS generation failed.";
    console.error("TTS error:", error);
    return NextResponse.json({ error: message }, { status: 500 });
  }
}
