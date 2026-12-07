import { NextRequest, NextResponse } from "next/server";
import { db } from "@/lib/db";
import { discussionSessions } from "@/lib/db/schema";
import { eq } from "drizzle-orm";
import { AUDIO_TTL_MS } from "@/lib/audio-ttl";
import { audioFileAvailable } from "@/lib/audio-file";
import type { AdjustedVersions, AdjustLevel } from "@/types";

export async function GET(req: NextRequest) {
  try {
    const code = req.nextUrl.searchParams.get("code");
    if (!code) {
      return NextResponse.json({ error: "Access code is required." }, { status: 400 });
    }

    const [result] = await db
      .select({
        id: discussionSessions.id,
        title: discussionSessions.title,
        inputText: discussionSessions.inputText,
        transcript: discussionSessions.transcript,
        learningNotes: discussionSessions.learningNotes,
        audioUrl: discussionSessions.audioUrl,
        adjustedVersions: discussionSessions.adjustedVersions,
        createdAt: discussionSessions.createdAt,
      })
      .from(discussionSessions)
      .where(eq(discussionSessions.accessCode, code.toUpperCase()))
      .limit(1);

    if (!result) {
      return NextResponse.json({ error: "Invalid access code." }, { status: 404 });
    }

    const adjusted = (result.adjustedVersions as AdjustedVersions | null) ?? {};
    const hasAdjustedAudio = Object.values(adjusted).some((v) => v?.audioUrl);

    if (!result.audioUrl && !hasAdjustedAudio) {
      return NextResponse.json({ error: "No audio available for this session." }, { status: 404 });
    }

    const audioExpiresAt = new Date(
      new Date(result.createdAt).getTime() + AUDIO_TTL_MS
    ).toISOString();
    const isExpired =
      Date.now() > new Date(audioExpiresAt).getTime() ||
      !(await audioFileAvailable(result.audioUrl));

    const versions = await Promise.all(
      (["simpler", "advanced"] as AdjustLevel[]).flatMap((level) => {
        const v = adjusted[level];
        if (!v?.audioUrl) return [];
        return [
          (async () => ({
            level,
            transcript: v.transcript,
            learningNotes: v.learningNotes,
            audioExpired:
              Date.now() > new Date(v.createdAt).getTime() + AUDIO_TTL_MS ||
              !(await audioFileAvailable(v.audioUrl)),
          }))(),
        ];
      })
    );

    return NextResponse.json({
      title: result.title,
      inputText: result.inputText,
      transcript: result.transcript,
      learningNotes: result.learningNotes,
      audioUrl: result.audioUrl,
      audioExpiresAt,
      audioExpired: !result.audioUrl || isExpired,
      adjustedVersions: versions,
    });
  } catch (error) {
    console.error("Public session GET error:", error);
    return NextResponse.json(
      { error: "Failed to fetch session." },
      { status: 500 }
    );
  }
}
