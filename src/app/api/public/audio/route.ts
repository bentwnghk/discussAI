import { NextRequest, NextResponse } from "next/server";
import { db } from "@/lib/db";
import { discussionSessions } from "@/lib/db/schema";
import { eq } from "drizzle-orm";
import { readFile } from "fs/promises";
import path from "path";
import { AUDIO_TTL_MS } from "@/lib/audio-ttl";
import type { AdjustedVersions } from "@/types";

const AUDIO_DIR = path.join(process.cwd(), "tmp", "audio");

export async function GET(req: NextRequest) {
  try {
    const code = req.nextUrl.searchParams.get("code");
    if (!code) {
      return NextResponse.json({ error: "Access code is required." }, { status: 400 });
    }

    const [result] = await db
      .select({
        audioUrl: discussionSessions.audioUrl,
        adjustedVersions: discussionSessions.adjustedVersions,
        createdAt: discussionSessions.createdAt,
      })
      .from(discussionSessions)
      .where(eq(discussionSessions.accessCode, code.toUpperCase()))
      .limit(1);

    const level = req.nextUrl.searchParams.get("level");
    let audioUrl = result?.audioUrl ?? null;
    let startedAt = result ? new Date(result.createdAt).getTime() : 0;

    if (result && (level === "simpler" || level === "advanced")) {
      const version = (result.adjustedVersions as AdjustedVersions | null)?.[level];
      audioUrl = version?.audioUrl ?? null;
      startedAt = version ? new Date(version.createdAt).getTime() : 0;
    }

    if (!audioUrl) {
      return NextResponse.json({ error: "Invalid access code or no audio." }, { status: 404 });
    }

    if (Date.now() - startedAt > AUDIO_TTL_MS) {
      return NextResponse.json({ error: "Audio has expired." }, { status: 410 });
    }

    const filename = audioUrl.split("/").pop();
    if (!filename || filename.includes("..")) {
      return new NextResponse("Forbidden", { status: 403 });
    }

    const filePath = path.join(AUDIO_DIR, filename);
    const data = await readFile(filePath);

    return new NextResponse(data, {
      headers: {
        "Content-Type": "audio/mpeg",
        "Content-Length": data.length.toString(),
        "Cache-Control": "public, max-age=86400",
      },
    });
  } catch {
    return new NextResponse("Not Found", { status: 404 });
  }
}
