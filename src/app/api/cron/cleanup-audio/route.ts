import { NextRequest, NextResponse } from "next/server";
import { readdir, stat, unlink } from "fs/promises";
import path from "path";
import { db } from "@/lib/db";
import { discussionSessions } from "@/lib/db/schema";
import { isNotNull, or, sql } from "drizzle-orm";
import { AUDIO_TTL_MS } from "@/lib/audio-ttl";
import { deleteExpiredUserSessions } from "@/lib/db/user-sessions";
import type { AdjustedVersions } from "@/types";

const AUDIO_DIR = path.join(process.cwd(), "tmp", "audio");

export async function POST(req: NextRequest) {
  const cronSecret = process.env.CRON_SECRET;
  if (cronSecret) {
    const authHeader = req.headers.get("authorization");
    if (authHeader !== `Bearer ${cronSecret}`) {
      return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
    }
  }

  try {
    // Past their lifetime, so no longer usable: sessions count towards
    // MAX_CONCURRENT_SESSIONS only until then, whenever they are removed.
    const deletedSessions = await deleteExpiredUserSessions();

    let deletedFiles = 0;

    const files = await readdir(AUDIO_DIR).catch(() => [] as string[]);
    const expiredFilenames = new Set<string>();

    for (const file of files) {
      const filePath = path.join(AUDIO_DIR, file);
      const fileStat = await stat(filePath);
      if (Date.now() - fileStat.mtimeMs > AUDIO_TTL_MS) {
        await unlink(filePath).catch(() => {});
        expiredFilenames.add(file);
        deletedFiles++;
      }
    }

    if (expiredFilenames.size > 0) {
      const sessionsWithAudio = await db
        .select({
          id: discussionSessions.id,
          audioUrl: discussionSessions.audioUrl,
          adjustedVersions: discussionSessions.adjustedVersions,
        })
        .from(discussionSessions)
        .where(
          or(
            isNotNull(discussionSessions.audioUrl),
            isNotNull(discussionSessions.adjustedVersions)
          )
        );

      const isExpired = (url: string | null | undefined) => {
        const filename = url?.split("/").pop();
        return !!filename && expiredFilenames.has(filename);
      };

      for (const session of sessionsWithAudio) {
        const adjusted = (session.adjustedVersions as AdjustedVersions | null) ?? {};
        let adjustedChanged = false;
        for (const version of Object.values(adjusted)) {
          if (version && isExpired(version.audioUrl)) {
            version.audioUrl = null;
            adjustedChanged = true;
          }
        }
        const originalExpired = isExpired(session.audioUrl);
        if (!originalExpired && !adjustedChanged) continue;

        await db
          .update(discussionSessions)
          .set({
            ...(originalExpired ? { audioUrl: null } : {}),
            ...(adjustedChanged ? { adjustedVersions: adjusted } : {}),
          })
          .where(sql`${discussionSessions.id} = ${session.id}`);
      }
    }

    return NextResponse.json({
      success: true,
      deletedFiles,
      deletedSessions,
      expiredCount: expiredFilenames.size,
    });
  } catch (error) {
    console.error("Audio cleanup error:", error);
    return NextResponse.json(
      { error: "Cleanup failed." },
      { status: 500 }
    );
  }
}
