import { and, eq } from "drizzle-orm";
import { db } from "@/lib/db";
import { discussionSessions } from "@/lib/db/schema";
import { audioFileAvailable } from "@/lib/audio-file";
import { resolveVersion, resolveWorksheet } from "@/lib/worksheet/version";
import type { AdjustedVersions, ContentLevel, DialogueItem, SessionType, Worksheet } from "@/types";

const UUID_PATTERN = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

/** What the online practice page needs: the worksheet and audio, never the study notes. */
export interface PracticeData {
  sessionId: string;
  title: string;
  sessionType: SessionType;
  level: ContentLevel;
  worksheet: Worksheet;
  /** Only the speakers and the text of the turns the blanks are cut from. */
  items: DialogueItem[];
  /** Null when this version's audio file is gone. */
  audioUrl: string | null;
}

export async function getPracticeData(
  id: string,
  userId: string,
  level: ContentLevel
): Promise<PracticeData | null> {
  if (!UUID_PATTERN.test(id)) return null;
  const [saved] = await db
    .select()
    .from(discussionSessions)
    .where(and(eq(discussionSessions.id, id), eq(discussionSessions.userId, userId)));
  if (!saved) return null;

  const version = resolveVersion(saved, level);
  const worksheet = resolveWorksheet(saved, level);
  if (!version || !worksheet) return null;

  const storedAudioUrl =
    level === "original"
      ? saved.audioUrl
      : ((saved.adjustedVersions as AdjustedVersions | null)?.[level]?.audioUrl ?? null);
  // Null once the file is gone, which is what turns Listen & Fill off.
  const audioUrl = (await audioFileAvailable(storedAudioUrl)) ? storedAudioUrl : null;

  return {
    sessionId: saved.id,
    title: saved.title,
    sessionType: saved.sessionType === "response" ? "response" : "discussion",
    level,
    worksheet,
    items: version.items,
    audioUrl,
  };
}
