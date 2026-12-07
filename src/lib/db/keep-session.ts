import { randomUUID } from "node:crypto";
import { copyFile, mkdir, unlink } from "node:fs/promises";
import path from "node:path";
import { and, eq } from "drizzle-orm";
import { db } from "@/lib/db";
import { discussionSessions } from "@/lib/db/schema";
import { AUDIO_TTL_MS } from "@/lib/audio-ttl";
import { AUDIO_DIR, levelsWithoutAudio } from "@/lib/audio-file";
import type { AdjustedVersions, Worksheet, Worksheets } from "@/types";

export type KeepResult =
  | { status: "kept" | "already-kept" | "own"; id: string }
  | { status: "not-found" | "no-audio" };

/** The stored name of an audio file (`/api/audio/<name>`), or null when it is not a plain one. */
function audioFilename(url: string | null | undefined): string | null {
  const name = url?.split("/").pop();
  return name && !name.includes("..") && !name.includes("\\") ? name : null;
}

/**
 * Gives the copy its own audio file, so deleting the original session (which
 * deletes its files) cannot silence it. Null when the original has no audio,
 * it has expired or the file is gone; `copied` collects the new files so a
 * failed save can remove them again.
 */
async function copyAudio(
  url: string | null | undefined,
  startedAt: string | Date,
  copied: string[]
): Promise<string | null> {
  const source = audioFilename(url);
  if (!source || Date.now() - new Date(startedAt).getTime() > AUDIO_TTL_MS) return null;

  const target = `${randomUUID()}.mp3`;
  try {
    await mkdir(AUDIO_DIR, { recursive: true });
    await copyFile(path.join(AUDIO_DIR, source), path.join(AUDIO_DIR, target));
  } catch {
    return null;
  }
  copied.push(target);
  return `/api/audio/${target}`;
}

/** A worksheet as the teacher left it, without any student's scores, XP or paused runs. */
function cleanWorksheets(worksheets: Worksheets | null): Worksheets | null {
  if (!worksheets) return null;
  const clean: Worksheets = {};
  for (const [level, worksheet] of Object.entries(worksheets)) {
    if (!worksheet) continue;
    const rest: Worksheet = { ...worksheet };
    delete rest.scores;
    delete rest.xp;
    delete rest.runs;
    clean[level as keyof Worksheets] = rest;
  }
  return clean;
}

async function findKept(userId: string, sourceId: string) {
  const [existing] = await db
    .select({ id: discussionSessions.id })
    .from(discussionSessions)
    .where(
      and(
        eq(discussionSessions.userId, userId),
        eq(discussionSessions.sourceSessionId, sourceId)
      )
    )
    .limit(1);
  return existing?.id ?? null;
}

/**
 * Copies the session behind a /listen access code into `userId`'s history:
 * transcript, notes, level versions, worksheets and audio. The copy is the
 * user's own: no access code (it cannot be re-shared on /listen), its own
 * audio files, no worksheet scores, and cost counters that start at zero. Keeping a session twice returns the first
 * copy; keeping your own returns it unchanged. A session with no audio file left in
 * any version is refused.
 */
export async function keepSession(userId: string, code: string): Promise<KeepResult> {
  const [source] = await db
    .select()
    .from(discussionSessions)
    .where(eq(discussionSessions.accessCode, code.trim().toUpperCase()))
    .limit(1);
  if (!source) return { status: "not-found" };
  if (source.userId === userId) return { status: "own", id: source.id };

  const existing = await findKept(userId, source.id);
  if (existing) return { status: "already-kept", id: existing };

  // Nothing left to listen to in any version: not worth keeping (Listen & Fill would be off everywhere).
  const gone = await levelsWithoutAudio(source);
  const versions = Object.values((source.adjustedVersions as AdjustedVersions | null) ?? {}).filter(Boolean);
  if (gone.length === 1 + versions.length) return { status: "no-audio" };

  const copied: string[] = [];
  try {
    const now = new Date();
    const audioUrl = await copyAudio(source.audioUrl, source.createdAt, copied);

    const adjusted: AdjustedVersions = {};
    for (const [level, version] of Object.entries(
      (source.adjustedVersions as AdjustedVersions | null) ?? {}
    )) {
      if (!version) continue;
      adjusted[level as keyof AdjustedVersions] = {
        ...version,
        audioUrl: await copyAudio(version.audioUrl, version.createdAt, copied),
        createdAt: now.toISOString(),
      };
    }

    const [created] = await db
      .insert(discussionSessions)
      .values({
        userId,
        title: source.title,
        sessionType: source.sessionType,
        dialogueMode: source.dialogueMode,
        inputMethod: source.inputMethod,
        inputText: source.inputText,
        transcript: source.transcript,
        learningNotes: source.learningNotes,
        audioUrl,
        ttsVoice: source.ttsVoice,
        adjustedVersions: Object.keys(adjusted).length > 0 ? adjusted : null,
        worksheets: cleanWorksheets(source.worksheets as Worksheets | null),
        // No access code: the copy is the student's own and cannot be re-shared.
        accessCode: null,
        sourceSessionId: source.id,
        charactersCount: source.charactersCount,
        creditsUsed: 0,
        createdAt: now,
      })
      .returning({ id: discussionSessions.id });

    return { status: "kept", id: created.id };
  } catch (error) {
    await Promise.all(copied.map((name) => unlink(path.join(AUDIO_DIR, name)).catch(() => {})));
    // A double click: the unique index rejected the second copy.
    const raced = await findKept(userId, source.id);
    if (raced) return { status: "already-kept", id: raced };
    throw error;
  }
}
